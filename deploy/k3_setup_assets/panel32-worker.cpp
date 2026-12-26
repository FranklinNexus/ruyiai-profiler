// Hardware-specific internal prototype; halfwords are IEEE binary16 bit patterns.
#include "spert.hpp"
#include <cstdint>
#include <cstring>
#include <sched.h>
#include <time.h>

struct alignas(128) Scratch {
    int done;
    bool bad_width;
};
static thread_local Scratch workspace[8];  // storage only; input values always repacked
alignas(128) static thread_local uint16_t apack[512*2048],bpack[2048*256];
struct TraceSlot { int32_t cpu0,cpu1; uint64_t width,begin_ns,end_ns; };
struct Args {
    const uint16_t *a,*b;
    uint16_t *c;
    uint16_t *ap,*bp;
    Scratch *scratch;
    TraceSlot *trace;
    int m,k,n;
};
extern "C" void our_pack_b16(const uint16_t*,long,uint16_t*);
extern "C" void our_pack_a16(const uint16_t*,long,uint16_t*);
extern "C" void our_a100_16x16(const uint16_t*,const uint16_t*,uint16_t*,long,long);
#ifdef OUR_WIDE
extern "C" void our_a100_16x32(const uint16_t*,const uint16_t*,uint16_t*,long,long);
#endif
static uint64_t now() {
    timespec ts; clock_gettime(CLOCK_MONOTONIC_RAW,&ts);
    return uint64_t(ts.tv_sec)*1000000000+uint64_t(ts.tv_nsec);
}
template<bool Trace> static void worker(spert::Context *ctx,Args *w) {
    const int p=int(ctx->program_id(0));
    Scratch &s=w->scratch[p];
    size_t width; asm volatile("csrr %0,vlenb":"=r"(width));
    if constexpr(Trace) {
        w->trace[p].cpu0=sched_getcpu(); w->trace[p].width=width;
        w->trace[p].begin_ns=now();
    }
    const int M=w->m,K=w->k,N=w->n;
    const int imin=p*(M/8),imax=imin+M/8, jmin=p*(N/8),jmax=jmin+N/8;
    // Every participant reaches the same grid barrier, even on an invalid
    // vector width: nobody can wait forever on a peer's early return.
    s.bad_width=(width!=128);
    if(!s.bad_width) {
        // Each owner transposes complete B rows once. Destination groups 8 K
        // elements per output column; adjacent 32-column panels stay contiguous.
        for(int kk=p*(K/8); kk<(p+1)*(K/8); kk+=8)
            for(int j=0;j<N;j+=32)
                our_pack_b16(w->b+kk*N+j,2*N,w->bp+j*K+kk*32);
        for(int i=imin;i<imax;i+=16)
            for(int kk=0;kk<K;kk+=8)
                our_pack_a16(w->a+i*K+kk,2*K,w->ap+i*K+kk*16);
    }
    if(ctx->sync()!=spert::Status::Ok) { s.done=-2; return; }
    for(int q=0;q<8;q++) if(w->scratch[q].bad_width) return;
    for(int i=imin;i<imax;i+=16) {
#ifdef OUR_WIDE
        for(int j=0;j<N;j+=32)
            our_a100_16x32(w->ap+i*K,w->bp+j*K,w->c+i*N+j,N,K/8);
#else
        for(int j=0;j<N;j+=16)
            our_a100_16x16(w->ap+i*K,w->bp+(j/64)*64*K+(j%64)*8,w->c+i*N+j,N,K/8);
#endif
    }
    if constexpr(Trace) {
        w->trace[p].end_ns=now(); w->trace[p].cpu1=sched_getcpu();
    }
    s.done=1;
}
template<bool Trace> static int call(const void *a,const void *b,void *c,
                                     int m,int k,int n,TraceSlot *trace) noexcept {
    if(!a||!b||!c||a==c||b==c||(Trace && !trace)) return 1;
#ifdef RUYI_PANEL_FAMILY
    // 8 equal groups of 16 rows; 32 columns per micro-tile; each of
    // 8 B packers handles an integral number of 8-element reduction steps.
    // Never exceed the fixed TLS buffers or allow partial edge tiles.
    if(m<128||m>512||m%128||n<32||n>256||n%32||k<64||k>2048||k%64) return 2;
#else
    if(!(m==512 && n==256 && k==2048)) return 2;
#endif
    try {
        Args args{static_cast<const uint16_t*>(a),static_cast<const uint16_t*>(b),
                  static_cast<uint16_t*>(c),apack,bpack,workspace,trace,m,k,n};
        for(auto &s:workspace)s.done=0;
        // Match the vendor launcher's stream lifetime; never hold the CCs while
        // Python is calling the other implementation. Stream construction and
        // destruction, packing, narrowing, dispatch and sync are all in-call.
        auto handle=spert::backend("spacemit-k3");
        if(!handle.valid()) return 3;
        spert::Stream stream(handle,8);
        if(!stream.valid()||stream.core_count()!=8) return 4;
        auto fut=stream.launch(spert::Grid(8),worker<Trace>,&args);
        if(!fut.valid()||fut.sync()!=spert::Status::Ok) return 5;
        for(auto &s:workspace) if(s.done!=1) return 6;
        return 0;
    } catch(...) { return 7; }
}
extern "C" int our_mm_out(const void *a,const void *b,void *c,int m,int k,int n) {
    return call<false>(a,b,c,m,k,n,nullptr);
}
extern "C" int our_mm_out_trace(const void *a,const void *b,void *c,int m,int k,int n,TraceSlot *slots8) {
    return call<true>(a,b,c,m,k,n,slots8);
}
