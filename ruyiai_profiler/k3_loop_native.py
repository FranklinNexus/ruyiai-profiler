"""Native runner for freshly compiled, reviewed CPU kernels. Never load recording objects."""
import ctypes as ct
from hashlib import sha256
import json
import subprocess

if __package__:
    from .k3_loop_report import phase_count, summary
else:
    from k3_loop_report import phase_count, summary

# Same ABI as the pinned CPU driver for this one 1-D launch. Each OpenMP
# iteration owns a fixed buffer. No locks, I/O or probe allocations in a tile.
HARNESS = r"""
#include <chrono>
#include <cstdint>
#include <omp.h>
#ifdef _WIN32
#define EXPORT __declspec(dllexport)
#else
#define EXPORT __attribute__((visibility("default")))
#endif
using i64 = int64_t;
struct MemRef { void *base, *data; i64 offset; };
extern "C" void matmul_kernel_aligned(i64, void*, i64, void*, i64, void*,
    int32_t, int32_t, int32_t, int, int, int, int, int, int);
static inline i64 now_ns() {
    using namespace std::chrono;
    return duration_cast<nanoseconds>(steady_clock::now().time_since_epoch()).count();
}
struct Probe { i64 *row; int next, count; bool failed; };
static thread_local Probe probe;
extern "C" void ruyi_phase(int32_t id) {
    i64 t = now_ns();
    int i = probe.next++;
    static constexpr int single[] = {1, 2, 4, 6, 7};
    if (i >= probe.count || id != (probe.count == 5 ? single[i] :
                                   (i < probe.count-2 ? i%5+1 : i-probe.count+8))) {
        probe.failed = true;
        return;
    }
    probe.row[2+i] = t;
}
extern "C" EXPORT void ruyi_run(void *a, void *b, void *c, int k, int n,
        int grid, int threads, int marks, i64 *times, i64 *rows) {
    times[0] = now_ns();
    #pragma omp parallel for num_threads(threads)
    for (int x=0; x<grid; ++x) {
        MemRef aa{a,a,0}, bb{b,b,0}, cc{c,c,0};
        i64 *row = rows ? rows + x*(marks+3) : nullptr;
        if (row) {
            probe = Probe{row, 0, marks, false};
            row[0] = omp_get_thread_num();
            row[1] = now_ns();
        }
        matmul_kernel_aligned(0,&aa,0,&bb,0,&cc,k,n,n,grid,1,1,x,0,0);
        if (row) {
            row[marks+2] = now_ns();
            if (probe.failed || probe.next != marks) row[0] = -1;
            probe = Probe{};
        }
    }
    times[1] = now_ns();
}
"""


def digest(data):
    return sha256(data).hexdigest()


def identity(launch, script, threads, llir, obj):
    """Bind a new launch to its selected program and code, never infer input identity."""
    return digest(json.dumps([launch, script, threads, llir, obj], separators=(",", ":")).encode())


def _link(folder, objects):
    """Linux only. Keep symbols local even when both objects use the same name."""
    src = folder / "loop.cpp"
    src.write_bytes(HARNESS.encode())
    result = {}
    for arm, data in objects.items():
        obj, lib = folder / (arm + ".o"), folder / (arm + ".so")
        obj.write_bytes(data)
        subprocess.run(["g++", "-O2", "-std=c++17", "-shared", "-fPIC", "-fopenmp",
                        "-Wl,-Bsymbolic,-z,defs", str(src), str(obj), "-o", str(lib)],
                       check=True, timeout=120)
        result[arm] = ct.CDLL(str(lib))
    return result


def _invoke(lib, pointers, plan, threads, marked):
    _, n, k = plan["shape_mnk"]
    grid = plan["grid"]
    marks = phase_count(plan["k_steps"], len(plan["sites"]) == 4) - 1
    stride = marks + 3
    rows = (ct.c_int64 * (stride * grid))() if marked else None
    times = (ct.c_int64 * 2)()
    native = lib.ruyi_run
    native.restype = None
    native.argtypes = [ct.c_void_p]*3 + [ct.c_int]*5 + [ct.POINTER(ct.c_int64)]*2
    native(*pointers, k, n, grid, threads, marks, times, rows)
    blocks = []
    if marked:
        for i in range(0, len(rows), stride):
            if rows[i] < 0:
                raise ValueError(f"tile {i//stride}: missing, extra or out-of-order loop probes")
            blocks.append([rows[i]] + [t - times[0] for t in rows[i+1:i+stride]])
    return times[0], times[1], blocks


def _geometry(plan, threads, warmups, rounds):
    m, n, k = shape = plan["shape_mnk"]
    bm, bn, bk = tiles = plan["tile_mnk"]
    if (any(type(x) is not int or not 1 <= x < 2**31 for x in
            (*shape, *tiles, threads, warmups, rounds, plan["k_steps"]))
            or m % bm or n % bn or k % bk or plan["k_steps"] != k//bk
            or max(m*k, k*n, m*n) >= 2**31 or threads > 64 or warmups > 32
            or rounds % 2 or rounds > 128):
        raise ValueError("invalid matrix, rounds or thread settings")
    grid = (m//bm)*(n//bn)
    compact = len(plan["sites"]) == 4
    if compact and plan["k_steps"] != 1:
        raise ValueError("expected a single K step")
    if (warmups + rounds) * grid * phase_count(plan["k_steps"], compact) > 100_000:
        raise ValueError("too many loop phases")
    return grid


def _collect(libs, pointers, reference, plan, hashes, *, platform, threads=8, warmups=4, rounds=48,
             origin=None):
    """Private ABI. Caller owns the validated CPU FP16 buffers until return."""
    grid = _geometry(plan, threads, warmups, rounds)
    m, n, k = plan["shape_mnk"]
    a, b, c = pointers
    if len(reference) != 2*m*n or any(not p or p % 16 for p in pointers):
        raise ValueError("incorrect reference size or unaligned buffers")

    def inputs():
        h = sha256(ct.string_at(a, 2*m*k))
        h.update(ct.string_at(b, 2*k*n))
        return h.hexdigest()

    calls = []
    hashes = dict(hashes, inputs=inputs(), harness=digest(HARNESS.encode()), reference=digest(reference))
    sample = dict(plan, schema="ruyi.cpu.loops.v1", platform=platform, grid=grid,
                  threads=threads, warmups=warmups, rounds=rounds, hashes=hashes, calls=calls)
    if origin is not None:
        sample["origin"] = origin
    for warmup, count in ((True, warmups), (False, rounds)):
        for number in range(1, count+1):
            for arm in ("AB" if number % 2 else "BA"):
                ct.memset(c, 0xff, len(reference))  # poison every half before each call
                start, end, blocks = _invoke(libs[arm], pointers, sample, threads, arm == "B")
                output = ct.string_at(c, len(reference))
                if output != reference or inputs() != hashes["inputs"]:
                    raise ValueError(f"round {number} arm {arm}: output mismatch or modified input")
                calls.append(dict(round=number, warmup=warmup, arm=arm, start_ns=start, end_ns=end,
                                  checked=m*n, output_sha256=digest(output), blocks=blocks))
    summary(sample)  # Never emit a partial report.
    return sample
