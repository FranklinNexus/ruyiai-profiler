// Optional instrumented launch only. The owning host reads the rows after Future::sync().
#pragma once
#include <cstdint>
#include <cstddef>
#include <sched.h>
#include <sys/syscall.h>
#include <time.h>
#include <unistd.h>
#include <utility>

namespace tile_probe {
struct Row {
    int cpu_before = -1, cpu_after = -1;
    long tid = -1;
    std::int64_t start_ns = -1, end_ns = -1;
};
inline std::int64_t raw_ns() {
    timespec t{};
    if (clock_gettime(CLOCK_MONOTONIC_RAW, &t) != 0) return -1;
    return static_cast<std::int64_t>(t.tv_sec) * 1000000000LL + t.tv_nsec;
}
// g.x changes fastest. Each valid grid element is dispatched once by the
// runtime and owns its own row. All rows must stay alive through fut.sync().
template <class Fn>
auto observed(Fn kernel, Row* rows, std::size_t count) {
    return [=](auto* ctx, auto&&... args) {
        const auto x = static_cast<std::size_t>(ctx->program_id(0));
        const auto y = static_cast<std::size_t>(ctx->program_id(1));
        const auto z = static_cast<std::size_t>(ctx->program_id(2));
        const auto slot = x + static_cast<std::size_t>(ctx->grid_dim(0)) *
                                  (y + static_cast<std::size_t>(ctx->grid_dim(1)) * z);
        // If the caller sized the capture wrong, preserve the real output.
        if (slot >= count) { kernel(ctx, std::forward<decltype(args)>(args)...); return; }
        Row& r = rows[slot];
        r.tid = syscall(SYS_gettid);
        r.cpu_before = sched_getcpu();
        r.start_ns = raw_ns();
        kernel(ctx, std::forward<decltype(args)>(args)...);
        r.end_ns = raw_ns();
        r.cpu_after = sched_getcpu();
    };
}
}  // namespace tile_probe
