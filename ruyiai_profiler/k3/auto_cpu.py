"""Opt-in ABI adapter for the verified 11b5b8d CPU launcher only.

This module is installed next to a *private copy* of the upstream driver.
The two allowlisted objects are for the plain, unfused performance example.
Do not loosen the object check to a name/shape match.
"""
import hashlib
import os
import re
import threading
from contextvars import ContextVar
from pathlib import Path
from time import perf_counter_ns

from .dispatch import Panel32Dispatch, FAMILY_SHA256, FAMILY_MNK, execution_observer, observed_call

APPROVED_MNK = FAMILY_MNK | {(512, 256, 2048)}


def candidate_shape(args):
    """A cheap negative filter only. Never use this as an execution decision."""
    if len(args) != 26:
        return False
    shape = args[12:15]
    return (type(shape[0]) is int and type(shape[1]) is int and type(shape[2]) is int
            and shape in APPROVED_MNK)

# sha256(object): grid x, BM, BN, BK, configured OpenMP threads
OBJECTS = {
    "861812508909e480756dabfb028e4c81318265a0b827646fc65528e4a4151c3e": (128, 32, 32, 64, 0),
    "2bb84f3b9c70c648a97bab09f81c208ced9be0101f51c5cc74e3053689d59a40": (8, 64, 256, 512, 8),
}
LIBRARY = Path.home() / "ruyi-k3-profiler/our_v2/lib-panel32.so"
FAMILY_LIBRARY = Path.home() / "ruyi-profiler-triton39-11b5b8d/lib-panels.so"
# Exact 8-thread objects observed on the stock CPU backend. The fixed-size
# library, its original dimensions and its SHA remain independent.
FAMILY_OBJECTS = {
    "804470bcc0ba669251126945488eb2e0e4122cc5838cfa2f8a92355d923046c2": ((128,128,256), (4,64,64,256,8)),
    "254a74f9c57867342523d6e249ab0b9845f573d74cdfd3f9ec8591caff34e3c7": ((256,256,2048), (8,64,128,512,8)),
    "11a957fd83bff922bf2289098a747c665438e7cfe4ec04b808802ca80b1a895d": ((512,128,2048), (8,64,128,512,8)),
    "c2977b390640bbccf4d935f404430c66ea9a90b00f72245ce056e787f6ed92a5": ((512,256,1024), (8,64,256,512,8)),
    "9667b51ce1aad32b60ec0132cc6286625cb3977f3fcb6c350a6fe633dc67379b": ((256,128,512), (8,64,64,512,8)),
}
observer = ContextVar("ruyi_launch_observer", default=None)
capture_failed = ContextVar("ruyi_launch_failed", default=False)
# One full K3 team and its scratch space are shared by calls within the process.
_lock = threading.Lock()


# Emit these only for the opt-in counter launcher. Each loop iteration owns
# its group on the actual executing thread. The group includes the cost of
# reading the two block timestamps, but not opening or reading the counters.
_COUNTER_GROUP = r"""
#if defined(__linux__) && __has_include(<linux/perf_event.h>)
#include <errno.h>
#include <linux/perf_event.h>
#include <sys/ioctl.h>
#include <sys/syscall.h>
#include <unistd.h>
#endif

#if defined(__linux__) && defined(SYS_perf_event_open) && defined(PERF_EVENT_IOC_ENABLE)
struct RuyiCounterGroup {
    RuyiSlot* slot;
    int leader = -1, member = -1;
    bool active = false;

    static const char* failure(int code) {
        switch (code) {
            case EACCES: case EPERM: return "denied";
            case ENOENT: case ENODEV: case EINVAL: case ENOSYS: case EOPNOTSUPP:
                return "unsupported";
            default: return "unavailable";
        }
    }
    static int open_event(uint64_t config, int group) {
        struct perf_event_attr attr = {};
        attr.size = sizeof(attr);
        attr.type = PERF_TYPE_HARDWARE;
        attr.config = config;
        attr.disabled = (group == -1);
        attr.exclude_kernel = attr.exclude_hv = 1;
        attr.read_format = PERF_FORMAT_GROUP | PERF_FORMAT_TOTAL_TIME_ENABLED |
                           PERF_FORMAT_TOTAL_TIME_RUNNING;
        // pid=0, cpu=-1: only the worker executing this iteration.
        return int(syscall(SYS_perf_event_open, &attr, 0, -1, group, PERF_FLAG_FD_CLOEXEC));
    }
    explicit RuyiCounterGroup(RuyiSlot* b) : slot(b) {
        if (!slot) return;
        const int saved = errno;
        leader = open_event(PERF_COUNT_HW_CPU_CYCLES, -1);
        if (leader >= 0) member = open_event(PERF_COUNT_HW_INSTRUCTIONS, leader);
        // Both descriptors are fresh, so no reset or previous-time subtraction.
        active = member >= 0 && ioctl(leader, PERF_EVENT_IOC_ENABLE, PERF_IOC_FLAG_GROUP) == 0;
        if (!active) slot->status = failure(errno);
        errno = saved;
    }
    void finish() {
        if (ioctl(leader, PERF_EVENT_IOC_DISABLE, PERF_IOC_FLAG_GROUP) != 0) {
            slot->status = failure(errno);
            return;
        }
        // PERF_FORMAT_GROUP: nr, enabled, running, cycles, instructions.
        uint64_t data[5] = {};
        const auto bytes = read(leader, data, sizeof(data));
        if (bytes < 0) { slot->status = failure(errno); return; }
        if (bytes != sizeof(data) || data[0] != 2 || data[2] > data[1]) return;
        slot->enabled_ns = data[1];
        slot->running_ns = data[2];
        if (!data[2]) slot->status = "not_running";
        else if (data[2] < data[1]) slot->status = "multiplexed";
        else {
            slot->status = "ok";
            slot->cycles = data[3];
            slot->instructions = data[4];
        }
    }
    ~RuyiCounterGroup() {
        const int saved = errno;
        if (active) finish();
        if (member >= 0) close(member);
        if (leader >= 0) close(leader);
        errno = saved;
    }
};
#else
struct RuyiCounterGroup { explicit RuyiCounterGroup(RuyiSlot*) {} };
#endif
"""


def instrument_blocks(source, placeholder):
    """Time the original calls in the pinned driver's generated C++ grid loop.

    The parent thread owns the slots. The OpenMP loop receives the same
    pointer in every worker and each (x,y,z) writes a distinct element.
    Preserve the opaque kernel, launch arguments, hooks and parallel pragma.
    """
    if execution_observer.get() is None:
        return source
    header = "static void _launch("
    loop = "  if (gridX*gridY*gridZ > 0) {"
    call = "          " + placeholder + "("
    end = "                        gridX, gridY, gridZ, x, y, z);"
    methods = "static PyMethodDef ModuleMethods[] = {"
    if any(source.count(token) != 1 for token in (header, loop, call, end, methods)):
        raise ValueError("Unexpected Triton grid launcher")
    counters = os.getenv("RUYI_CAPTURE_COUNTERS") == "1"
    fields = " const char* status; uint64_t cycles, instructions, enabled_ns, running_ns;" if counters else ""
    row = """Py_BuildValue("(iKKsKKKK)", b.thread,
            (unsigned long long)b.start, (unsigned long long)b.end, b.status,
            (unsigned long long)b.cycles, (unsigned long long)b.instructions,
            (unsigned long long)b.enabled_ns, (unsigned long long)b.running_ns)""" if counters else """Py_BuildValue("(iKK)", b.thread,
            (unsigned long long)b.start, (unsigned long long)b.end)"""
    source = source.replace(header, """
#include <time.h>
#ifndef CLOCK_MONOTONIC
#include <chrono>
#endif
#ifdef _OPENMP
#include <omp.h>
#endif
struct alignas(64) RuyiSlot { uint64_t start, end; int thread;""" + fields + """ };
""" + (_COUNTER_GROUP if counters else "") + """
static thread_local RuyiSlot ruyi_slots[1024];
static thread_local int ruyi_count;
static uint64_t ruyi_now() {
#ifdef CLOCK_MONOTONIC
    struct timespec ts;
    if (clock_gettime(CLOCK_MONOTONIC, &ts) != 0) return 0;
    return uint64_t(ts.tv_sec)*1000000000ULL + ts.tv_nsec;
#else
    return std::chrono::duration_cast<std::chrono::nanoseconds>(
        std::chrono::steady_clock::now().time_since_epoch()).count();
#endif
}
static PyObject* ruyi_take_blocks(PyObject*, PyObject*) {
    const int count = ruyi_count;
    ruyi_count = 0;
    PyObject* rows = PyList_New(count);
    if (!rows) return NULL;
    for (int i=0; i<count; ++i) {
        const RuyiSlot& b = ruyi_slots[i];
        PyObject* row = """ + row + """;
        if (!row) { Py_DECREF(rows); return NULL; }
        PyList_SET_ITEM(rows, i, row);
    }
    return rows;
}
""" + header)
    source = source.replace(loop, """
  ruyi_count = gridX > 0 && gridY > 0 && gridZ > 0 &&
      gridX <= 1024 / gridY / gridZ ? gridX * gridY * gridZ : 0;
  RuyiSlot* const slots = ruyi_count ? ruyi_slots : nullptr;
""" + loop)
    # The destructor runs at the end of the existing innermost loop body,
    # after the ending timestamp. A disabled or failed group never gates work.
    group = """
          if (block) {
              block->status = "unavailable";
              block->cycles = block->instructions = block->enabled_ns = block->running_ns = 0;
          }
          RuyiCounterGroup ruyi_group(block);
""" if counters else ""
    source = source.replace(call, """
          RuyiSlot* block = slots ? slots + ((x*gridY + y)*gridZ + z) : nullptr;
""" + group + """
          if (block) {
#ifdef _OPENMP
              block->thread = omp_get_thread_num();
#else
              block->thread = 0;
#endif
              block->start = ruyi_now();
          }
""" + call)
    source = source.replace(end, end + "\n          if (block) block->end = ruyi_now();")
    return source.replace(methods, methods + """
  {"ruyi_take_blocks", ruyi_take_blocks, METH_NOARGS, NULL},""")


def observed_launcher(native):
    """Wrap only modules loaded during an opted-in recording, never the compiler."""
    if execution_observer.get() is None:
        return native

    reader = None
    if os.getenv("RUYI_CAPTURE_BLOCKS") == "1":
        reader = getattr(getattr(native, "__self__", None), "ruyi_take_blocks", None)

    def launch(*args):
        # The launcher cache can outlive a recording or be shared across threads.
        sink = execution_observer.get()
        if sink is None:
            return native(*args)
        return observed_call(sink, "original", native, *args, read_blocks=reader)

    return launch


def mismatch(args, kwargs, digest, threads):
    if kwargs or len(args) != 26:
        return "signature"
    if args[3] is not None:
        return "stream"
    if any(h is None or getattr(h, "calls", None) != [] for h in args[7:9]):
        return "launch_hooks"
    if os.getenv("OMP_NUM_THREADS") not in (None, "1"):
        return "openmp_override"
    if (os.getenv("TRITON_SHARED_SANITIZER_TYPE") or os.getenv("TRITON_RISCV_USE_IME") == "1"
            or os.getenv("TRITON_DEBUG") == "1" or os.getenv("RUYI_K3_EXACT") == "1"):
        return "preserve_original"
    if type(args[-1]) is not str or args[-1]:
        return "activation"
    if any(type(x) is not int for x in (*args[:3], *args[12:25])):
        return "scalars"
    if digest in FAMILY_OBJECTS:
        expected, spec = FAMILY_OBJECTS[digest]
    else:
        expected, spec = (512, 256, 2048), OBJECTS.get(digest)
    if args[12:15] != expected:
        return "shape"
    m, n, k = expected
    if args[15:21] != (k, 1, n, 1, n, 1):
        return "strides"
    if spec is None:
        return "unverified_object"
    grid, bm, bn, bk, expected_threads = spec
    if (args[:3] != (grid, 1, 1) or args[21:25] != (bm, bn, bk, 8)
            or threads != expected_threads
            or args[5] != (0, 0, False, 1, 1, 1, "matmul_kernel_aligned")):
        return "launch_config"
    return None


def _declined(a, b, *, out):
    # Only the driver owns the original launch (including all metadata/hooks).
    return None


class Selection:
    def __init__(self, metadata):
        self.compile_id = getattr(metadata, "hash", None)
        self.other_kernel = getattr(metadata, "name", "matmul_kernel_aligned") != "matmul_kernel_aligned"
        self.preserve = (getattr(metadata, "debug", True)
                         or getattr(metadata, "instrumentation_mode", True)
                         or not getattr(metadata, "allow_fp_reassoc", False))
        self.route = Panel32Dispatch(_declined, enabled=True, library=LIBRARY)
        self.family = {}

    def __call__(self, original, args, kwargs, threads):
        sink = observer.get()
        enabled = os.getenv("RUYI_K3_AUTO") == "1"
        if not enabled and sink is None:
            return original(*args, **kwargs)
        if sink is not None:
            start = perf_counter_ns()
        obj = args[4] if len(args) > 4 and type(args[4]) is bytes else None
        digest = hashlib.sha256(obj).hexdigest() if obj is not None else None
        reason = ("disabled" if not enabled else "other_kernel" if self.other_kernel
                  else "compiler_options" if self.preserve
                  else mismatch(args, kwargs, digest, threads))
        if not reason:
            if not _lock.acquire(blocking=False):
                reason = "busy"
            else:
                try:
                    a, b, c = args[9:12]
                    route = self.route
                    if digest in FAMILY_OBJECTS:
                        mnk = FAMILY_OBJECTS[digest][0]
                        if mnk not in self.family:
                            self.family[mnk] = Panel32Dispatch(
                                _declined, enabled=True, library=FAMILY_LIBRARY, mnk=mnk)
                        route = self.family[mnk]
                    route(a, b, out=c)
                    result = route.last
                    if result["selected"] != "panel32":
                        reason = result["reason"]
                finally:
                    _lock.release()
        if reason:
            original(*args, **kwargs)
        if sink is not None:
            try:
                event = {"start_ns": start, "end_ns": perf_counter_ns(),
                      "selected": "original" if reason else "panel32",
                      "reason": reason or "eligible", "compiled_object_sha256": digest,
                      "executed_sha256": digest if reason else result["sha256"],
                      "grid": list(args[:3]), "threads": threads}
                # Optional diagnostic metadata, never an authorization to route.
                if self.compile_id is not None:
                    event["compile_id"] = self.compile_id
                symbol = args[5][6]
                if isinstance(symbol, str) and re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]{0,159}", symbol):
                    event["kernel"] = symbol
                if (symbol == "matmul_kernel_aligned" and len(args) == 26
                        and all(type(n) is int and 0 < n < 2**31 for n in args[12:15])):
                    event["shape_mnk"] = list(args[12:15])
                    dtype = str(getattr(args[9], "dtype", ""))
                    if dtype in ("torch.float16", "torch.float32", "torch.bfloat16"):
                        event["dtype"] = dtype.split(".")[1]
                sink(event)
            except Exception:
                # Never re-launch a completed kernel on telemetry failure.
                capture_failed.set(True)
