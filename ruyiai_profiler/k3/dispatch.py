"""Explicit routing for a pure, synchronous FP16 GEMM out-parameter wrapper.

    mm_out = Panel32Dispatch(mm_out, enabled=True)
    mm_out(a, b, out=c)
    print(mm_out.last)

The caller opts in only for wrappers implementing exactly out = a @ b,
returning out, without scaling, fusion, other side effects or gradients.
Panel32 uses FP32 accumulation with FP16 output. Reduction order can differ
from the original; require_exact=True keeps the original implementation.
No Triton JIT, launcher or torch globals are modified. Standalone on the board.
"""

from __future__ import annotations

import ctypes
import hashlib
import platform
import sys
import threading
from contextvars import ContextVar
from pathlib import Path
from time import perf_counter_ns

M, K, N = 512, 2048, 256
PANEL32_SHA256 = "dec967de624b617c323256c64443b11ce85b1b7c2c700742eb54c0c647243abb"
DEFAULT_LIBRARY = "our_v2/lib-panel32.so"
FAMILY_SHA256 = "813ab2fab9972b2420b8ea6398fff026a38b2972de6c6dcd20ce1c907ef5bc84"
FAMILY_MNK = frozenset({
    (128, 128, 256), (256, 256, 2048), (512, 128, 2048),
    (512, 256, 1024), (256, 128, 512),
})

# Set only by a diagnostic recorder. The normal paths use the native callable
# directly. A failed timing probe must never suppress or replay a native call.
execution_observer = ContextVar("ruyi_execution_observer", default=None)


def observed_call(sink, route, native, *args, read_blocks=None):
    try:
        start = perf_counter_ns()
    except Exception:
        return native(*args)
    result = native(*args)
    try:
        end = perf_counter_ns()
        # Extract telemetry only after the closing timestamp. An unavailable
        # block trace must not lose the native duration or repeat the call.
        if read_blocks is not None:
            try:
                blocks = read_blocks()
            except Exception:
                blocks = None
            sink(route, start, end, blocks)
        else:
            sink(route, start, end)
    except Exception:
        pass
    return result


def _platform_issue():
    if (sys.platform != "linux" or platform.machine() != "riscv64"
            or sys.byteorder != "little" or ctypes.sizeof(ctypes.c_void_p) != 8):
        return "unsupported_platform"
    try:
        model = Path("/proc/device-tree/model").read_bytes().rstrip(b"\0\n")
        if model != b"SpacemiT K3 Pico ITX":
            return "unsupported_board"
        # spert owns CPU 8..15; the Python thread's affinity can be 0..7.
        # The pinned ABI checks backend, stream width, worker vlenb and sync.
    except (AttributeError, OSError):
        return "board_unverified"
    return None


def _tensor_issue(torch, tensors, mnk=(M, N, K)):
    # The raw C ABI cannot interpret autograd state, lazy view bits or subclasses.
    if torch.compiler.is_compiling() or torch.jit.is_tracing():
        return "tracing"
    if any(type(t) is not torch.Tensor for t in tensors):
        return "tensor_type"
    if any(t.device.type != "cpu" for t in tensors):
        return "device"
    if any(t.dtype != torch.float16 for t in tensors):
        return "dtype"
    if any(t.layout != torch.strided or t.is_nested for t in tensors):
        return "layout"
    if any(t.requires_grad or t.is_neg() or t.is_conj()
           or torch.autograd.forward_ad.unpack_dual(t).tangent is not None for t in tensors):
        return "tensor_state"
    if torch.is_autocast_enabled("cpu"):
        return "autocast"
    if tensors[-1].is_inference() and not torch.is_inference_mode_enabled():
        return "inference_output"
    m, n, k = mnk
    if tuple(t.shape for t in tensors) != ((m, k), (k, n), (m, n)):
        return "shape"
    if not all(t.is_contiguous() for t in tensors):
        return "layout"
    ranges = []
    for t in tensors:
        start = t.data_ptr()
        end = start + t.numel() * t.element_size()
        if not start or start % 16:
            return "alignment"
        if any(start < high and low < end for low, high in ranges):
            return "alias"
        ranges.append((start, end))
    return None


class Panel32Dispatch:
    """Retain the original callable and route only eligible mm_out(a,b,out=c) calls.

    preflight() checks the pinned binary and board without running a kernel.
    last is per-thread; selected reports the path that produced the result.
    A nonzero native status reruns the original full-overwrite operation.
    """

    def __init__(self, original, *, enabled=False, library=DEFAULT_LIBRARY, require_exact=False,
                 mnk=(M, N, K)):
        if not callable(original):
            raise TypeError("Expected a callable mm_out(a,b,*,out)")
        if type(enabled) is not bool or type(require_exact) is not bool:
            raise TypeError("enabled and require_exact must be booleans")
        self.original = original
        self.enabled = enabled
        self.require_exact = require_exact
        self.library = Path(library).absolute()
        if (not isinstance(mnk, tuple) or any(type(x) is not int for x in mnk)
                or (mnk != (M, N, K) and mnk not in FAMILY_MNK)):
            raise ValueError("Unsupported K3 panel dimensions")
        self._mnk = mnk
        self._state = threading.local()
        self._native = None

    @property
    def last(self):
        return getattr(self._state, "last", None)

    def preflight(self):
        if not self.enabled:
            return "disabled"
        if self.require_exact:
            return "exact_requested"
        if self._native is not None:
            return None
        reason = _platform_issue()
        if reason:
            return reason
        try:
            digest = hashlib.sha256(self.library.read_bytes()).hexdigest()
        except OSError:
            return "library_unavailable"
        if digest != (FAMILY_SHA256 if self._mnk in FAMILY_MNK else PANEL32_SHA256):
            return "library_hash"
        try:
            native = ctypes.CDLL(str(self.library)).our_mm_out
        except OSError:
            return "library_load"
        except AttributeError:
            return "library_symbol"
        native.argtypes = [ctypes.c_void_p] * 3 + [ctypes.c_int] * 3
        native.restype = ctypes.c_int
        self._native = native
        return None

    def __call__(self, *args, **kwargs):
        if not self.enabled:
            reason = "disabled"
        elif len(args) != 2 or kwargs.keys() != {"out"}:
            reason = "signature"
        else:
            reason = self.preflight()
        if not reason:
            tensors = (*args, kwargs["out"])
            try:
                import torch
                reason = _tensor_issue(torch, tensors, self._mnk)
                increment_version = torch.autograd.graph.increment_version
            except (ImportError, AttributeError, TypeError, RuntimeError):
                reason = "tensor_api"
        if not reason:
            out = tensors[-1]
            m, n, k = self._mnk
            sink = execution_observer.get()
            if sink is None:
                status = self._native(*(t.data_ptr() for t in tensors), m, k, n)
            else:
                status = observed_call(sink, "panel32", self._native,
                                       *(t.data_ptr() for t in tensors), m, k, n)
            if status == 0:
                increment_version(out)
                self._state.last = {"selected": "panel32", "reason": "eligible",
                                    "sha256": FAMILY_SHA256 if self._mnk in FAMILY_MNK else PANEL32_SHA256}
                return out
            reason = f"native_status_{status}"
        self._state.last = {"selected": "original", "reason": reason}
        return self.original(*args, **kwargs)
