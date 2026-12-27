"""Private CPU worker, launched using the developer's selected environment."""
import hashlib
import importlib
import inspect
import json
import math
import os
from pathlib import Path
import platform
import runpy
import sys
from time import monotonic_ns

import compiler_probe as probe


def signature(t):
    import torch
    if (not isinstance(t, torch.Tensor) or t.device.type != "cpu" or
            t.dtype not in (torch.float16, torch.bfloat16, torch.float32, torch.float64)
            or not t.numel() or not torch.isfinite(t).all().item()):
        raise ValueError("Expected a finite, nonempty floating-point CPU tensor")
    raw = t.detach().contiguous().reshape(-1).view(torch.uint8).numpy()
    return dict(shape=list(t.shape), stride=list(t.stride()), dtype=str(t.dtype),
                offset=t.storage_offset(), sha256=hashlib.sha256(memoryview(raw)).hexdigest())


def make_case(cfg, namespace):
    import torch
    if cfg["case"]:
        fn, inputs, reference = namespace["make_case"]()
        if not isinstance(inputs, (list, tuple)) or not inputs:
            raise ValueError("make_case() needs a nonempty tuple of tensors")
        return fn, tuple(inputs), reference
    fn = namespace[cfg["entry"]]
    if cfg["qkv"]:
        import numpy as np
        with np.load(cfg["qkv"], allow_pickle=False) as data:
            inputs = tuple(torch.from_numpy(data[key].copy(order="C")) for key in ("q", "k", "v"))
    else:
        b, h, m, n, d = cfg["shape"]
        generator = torch.Generator(device="cpu").manual_seed(cfg["seed"])
        inputs = tuple(torch.randn((b, h, rows, d), generator=generator,
                                   dtype=getattr(torch, cfg["dtype"])) for rows in (m, n, n))
    q, k, v = inputs
    if (any(t.ndim != 4 or t.dtype != q.dtype for t in inputs) or k.shape != v.shape
            or q.shape[:2] != k.shape[:2] or q.shape[-1] != k.shape[-1]):
        raise ValueError("Expected Q[B,H,M,D], K/V[B,H,N,D] of the same dtype")
    def reference(q, k, v):
        # Chunk the query dimension to bound the intermediate attention matrix.
        width = max(1, 4194304 // (q.size(0) * q.size(1) * k.size(2)))
        kt, vd = k.double().transpose(-2, -1), v.double()
        return torch.cat([((part.double() @ kt) / math.sqrt(q.size(-1))).softmax(-1) @ vd
                          for part in q.split(width, dim=2)], dim=2)
    return fn, inputs, reference


def execute(cfg, scratch, send):
    probe._private_cache(scratch)
    source = Path(cfg["source"])
    before = probe._file_hash(source)
    sys.path[0] = str(source.parent)
    sys.argv = [str(source)]
    import torch
    torch.set_num_threads(cfg["threads"])
    torch.manual_seed(cfg["seed"])
    with torch.no_grad():
        fn, inputs, reference = make_case(cfg, runpy.run_path(str(source)))
        if not callable(fn) or not callable(reference) or fn is reference:
            raise ValueError("Expected a callable entry and independent reference")
        sig = [signature(t) for t in inputs]
        expected = reference(*(t.clone() for t in inputs)).detach().clone()
        ref = signature(expected)
        name = getattr(fn, "__name__", "callable")
        try:
            location = inspect.getsourcefile(fn)
            line = inspect.getsourcelines(fn)[1]
        except (OSError, TypeError):
            location, line = None, None
        def affinity():
            return sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else None
        cpus = affinity()
        def verify():
            if ([signature(t) for t in inputs] != sig or affinity() != cpus
                    or torch.get_num_threads() != cfg["threads"]
                    or os.environ.get("TRITON_RISCV_OPENMP_THREADS") != str(cfg["threads"])):
                raise ValueError("Input, thread setting or CPU affinity changed")
        def call():
            verify()
            start = monotonic_ns()
            out = fn(*inputs)
            stop = monotonic_ns()
            actual = signature(out)
            if (out.shape != expected.shape or (not cfg["case"] and out.dtype != inputs[0].dtype)
                    or not torch.allclose(out.double(), expected.double(), atol=cfg["atol"],
                                          rtol=cfg["rtol"], equal_nan=False)):
                raise ValueError("Output failed the independent reference check")
            err = (out.double() - expected.double()).abs().max().item()
            verify()
            return dict(start_ns=start, end_ns=stop, max_abs_error=err, output_dtype=actual["dtype"])
        limits = dict(machine=platform.machine(), system=platform.system(), python=platform.python_version(),
                      torch=str(torch.__version__), threads=torch.get_num_threads(), affinity=cpus,
                      interop=torch.get_num_interop_threads(), source_sha256=before,
                      entry=name, entry_line=line, entry_sha256=probe._file_hash(location) if location else None,
                      inputs=sig, reference=ref)
        for _ in range(cfg["warmups"]):
            call()
        send(dict(ready=limits))
        for op in sys.stdin:
            if op.strip() == "sample":
                send(call())
            elif op.strip() == "finish":
                identity, events = None, []
                if not cfg["cpu_only"]:
                    if "triton.compiler.compiler" not in sys.modules:
                        raise ValueError("No Triton compiler loaded by this workload")
                    core = importlib.import_module("triton.compiler.compiler")
                    record = probe._Recorder(scratch, cfg["save_artifacts"])
                    if cfg["save_artifacts"]:
                        (scratch / "artifacts").mkdir(mode=0o700)
                    with probe._observe(core.CompiledKernel, record):
                        call()
                    probe._disassemble(record)
                    identity = probe.identity()
                    events = record.events
                    if (record.error or record.failed or not events or len(events) > 256 or
                            record.driver != probe._driver_module() or
                            identity["backend"].split(".")[-1] not in ("triton_shared", "cpu") or
                            any(e["object_match"] is not True for e in events)):
                        raise ValueError("Missing matching CPU Triton launch/object in the separate diagnostic")
                if probe._file_hash(source) != before or (location and probe._file_hash(location) != limits["entry_sha256"]):
                    raise ValueError("Source changed during measurement")
                send(dict(identity=identity, events=events))
                return
            else:
                raise ValueError("Invalid worker request")
        raise EOFError("Controller disappeared")


def main():
    # Keep native prints and user output off the dedicated response pipe.
    pipe = os.fdopen(os.dup(sys.stdout.fileno()), "wb")
    os.dup2(sys.stderr.fileno(), sys.stdout.fileno())
    def send(data):
        pipe.write(json.dumps(data, ensure_ascii=True, allow_nan=False).encode("ascii") + b"\n")
        pipe.flush()
    try:
        execute(json.loads(sys.stdin.readline()), Path(sys.argv[1]), send)
    except BaseException as exc:
        send(dict(error=f"{type(exc).__name__}: {exc}"))
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
