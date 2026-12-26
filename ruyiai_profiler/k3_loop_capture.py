"""Opt-in K3 remeasurement. Use a trusted board script, never a saved object or IR."""
import argparse
import base64
from contextlib import contextmanager
import ctypes as ct
import json
import os
from pathlib import Path
import re
import runpy
import sys
import tempfile
from threading import get_ident

if __package__:
    from .k3_loop_ir import instrument
    from .k3_loop_native import _collect, _geometry, _link, digest, identity
    from .k3_review import read_bounded, checked_stat
else:
    from k3_loop_ir import instrument
    from k3_loop_native import _collect, _geometry, _link, digest, identity
    from k3_review import read_bounded, checked_stat

COMPILER = "b2755594a7c194ae8c86a2b22a85db5cd26467d34b084b651253e3f8c1890c64"


def _fresh_ir(cache, key, obj):
    # This one-run cache is private and initially empty. A recording is never an input.
    if not isinstance(key, str) or not re.fullmatch("[0-9a-f]{64}", key):
        raise ValueError("missing compile ID")
    bucket = cache / base64.b32encode(bytes.fromhex(key)).decode().rstrip("=")
    checked_stat(cache, directory=True)
    checked_stat(bucket, directory=True)
    files = list(bucket.glob("*.obj"))
    if len(files) != 1 or read_bounded(files[0]) != obj:
        raise ValueError("launch object does not match the fresh compilation")
    return read_bounded(files[0].with_suffix(".llir")).decode("utf-8")


def _check_args(args, kwargs, plan, threads, options):
    grid = _geometry(plan, threads, options.warmups, options.rounds)
    m, n, k = plan["shape_mnk"]
    if (kwargs or len(args) != 26 or args[3] is not None
            or any(type(x) is not int for x in (*args[:3], *args[12:25]))
            or not isinstance(args[5], (tuple, list)) or len(args[5]) != 7
            or args[:3] != (grid, 1, 1) or args[5][6] != "matmul_kernel_aligned"
            or args[12:25] != (m, n, k, k, 1, n, 1, n, 1, *plan["tile_mnk"], 8)
            or type(args[25]) is not str or args[25] or threads != options.threads):
        raise ValueError("expected aligned FP16 matmul, matching grid, strides and no activation")


def _snapshot(selection, args, kwargs, threads, options, cache, torch, dispatch):
    if len(args) != 26 or type(args[4]) is not bytes:
        raise ValueError("expected a compiled Triton CPU matmul launch")
    obj = args[4]
    ir = _fresh_ir(cache, selection.compile_id, obj)
    if identity(options.launch, options.script_hash, threads, digest(ir.encode()), digest(obj)) != options.expect:
        raise ValueError("launch code differs from the selected recording, create a fresh plan")
    marked, plan = instrument(ir)
    _check_args(args, kwargs, plan, threads, options)
    a, b, c = args[9:12]
    issue = dispatch._tensor_issue(torch, (a, b, c), tuple(plan["shape_mnk"]))
    if issue:
        raise ValueError("unsupported tensors: " + issue)
    # Keep independent copies, since the script can reuse its buffers immediately.
    return dict(a=a.clone(), b=b.clone(), plan=plan, ir=ir, marked=marked, obj=obj,
                compile_id=selection.compile_id)


@contextmanager
def _observe(auto_cpu, snapshot, number):
    """Only the script's current thread. Never retry an original call, even on failure."""
    owner = get_ident()
    original = auto_cpu.Selection.__call__
    state = {}
    count = 0

    def select(selection, native, args, kwargs, threads):
        nonlocal count
        if get_ident() != owner:
            return original(selection, native, args, kwargs, threads)
        count += 1
        if count != number:
            return original(selection, native, args, kwargs, threads)
        data = snapshot(selection, args, kwargs, threads)
        result = original(selection, native, args, kwargs, threads)
        state.update(data, output=args[11].clone())
        return result

    def observe(event):
        if count == number and get_ident() == owner:
            state["event"] = event

    token = auto_cpu.observer.set(observe)
    auto_cpu.Selection.__call__ = select
    try:
        yield state
    finally:
        auto_cpu.Selection.__call__ = original
        auto_cpu.observer.reset(token)


def _objects(data, compiler):
    ir, marked, obj = data["ir"], data["marked"], data["obj"]
    event = data.get("event", {})
    if (event.get("selected") != "original" or event.get("executed_sha256") != digest(obj)
            or event.get("compiled_object_sha256") != digest(obj)
            or event.get("compile_id") != data["compile_id"] or compiler._llir_to_bin(ir, {}) != obj):
        raise ValueError("cannot reproduce the actual original object byte for byte")
    other = compiler._llir_to_bin(marked, {})
    if not other or other == obj:
        raise ValueError("no distinct instrumented object")
    return {"A": obj, "B": other}, dict(llir=digest(ir.encode()), instrumented_llir=digest(marked.encode()),
                                      original_obj=digest(obj), instrumented_obj=digest(other))


def _run(options, folder):
    # The cache must be selected before importing either Torch or Triton.
    cache = folder / "cache"
    os.environ.update(TRITON_CACHE_DIR=str(cache), RUYI_K3_AUTO="0",
                      TRITON_RISCV_OPENMP_THREADS=str(options.threads))
    import torch
    import triton
    from triton.backends.triton_shared import auto_cpu, compiler, dispatch

    if (dispatch._platform_issue() or triton.__version__ != "3.9.0"
            or digest(Path(compiler.__file__).read_bytes()) != COMPILER
            or os.getenv("TRITON_RISCV_USE_IME") == "1" or os.getenv("TRITON_SHARED_SANITIZER_TYPE")):
        raise ValueError("requires the pinned K3 CPU backend without IME or sanitizers")
    script = Path(options.script).resolve(strict=True)
    options.script_hash = digest(read_bounded(script))
    cwd = Path.cwd()
    sys.argv = [options.script, *options.args]
    sys.path[0] = str(script.parent)

    def snapshot(selection, args, kwargs, threads):
        return _snapshot(selection, args, kwargs, threads, options, cache, torch, dispatch)

    try:
        with _observe(auto_cpu, snapshot, options.launch) as data:
            runpy.run_path(str(script), run_name="__main__")
    except SystemExit as exc:
        if exc.code not in (0, None):
            raise RuntimeError("script failed, discarding measurement") from exc
    finally:
        os.chdir(cwd)
    if "output" not in data or "event" not in data or digest(read_bounded(script)) != options.script_hash:
        raise ValueError("missing selected launch or changed script")
    event, plan = data["event"], data["plan"]
    grid = _geometry(plan, options.threads, options.warmups, options.rounds)
    if (event.get("threads") != options.threads or event.get("grid") != [grid, 1, 1]
            or event.get("shape_mnk") != plan["shape_mnk"] or event.get("dtype") != "float16"
            or event.get("kernel") != "matmul_kernel_aligned"):
        raise ValueError("selected CPU launch metadata changed")
    if (auto_cpu.capture_failed.get() or os.getenv("RUYI_K3_AUTO") != "0"
            or digest(Path(compiler.__file__).read_bytes()) != COMPILER):
        raise ValueError("incomplete launch evidence or changed backend")
    objects, hashes = _objects(data, compiler)
    a, b, output = data["a"], data["b"], data["output"]
    with torch.autocast("cpu", enabled=False):
        expected = (a.float() @ b.float()).half().contiguous()
    if not torch.isfinite(expected).all() or not torch.equal(output.view(torch.int16), expected.view(torch.int16)):
        raise ValueError("script result must match a finite FP32 reference rounded to FP16 exactly")
    c = torch.empty_like(expected)
    ref = ct.string_at(expected.data_ptr(), expected.numel()*2)
    origin = dict(launch=options.launch, script_sha256=options.script_hash, compiler_sha256=COMPILER,
                  compile_id=data["compile_id"], affinity=sorted(os.sched_getaffinity(0)),
                  board="SpacemiT K3 Pico ITX")
    libs = _link(folder, objects)
    return _collect(libs, (a.data_ptr(), b.data_ptr(), c.data_ptr()), ref, data["plan"], hashes,
                    platform="k3", threads=options.threads, warmups=options.warmups,
                    rounds=options.rounds, origin=origin)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--launch", type=int, required=True)
    p.add_argument("--expect", required=True, help="Selected launch fingerprint from loops plan")
    p.add_argument("--threads", type=int, required=True)
    p.add_argument("--warmups", type=int, default=4)
    p.add_argument("--rounds", type=int, default=48)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("script")
    p.add_argument("args", nargs=argparse.REMAINDER)
    options = p.parse_args(argv)
    out = options.output.absolute()
    if (not 1 <= options.launch <= 10000 or not 1 <= options.threads <= 64
            or not 1 <= options.warmups <= 32 or not 2 <= options.rounds <= 128 or options.rounds % 2
            or not re.fullmatch("[0-9a-f]{64}", options.expect)):
        p.error("invalid launch, fingerprint, threads or paired round count")
    if out.suffix.lower() != ".json" or os.path.lexists(out):
        p.error("choose a new .json output")
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        sample = _run(options, Path(tmp))
    with out.open("x", encoding="utf-8") as handle:
        json.dump(sample, handle, separators=(",", ":"))
    print(f"Saved {options.rounds} checked pairs to {out}")


if __name__ == "__main__":
    main()
