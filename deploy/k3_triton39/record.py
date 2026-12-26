"""Record synchronous Triton CPU launches in the calling thread of a Python script."""
import argparse
import ast
import base64
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import platform
import re
import runpy
import subprocess
import sys
import tempfile
from threading import get_ident
from time import perf_counter_ns
from types import ModuleType

if __package__:
    from ruyiai_profiler import k3_review as evidence
    from ruyiai_profiler import k3_pmu
    from .k3_binding import binding
else:
    import k3_review as evidence  # Installed alongside record.py on K3.
    import k3_pmu
    from k3_binding import binding

redact = evidence.redact


class LauncherBuilds:
    """Observe only the pinned driver's g++ launch, never user subprocesses."""

    def __init__(self, process):
        self.process = process
        self.owner = get_ident()
        self.last = None

    def __getattr__(self, name):
        return getattr(self.process, name)

    def check_call(self, cmd, *args, **kwargs):
        # driver.py builds one extension on an original launch cache miss.
        if (get_ident() != self.owner or not isinstance(cmd, (tuple, list)) or not cmd
                or cmd[0] != "g++" or "-shared" not in cmd
                or not {"main.cxx", "kernel.o", "kernel.so"} <= {Path(p).name for p in cmd}):
            return self.process.check_call(cmd, *args, **kwargs)
        start = perf_counter_ns()
        result = self.process.check_call(cmd, *args, **kwargs)
        self.last = {"start_ns": start, "end_ns": perf_counter_ns()}
        return result

    def attach(self, row):
        build, self.last = self.last, None
        if (build and row["selected"] == "original" and
                row["start_ns"] < build["start_ns"] < build["end_ns"] < row["end_ns"]):
            row["launcher_build"] = build
        else:
            row["launcher_build"] = None  # Observed, no matching build. Legacy rows omit the field.


@contextmanager
def capture_executions(auto_cpu):
    """Associate measured, synchronous native calls with the enclosing launch."""
    observer = getattr(auto_cpu, "execution_observer", None)
    if observer is None or os.getenv("RUYI_CAPTURE_EXECUTION") != "1":
        yield None  # Older private overlays and unrequested captures stay unchanged.
        return
    owner = get_ident()
    windows = []
    requested = os.getenv("RUYI_CAPTURE_BLOCKS") == "1"
    counters = requested and os.getenv("RUYI_CAPTURE_COUNTERS") == "1"
    remaining = evidence.MAX_BLOCKS

    def observe(route, start, end, blocks=None):
        if get_ident() == owner:
            windows.append((route, start, end, blocks))

    def attach(row):
        nonlocal remaining
        # A declined panel32 attempt may be followed by the original launcher.
        # Only a single unambiguous call on the route producing the output counts.
        build = row.get("launcher_build")
        matches = [(start, end, blocks) for path, start, end, blocks in windows
                   if path == row["selected"] and type(start) is int and type(end) is int
                   and row["start_ns"] < start < end < row["end_ns"]
                   and (not build or build["end_ns"] <= start)]
        windows.clear()
        if len(matches) == 1:
            start, end, blocks = matches[0]
            row["execution"] = {"start_ns": start, "end_ns": end}
            if requested and row["selected"] == "original" and blocks:
                if len(blocks) > remaining:
                    row["block_status"] = "budget"
                    return
                try:
                    # Linux CPython perf_counter and the C++ probes both use
                    # CLOCK_MONOTONIC. Store offsets to avoid JS rounding.
                    spans = [[thread, a-start, b-start] for thread, a, b, *_ in blocks]
                    if not counters and any(len(b) != 3 for b in blocks):
                        raise ValueError("Unexpected instrumented launcher")
                    evidence.validate_blocks(row, spans)
                except (TypeError, ValueError, KeyError):
                    row["block_status"] = "invalid"
                    return
                row["blocks"] = spans
                if counters:
                    # Preserve the clock readings even if the PMU group is malformed.
                    try:
                        groups = [list(b[3:]) for b in blocks]
                        evidence.validate_worker_counters(row, groups)
                    except (TypeError, ValueError, KeyError):
                        groups = [["invalid", 0, 0, 0, 0] for _ in spans]
                    row["worker_counters"] = groups
                remaining -= len(spans)
        if requested and "blocks" not in row:
            row["block_status"] = "unavailable"
            if row.get("grid") and row["selected"] == "original":
                x, y, z = row["grid"]
                if x*y*z > evidence.MAX_GRID:
                    row["block_status"] = "grid_limit"

    token = observer.set(observe)
    try:
        yield attach
    finally:
        observer.reset(token)


def sha(path):
    return hashlib.sha256(evidence.read_bounded(path)).hexdigest()


def _disassemble(tool, path):
    # Keep diagnostics and unredacted listings out of the recording directory.
    with tempfile.TemporaryFile() as output:
        subprocess.run([str(tool), "-d", path.name], cwd=path.parent, stdout=output,
                       stderr=subprocess.DEVNULL, check=True, timeout=30)
        if output.tell() > evidence.MAX_FILE_BYTES:
            raise ValueError("Oversized disassembly")
        output.seek(0)
        return redact(output.read().decode("utf-8")).encode("utf-8")


def executed_library(auto_cpu, digest):
    if digest == getattr(auto_cpu, "FAMILY_SHA256", None):
        return auto_cpu.FAMILY_LIBRARY
    return auto_cpu.LIBRARY


def _source_files(script):
    """Allow only the script and already imported Python files next to it."""
    paths = {script}
    for module in tuple(sys.modules.values()):
        # Module proxies and lazy imports can run user code on attribute access.
        if type(module) is not ModuleType:
            continue
        name = vars(module).get("__file__")
        if type(name) is str and name.endswith(".py"):
            path = Path(name)
            if path.parent == script.parent:
                paths.add(path)
    return {path.as_posix(): path for path in paths if path.suffix == ".py"}


def _source_index(path):
    try:
        data = evidence.read_bounded(path, 1 << 20)
        tree = ast.parse(data.decode("utf-8-sig"))
    except (OSError, ValueError, SyntaxError, RecursionError):
        return None, set()
    definitions = {(node.name, node.lineno, node.col_offset + 1)
                   for node in ast.walk(tree) if isinstance(node, ast.FunctionDef)}
    return hashlib.sha256(data).hexdigest(), definitions


def _kernel_source(ttir, kernel, files, indexes):
    # The public function's closing location describes its definition. Other
    # locations can point into helpers, imports, or unrelated source files.
    public = list(re.finditer(r"^([ \t]*)tt\.func[ \t]+public[ \t]+@([\w.]+)\(", ttir, re.M))
    if len(public) != 1 or public[0][2] != kernel:
        return None
    indent = re.escape(public[0][1])
    close = re.compile(rf"^{indent}(\}}[^\n]*|tt\.func\b[^\n]*)", re.M).search(ttir, public[0].end())
    if not close or not close[1].startswith("}"):
        return None
    location = close[1][1:].strip()
    alias = re.fullmatch(r"loc\((#loc[0-9]*)\)", location)
    if alias:
        definitions = re.findall(rf"^{alias[1]}[ \t]*=[ \t]*(.*)$", ttir, re.M)
        if len(definitions) != 1:
            return None
        location = definitions[0].strip()
    match = re.fullmatch(r'loc\("([^"\r\n]+)":([0-9]{1,8}):([0-9]{1,8})\)', location)
    # Never stat, resolve or open a path supplied by the IR.
    path = files.get(match[1]) if match else None
    if path is None:
        return None
    if path not in indexes:
        indexes[path] = _source_index(path)
    digest, definitions = indexes[path]
    return digest if (kernel, int(match[2]), int(match[3])) in definitions else None


def collect_files(out, cache, events, driver, auto_cpu, *, script=None):
    binaries = evidence._validate_events(events)
    artifacts = out / "artifacts"
    artifacts.mkdir(mode=0o700)
    tool = Path(driver.__file__).with_name("bin") / "llvm-objdump"
    available = evidence.MAX_TOTAL_BYTES
    count = 0

    def save(name, data):
        nonlocal available, count
        if (not 0 < len(data) <= min(available, evidence.MAX_FILE_BYTES)
                or count >= evidence.MAX_FILES - 1):
            raise ValueError("Too many or oversized capture artifacts")
        evidence.check_payload(name, data)
        with (artifacts / name).open("xb") as dest:
            dest.write(data)
        count += 1
        available -= len(data)

    # The same object code may be produced by different Triton compilations.
    # Only the launcher's metadata.hash identifies the matching IR group.
    objects = {}
    by_compilation = {}
    evidence.checked_stat(cache, directory=True)
    inspected = 0
    for bucket in cache.iterdir():
        if bucket.is_file() and not bucket.is_symlink():
            continue
        evidence.checked_stat(bucket, directory=True)
        for path in bucket.glob("*.obj"):
            data = evidence.read_bounded(path)
            inspected += len(data)
            if inspected > evidence.MAX_TOTAL_BYTES:
                raise ValueError("Oversized object cache")
            digest = hashlib.sha256(data).hexdigest()
            if binaries.get(digest) == "obj":
                objects.setdefault(digest, []).append(path)
                by_compilation.setdefault((bucket.name, digest), []).append(path)

    sources = {}
    ir_sources = {}
    for event in events:
        digest = event["compiled_object_sha256"]
        key = event.get("compile_id")
        if key is None:
            matches = objects.get(digest, [])
        else:
            bucket_name = base64.b32encode(bytes.fromhex(key)).decode("ascii").rstrip("=")
            matches = by_compilation.get((bucket_name, digest), [])
        if len(matches) != 1:
            raise ValueError("Ambiguous or missing object match in the isolated cache")
        path = matches[0]
        sources[digest] = path
        if (key or digest) in ir_sources:
            continue
        if key is not None:
            metadata = json.loads(evidence.read_bounded(path.with_suffix(".json"), 1 << 20),
                                  object_pairs_hook=evidence._unique)
            if (not isinstance(metadata, dict) or metadata.get("hash") != key
                    or "kernel" in event and metadata.get("name") != event["kernel"]):
                raise ValueError("Triton compilation metadata mismatch")
        ir_sources[key or digest] = path

    for key, kind in binaries.items():
        if kind == "obj":
            path = sources[key]
        else:
            path = executed_library(auto_cpu, key)
        binary = evidence.read_bounded(path)
        if hashlib.sha256(binary).hexdigest() != key:
            raise ValueError("Compiled or executed binary identity changed during collection")
        name = f"{key}.{kind}"
        save(name, binary)
    files = _source_files(script) if script is not None and os.getenv("RUYI_CAPTURE_EXECUTION") == "1" else {}
    kernels = {row["compile_id"]: row["kernel"] for row in events if "compile_id" in row and "kernel" in row}
    source_hashes = {}
    indexes = {}
    for key, path in ir_sources.items():
        for stage in evidence.IR_STAGES:
            ir = path.with_suffix("." + stage)
            if os.path.lexists(ir):
                text = evidence.read_bounded(ir).decode("utf-8")
                if stage == "ttir" and files and key in kernels:
                    digest = _kernel_source(text, kernels[key], files, indexes)
                    if digest:
                        source_hashes[key] = digest
                save(f"{key}.{stage}", redact(text).encode("utf-8"))
    for event in events:
        if event.get("compile_id") in source_hashes:
            event["kernel_source_sha256"] = source_hashes[event["compile_id"]]
    for key, kind in binaries.items():
        save(key + ".isa", _disassemble(tool, artifacts / f"{key}.{kind}"))


def write_trace(out, events):
    (out / "trace.pftrace").write_bytes(evidence.trace_bytes(events))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path, help="New, private recording folder")
    p.add_argument("script")
    p.add_argument("args", nargs=argparse.REMAINDER)
    args = p.parse_args()
    out = args.output.absolute()
    script = Path(args.script).resolve(strict=True)
    command = [args.script, *args.args]
    identity = binding(command)
    origin = Path.cwd()
    fingerprint = sha(script)
    if os.path.lexists(out):
        p.error("Choose a new output directory")
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        cache = Path(tmp) / "cache"
        os.environ["TRITON_CACHE_DIR"] = str(cache)
        import torch
        import triton
        from triton.backends.triton_shared import driver, auto_cpu

        events = []
        env = dict(triton=triton.__version__, torch=str(torch.__version__),
                   machine=platform.machine(), python=platform.python_version(),
                   board=Path("/proc/device-tree/model").read_bytes().strip(b"\0\n").decode(),
                   driver_sha256=sha(Path(driver.__file__)),
                   # The private overlay intentionally links compiler.py to the pinned wheel.
                   compiler_sha256=sha(Path(driver.__file__).with_name("compiler.py").resolve(strict=True)),
                   adapter_sha256=sha(Path(auto_cpu.__file__)),
                   affinity=sorted(os.sched_getaffinity(0)),
                   omp_num_threads=os.getenv("OMP_NUM_THREADS"))
        sys.argv = [str(args.script), *args.args]
        sys.path[0] = str(script.parent)
        # Older workstations validate the original v1 trace byte-for-byte.
        builds = LauncherBuilds(driver.subprocess) if os.getenv("RUYI_CAPTURE_BUILDS") == "1" else None
        source_script = script if os.getenv("RUYI_CAPTURE_EXECUTION") == "1" else None

        def capture(row):
            if len(events) >= evidence.MAX_EVENTS:
                raise ValueError("Too many recorded CPU launches")
            if builds is not None:
                builds.attach(row)
            if attach_execution is not None:
                attach_execution(row)
            events.append(row)

        token = auto_cpu.observer.set(capture)
        try:
            if builds is not None:
                driver.subprocess = builds
            with capture_executions(auto_cpu) as attach_execution:
                runpy.run_path(str(script), run_name="__main__")
        except SystemExit as exc:
            if exc.code not in (None, 0):
                raise
        finally:
            if builds is not None:
                driver.subprocess = builds.process
            auto_cpu.observer.reset(token)
            os.chdir(origin)
        if os.getenv("RUYI_CAPTURE_BLOCKS") == "1":
            # No perf descriptors are opened during the user's program.
            try:
                env["pmu_probe"] = k3_pmu.probe()
            except Exception:
                env["pmu_probe"] = dict.fromkeys(evidence.PMU_EVENTS, "unavailable")
        if binding(command) != identity:
            p.error("The command or runtime changed during recording")
        if not events or auto_cpu.capture_failed.get() or sha(script) != fingerprint:
            p.error("No complete CPU launch recording; check the script and active CPU backend")
        work = Path(tmp) / "staged"
        work.mkdir(mode=0o700)
        try:
            collect_files(work, cache, events, driver, auto_cpu, script=source_script)
            write_trace(work, events)
        except (ValueError, OSError, subprocess.SubprocessError) as exc:
            print(f"Post-run evidence collection failed: {exc}", file=sys.stderr)
            raise SystemExit(29) from None
        data = {"schema": "ruyi.cpu.launch.v1", "mode": "diagnostic", "environment": env,
                "script_sha256": fingerprint, "binding": identity, "events": events,
                "scope": evidence.SCOPE,
                "files": {p.relative_to(work).as_posix(): sha(p)
                          for p in sorted(work.rglob("*")) if p.is_file()}}
        (work / "run.json").write_text(json.dumps(data, indent=2) + "\n")
        try:
            evidence.validated_run(work)
        except ValueError as exc:
            print(f"Post-run evidence validation failed: {exc}", file=sys.stderr)
            raise SystemExit(29) from None
        if os.path.lexists(out):
            p.error("Output directory is already in use")
        work.rename(out)
        print(f"Recorded {len(events)} diagnostic CPU launches in {out.name}")


if __name__ == "__main__":
    main()
