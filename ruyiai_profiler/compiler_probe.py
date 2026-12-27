"""Observe one trusted script in its own Triton environment, without installing a plugin.

Run PYTHON compiler_probe.py --output NEW_DIR [--save-artifacts] SCRIPT [ARGS...].
The standalone entry runs exactly once. Use run() to select another interpreter.
Only use scripts and Python environments you trust. This is not a sandbox.
"""
import argparse
from contextlib import contextmanager
from functools import wraps
from hashlib import sha256
import importlib
import json
import os
from pathlib import Path
import platform
import re
import runpy
import shutil
import subprocess
import sys
import tempfile
from threading import get_ident
from time import perf_counter_ns
import weakref


SCHEMA = "ruyi.compiler.probe.v1"
_STAGES = ("ttir", "ttgir", "ttsharedir", "mlir", "llir", "llvm", "ptx", "amdgcn",
           "asm", "isa", "obj", "cubin", "hsaco", "spv")
_MAX_EVENTS = 10_000
_MAX_SAVED = 128 << 20
_LIMITS = [
    "仅观察脚本主线程经 Triton CompiledKernel.run 正常返回的启动。直接原生调用、子线程和子进程不在范围内。",
    "仅编译或 JIT warmup 未调用启动器时不记事件。用户脚本实际发起的预热和自动调优调用也会出现。",
    "时间为主机启动器入口至返回，可能包含首次构建、加载和调度。异步设备返回不代表执行完成。",
    "compilations 仅含观察到的 Python triton.compile 返回区间，可能命中缓存或仅为预热。未观察到不等于没有编译。",
    "产物取自本次内核的 asm。object_match 只核对交给启动器的字节，不能证明实际指令、输出正确性或输入一致性。",
    "源码只记录文件名、起始行与摘要。外部工具仅指可定位的文件，未证明被调用，未覆盖所有环境和动态库依赖。",
]


def _file_hash(path):
    digest = sha256()
    with Path(path).open("rb") as stream:
        for part in iter(lambda: stream.read(1 << 20), b""):
            digest.update(part)
    return digest.hexdigest()


def _module_hash(module):
    path = getattr(module, "__file__", None)
    return _file_hash(path) if path and Path(path).is_file() else None


def _name(value):
    return value if isinstance(value, str) and re.fullmatch(r"[A-Za-z0-9_][A-Za-z0-9_.+-]{0,191}", value) else None


def _driver_module():
    driver = importlib.import_module("triton.runtime.driver").driver.active
    launcher = getattr(driver, "launcher_cls", None)
    return getattr(launcher, "__module__", None) or type(driver).__module__


def _tools(backend):
    # Match the triton_shared paths.py search order. Resolve files only,
    # never execute a compiler to discover its version. A console entry
    # may itself be a wrapper, so this is not a full dependency closure.
    if not backend.endswith(".triton_shared"):
        return {}
    module = sys.modules.get(backend + ".compiler")
    if not getattr(module, "__file__", None):
        return {}
    bundled = Path(module.__file__).resolve().parent / "bin"
    hashes = {}
    groups = {"TRITON_SHARED_OPT_PATH": ("triton-shared-opt",),
              "LLVM_BINARY_DIR": ("opt", "llc", "mlir-translate", "clang++"),
              "BUDDY_MLIR_BINARY_DIR": ("buddy-opt", "buddy-translate", "buddy-llc")}
    for var, names in groups.items():
        base = os.getenv(var, "").strip()
        for name in names:
            single = var == "TRITON_SHARED_OPT_PATH"
            if base:
                file = Path(base) if single else Path(base) / name
            elif single or (bundled / name).is_file():
                file = bundled / name
            elif found := shutil.which(name):
                file = Path(found)
            else:
                continue
            if file.is_file():
                hashes[name] = _file_hash(file)
    return hashes


def identity() -> dict:
    """Call after the workload in the measured interpreter, outside timed regions.

    No hooks, script execution, subprocesses, or environment changes. File
    content identifies these components, not every possible external tool.
    """
    triton = importlib.import_module("triton")
    core = importlib.import_module("triton.compiler.compiler")
    driver_module = _driver_module()
    backend = driver_module.rpartition(".")[0]
    compiler_module = backend + ".compiler"
    result = dict(python_version=platform.python_version(), python_sha256=_file_hash(sys.executable),
                  triton_version=_name(getattr(triton, "__version__", None)), triton_sha256=_module_hash(triton),
                  compiler_sha256=_module_hash(core), backend=_name(backend),
                  backend_compiler_sha256=_module_hash(sys.modules.get(compiler_module)),
                  driver_sha256=_module_hash(sys.modules.get(driver_module)),
                  tools_sha256=_tools(backend),
                  jit_sha256=_module_hash(sys.modules.get("triton.runtime.jit")),
                  libtriton_sha256=_module_hash(sys.modules.get("triton._C.libtriton")))
    if not all(result[k] for k in ("triton_version", "triton_sha256", "compiler_sha256", "backend",
                                   "backend_compiler_sha256", "driver_sha256")):
        raise ValueError("Cannot identify the active Triton compiler and driver")
    result["fingerprint"] = sha256(json.dumps(result, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    return result


def _source(kernel):
    # ASTSource.fn is a JITFunction. Do not read arbitrary metadata paths
    # or dump the source, constants, tensor values or launch arguments.
    jit = getattr(getattr(kernel, "src", None), "fn", None)
    code = getattr(getattr(jit, "fn", jit), "__code__", None)
    filename = getattr(code, "co_filename", None)
    file = Path(filename) if filename and not filename.startswith("<") else None
    present = file and file.is_file()
    return dict(file=file.name if present and file.name.isprintable() else None,
                line=getattr(code, "co_firstlineno", None) if present else None,
                sha256=_file_hash(file) if present else None)


def _tensor_metadata(args):
    """Only tensor metadata visible at the launcher, never addresses or values."""
    torch = sys.modules.get("torch")
    tensors = []
    if torch is None or not isinstance(getattr(torch, "Tensor", None), type):
        return tensors
    for i, arg in enumerate(args[5:], 5):
        if isinstance(arg, torch.Tensor):
            tensors.append(dict(slot=i, shape=list(arg.shape), stride=list(arg.stride()),
                                dtype=str(arg.dtype), device=arg.device.type))
    return tensors


class _Recorder:
    def __init__(self, folder, save):
        self.folder = folder
        self.save = save
        self.events = []
        self.compilations = []
        self.saved = 0
        self.failed = 0
        self.error = False
        self.driver = None
        self.cache = weakref.WeakKeyDictionary()

    def _artifacts(self, asm, handle):
        artifacts = {}
        for stage, value in asm.items():
            if isinstance(value, str):
                value = value.encode("utf-8")
            if not isinstance(value, bytes) or not value:
                continue
            key = sha256(value).hexdigest()
            entry = dict(sha256=key, size=len(value))
            if self.save:
                relative = f"artifacts/{key}.{stage}"
                target = self.folder / relative
                if not target.exists():
                    self.saved += len(value)
                    if self.saved > _MAX_SAVED:
                        raise ValueError("Too many artifact bytes")
                    with target.open("xb") as stream:
                        stream.write(value)
                entry["path"] = relative
            artifacts[stage] = entry
        match = None
        if isinstance(handle, bytes):
            match = any(asm.get(k) == handle for k in ("obj", "cubin", "hsaco", "spv"))
            if not match:
                raise ValueError("Launcher object did not match a kernel artifact")
        if not artifacts:
            raise ValueError("No supported artifact in the launched kernel")
        return artifacts, match

    def record(self, kernel, args, start, end):
        if len(self.events) >= _MAX_EVENTS or end < start:
            raise ValueError("Probe event limit or clock error")
        grid = args[:3]
        if (len(args) < 5 or any(type(v) is not int or not 0 < v < 2**31 for v in grid)
                or args[4] is None or getattr(kernel, "function", None) != args[4]):
            raise ValueError("Unsupported launch ABI or incorrect function")
        symbol = _name(getattr(kernel, "name", None))
        if not symbol or os.getenv("RUYI_K3_AUTO") == "1":
            raise ValueError("Cannot identify original kernel")
        driver = _driver_module()
        if self.driver is not None and driver != self.driver:
            raise ValueError("Triton driver changed mid-run")
        self.driver = driver
        # Inspect actual entries, not keys synthesized by a lazy disassembler.
        # Never reuse metadata after an object or IR change, even on the same
        # specialization. Cache only immutable artifact values, not input tensors.
        compile_id = _name(getattr(kernel, "hash", None))
        asm = getattr(kernel, "asm", None)
        if not isinstance(asm, dict):
            raise ValueError("Missing compiled kernel asm")
        stages = {k: v for k in _STAGES if isinstance(v := dict.get(asm, k), (bytes, str))}
        key = (compile_id, stages, args[4] if isinstance(args[4], bytes) else None)
        try:
            cached = self.cache.get(kernel)
            can_cache = True
        except TypeError:  # e.g. __slots__ without weak references
            cached, can_cache = None, False
        if cached is None or cached[0] != key:
            artifacts, match = self._artifacts(stages, args[4])
            metadata = dict(source=_source(kernel), compile_id=compile_id, artifacts=artifacts, object_match=match)
            if can_cache:
                self.cache[kernel] = key, metadata
        else:
            metadata = cached[1]
        self.events.append(dict(launch=len(self.events) + 1, kernel=symbol, grid=list(grid),
                                tensors=_tensor_metadata(args),
                                start_ns=start, end_ns=end, evidence="launcher_returned", **metadata))


@contextmanager
def _observe_compiler(cls, recorder):
    # Patch only aliases of the same Python function. Existing private
    # references and backend-specific lowerings can bypass this boundary.
    core = sys.modules.get("triton.compiler.compiler")
    original = getattr(core, "compile", None)
    if not callable(original):
        yield
        return
    owner, pid = get_ident(), os.getpid()
    aliases = [m for key in ("triton", "triton.compiler", "triton.compiler.compiler", "triton.runtime.jit")
               if (m := sys.modules.get(key)) and vars(m).get("compile") is original]
    active = True

    @wraps(original)
    def observe(*args, **kwargs):
        if not active or get_ident() != owner or os.getpid() != pid:
            return original(*args, **kwargs)
        start = perf_counter_ns()
        result = original(*args, **kwargs)
        end = perf_counter_ns()
        if isinstance(result, cls):
            if len(recorder.compilations) >= _MAX_EVENTS:
                recorder.error = True
            else:
                recorder.compilations.append(dict(
                    compile_id=_name(getattr(result, "hash", None)), kernel=_name(getattr(result, "name", None)),
                    start_ns=start, end_ns=end, evidence="compile_returned", cache_hit=None))
        return result

    try:
        for module in aliases:
            module.compile = observe
        yield
    finally:
        active = False
        for module in aliases:
            module.compile = original


@contextmanager
def _observe(cls, recorder):
    """Observe calls of the launcher, including launchers obtained before use.

    Triton versions expose run either through a property or a lazy attribute.
    Reading it may initialize handles but never counts as a launch.
    """
    owner, pid = get_ident(), os.getpid()
    previous = cls.__getattribute__
    inherited = "__getattribute__" not in vars(cls)
    active = True

    def get(kernel, name):
        original = previous(kernel, name)
        if name != "run" or not callable(original):
            return original

        def launch(*args, **kwargs):
            if not active or get_ident() != owner or os.getpid() != pid:
                return original(*args, **kwargs)
            start = perf_counter_ns()
            try:
                result = original(*args, **kwargs)
            except BaseException:
                recorder.failed += 1
                raise
            end = perf_counter_ns()
            if not recorder.error:
                try:
                    recorder.record(kernel, args, start, end)
                except Exception:
                    # Never retry the original or change its return value.
                    recorder.error = True
            return result

        return launch

    cls.__getattribute__ = get
    try:
        with _observe_compiler(cls, recorder):
            yield
    finally:
        active = False
        if inherited:
            del cls.__getattribute__
        else:
            cls.__getattribute__ = previous


def _private_cache(folder):
    """Called in a dedicated interpreter before importing Triton."""
    if "triton" in sys.modules or os.getenv("TRITON_CACHE_MANAGER"):
        raise ValueError("Use a fresh interpreter with the standard Triton file cache")
    sys.dont_write_bytecode = True
    keys = {"TRITON_HOME": "home", "TRITON_CACHE_DIR": "cache", "TRITON_DUMP_DIR": "dump",
            "TRITON_OVERRIDE_DIR": "override", "TORCHINDUCTOR_CACHE_DIR": "inductor"}
    if os.getenv("TRITON_SHARED_DUMP_PATH"):
        keys["TRITON_SHARED_DUMP_PATH"] = "shared"
    for key, part in keys.items():
        os.environ[key] = str(folder / part)
    # Trusted scripts can set their own cache paths. Stop before a script
    # accidentally redirects the compiler to a shared cache during this run.
    locked = {os.fsencode(k): os.fsencode(os.environ[k]) for k in keys}

    def guard(event, args):
        if event in ("os.putenv", "os.unsetenv"):
            key = os.fsencode(args[0])
            if key in locked and (event == "os.unsetenv" or os.fsencode(args[1]) != locked[key]):
                raise ValueError("The probe requires a private cache. Remove the cache override in the script.")

    sys.addaudithook(guard)


def _disassemble(recorder):
    """Best effort only, after all diagnostic intervals. No implicit PATH search."""
    if not recorder.save or not recorder.driver:
        return
    driver = sys.modules.get(recorder.driver)
    if not getattr(driver, "__file__", None):
        return
    tool = Path(driver.__file__).resolve().with_name("bin") / "llvm-objdump"
    if not tool.is_file():
        return
    done = {}
    for event in recorder.events:
        stages = event["artifacts"]
        if "isa" in stages or "obj" not in stages or event["object_match"] is not True:
            continue
        obj = recorder.folder / stages["obj"]["path"]
        if obj not in done:
            done[obj] = None
            try:
                with tempfile.TemporaryFile() as listing:
                    subprocess.run([str(tool), "-d", obj.name], cwd=obj.parent, check=True, timeout=30,
                                   stdout=listing, stderr=subprocess.DEVNULL, stdin=subprocess.DEVNULL)
                    if not 0 < listing.tell() <= min(16 << 20, _MAX_SAVED - recorder.saved):
                        continue
                    listing.seek(0)
                    payload = listing.read()
                if b"Disassembly of section" not in payload:
                    continue
                item = recorder._artifacts({"isa": payload}, None)[0]["isa"]
                done[obj] = dict(item, derived_from_obj=stages["obj"]["sha256"],
                                 objdump_sha256=_file_hash(tool))
            except (OSError, subprocess.SubprocessError):
                continue
        if done[obj]:
            stages["isa"] = done[obj]


def _collect(script, args, scratch, save):
    original = Path.cwd()
    path = Path(script).resolve(strict=True)
    if not path.is_file() or path.suffix.lower() != ".py":
        raise ValueError("Expected one trusted Python file")
    before = _file_hash(path)
    sys.argv = [script, *args]
    sys.path[0] = str(path.parent)
    _private_cache(scratch)
    core = importlib.import_module("triton.compiler.compiler")
    recorder = _Recorder(scratch, save)
    if save:
        (scratch / "artifacts").mkdir(mode=0o700)
    try:
        with _observe(core.CompiledKernel, recorder):
            try:
                runpy.run_path(script, run_name="__main__")
            except SystemExit as exc:
                if exc.code not in (None, 0):
                    raise RuntimeError("Script returned a nonzero status") from exc
    finally:
        os.chdir(original)
    if recorder.error or recorder.failed:
        raise ValueError("Incomplete launch evidence or failed launcher. No report saved.")
    if not recorder.events:
        raise ValueError("No supported Triton launcher returned. Compile-only runs have no launch evidence.")
    if _file_hash(path) != before or recorder.driver != _driver_module():
        raise ValueError("Script or active driver changed during capture")
    _disassemble(recorder)
    return dict(schema=SCHEMA, mode="diagnostic", script_sha256=before, identity=identity(),
                events=recorder.events, compilations=recorder.compilations, limits=_LIMITS)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path, help="New private directory")
    parser.add_argument("--save-artifacts", action="store_true",
                        help="Also save raw compiler outputs, which may contain local paths or source text")
    parser.add_argument("script")
    parser.add_argument("args", nargs=argparse.REMAINDER)
    opts = parser.parse_args(argv)
    out = opts.output.absolute()
    if os.path.lexists(out):
        parser.error("Choose a new output directory")
    with tempfile.TemporaryDirectory(dir=out.parent) as temp:
        scratch = Path(temp)
        result = _collect(opts.script, opts.args, scratch, opts.save_artifacts)
        out.mkdir(mode=0o700)
        if opts.save_artifacts:
            (scratch / "artifacts").rename(out / "artifacts")
        with (out / "probe.json").open("x", encoding="utf-8") as stream:
            json.dump(result, stream, ensure_ascii=False, allow_nan=False, indent=2)
    return 0


def run(python, script, args, output, *, cwd=None, save_artifacts=False) -> dict:
    """Run one trusted script in the selected interpreter, preserving its CLI and cwd."""
    out = Path(output).absolute()
    cmd = [os.fspath(python), "-B", str(Path(__file__).resolve()), "--output", str(out)]
    if save_artifacts:
        cmd.append("--save-artifacts")
    cmd.extend(["--", os.fspath(script), *args])
    subprocess.run(cmd, cwd=cwd, check=True)
    return json.loads((out / "probe.json").read_text(encoding="utf-8"))


if __name__ == "__main__":
    raise SystemExit(main())
