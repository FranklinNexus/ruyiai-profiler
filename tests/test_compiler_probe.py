"""Only synthetic Triton backends and trusted local scripts. No board or Torch."""
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from ruyiai_profiler import compiler_probe as probe


# This fake implements only the launcher boundary, not Triton's compiler.
_BACKEND = """
from pathlib import Path
import os
from types import SimpleNamespace
from triton.backends.synthetic import compiler
from triton.backends.synthetic.driver import Launcher

class CompiledKernel:
    def __init__(self, fn, name):
        self.src = SimpleNamespace(fn=SimpleNamespace(fn=fn))
        self.name = name
        self.hash = 'a'*64
        self.function = b'private obj'
        self.asm = dict(ttir='private IR', llir='private LLVM', obj=self.function,
                        ptx='private assembly', secret='do not save')
        self.launcher = Launcher()

    @property
    def run(self):
        return self.launcher

def compile(fn):
    return CompiledKernel(fn, fn.__name__)

def jit(fn):
    compiled = None
    def call(*, warmup=False, fail=False):
        nonlocal compiled
        if compiled is None:
            compiled = compile(fn)
        # Pure compilation may create a cache entry and initialize a launcher.
        cache = Path(os.environ['TRITON_CACHE_DIR'])
        cache.mkdir(parents=True, exist_ok=True)
        (cache/'noise.obj').write_bytes(b'not executed')
        launch = compiled.run
        if not warmup:
            result = launch(1, 8, 1, None, compiled.function, None, fail)
            assert result == 'original result'
        return compiled
    return call
"""

_LAUNCHER = """
from pathlib import Path
class Launcher:
    def __call__(self, *args):
        with Path("launches").open("a") as out:
            out.write("x")
        if args[-1]:
            raise RuntimeError("backend failure")
        return "original result"
"""

_PROGRAM = """import os, sys, triton
from pathlib import Path
with Path("workload").open("a") as out:
    out.write("x")
@triton.jit
def _attn_fwd():
    pass
@triton.jit
def _unused():
    pass
_unused(warmup=True)
"""


class CompilerProbeTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).absolute()
        self.script = self.root / "source dir" / "flash.py"
        self.script.parent.mkdir()
        self.output = self.root / "new result"
        self.env = self.root / "private target"
        modules = {
            "triton/__init__.py": "__version__='3.9.0+fake'\nfrom .compiler.compiler import jit\n",
            "triton/compiler/__init__.py": "",
            "triton/compiler/compiler.py": _BACKEND,
            "triton/runtime/__init__.py": "",
            "triton/runtime/driver.py": "from types import SimpleNamespace\n"
                "from triton.backends.synthetic.driver import Launcher\n"
                "driver = SimpleNamespace(active=SimpleNamespace(launcher_cls=Launcher))",
            "triton/backends/__init__.py": "",
            "triton/backends/synthetic/__init__.py": "",
            "triton/backends/synthetic/compiler.py": "# test compiler",
            "triton/backends/synthetic/driver.py": _LAUNCHER,
        }
        for name, contents in modules.items():
            file = self.env / name
            file.parent.mkdir(exist_ok=True, parents=True)
            file.write_text(contents, encoding="utf-8")
        env = patch.dict(os.environ, PYTHONPATH=str(self.env), TRITON_CACHE_DIR=str(self.root / "shared"),
                         RUYI_K3_AUTO="0", TRITON_CACHE_MANAGER="")
        env.start()
        self.addCleanup(env.stop)

    def invoke(self, body, *, save=False):
        self.script.write_text(_PROGRAM + body, encoding="utf-8")
        return probe.run(sys.executable, "source dir/flash.py", ["--flag", "private arg", "--output", "x"],
                         self.output, cwd=self.root, save_artifacts=save)

    def failure(self, body, *, save=False):
        self.script.write_text(_PROGRAM + body, encoding="utf-8")
        cmd = [sys.executable, "-B", probe.__file__, "--output", str(self.output)]
        if save:
            cmd.append("--save-artifacts")
        result = subprocess.run([*cmd, str(self.script)], cwd=self.root, capture_output=True)
        self.assertNotEqual(result.returncode, 0)
        self.assertFalse((self.output / "probe.json").exists())
        return result.stderr.decode("utf-8", errors="replace")

    def test_target_environment_script_context_and_actual_returns_only(self):
        doc = self.invoke("""assert sys.argv == ["source dir/flash.py","--flag","private arg","--output","x"]
assert Path('source dir/flash.py').is_file()
assert Path(sys.path[0]) == Path("source dir").resolve()
_attn_fwd(warmup=True)
_attn_fwd()
_attn_fwd()
""")
        self.assertEqual((self.root / "workload").read_text(), "x")
        self.assertEqual((self.root / "launches").read_text(), "xx")
        self.assertEqual(doc["schema"], "ruyi.compiler.probe.v1")
        self.assertEqual(doc["mode"], "diagnostic")
        self.assertEqual(doc["script_sha256"], sha256(self.script.read_bytes()).hexdigest())
        self.assertEqual(doc["identity"]["triton_version"], "3.9.0+fake")
        self.assertEqual(doc["identity"]["backend"], "triton.backends.synthetic")
        self.assertEqual(doc["identity"]["backend_compiler_sha256"], sha256(b"# test compiler").hexdigest())
        self.assertEqual([e["launch"] for e in doc["events"]], [1, 2])
        self.assertEqual([c["kernel"] for c in doc["compilations"]], ["_unused", "_attn_fwd"])
        for c in doc["compilations"]:
            self.assertIsNone(c["cache_hit"])
            self.assertEqual(c["evidence"], "compile_returned")
            self.assertLessEqual(c["start_ns"], c["end_ns"])
            self.assertLessEqual(c["end_ns"], doc["events"][0]["start_ns"])
        for e in doc["events"]:
            self.assertEqual(e["kernel"], "_attn_fwd")
            self.assertEqual(e["grid"], [1, 8, 1])
            self.assertEqual(e["evidence"], "launcher_returned")
            self.assertTrue(e["object_match"])
            self.assertLessEqual(e["start_ns"], e["end_ns"])
            self.assertEqual(e["source"], dict(file="flash.py", line=5, sha256=doc["script_sha256"]))
            self.assertEqual(e["artifacts"]["obj"]["sha256"], sha256(b"private obj").hexdigest())
        self.assertFalse((self.root / "shared").exists())
        self.assertEqual(list(self.output.iterdir()), [self.output / "probe.json"])
        self.assertNotIn("_unused", json.dumps(doc["events"]))
        for sensitive in ("private arg", "private obj", "private IR", "private LLVM", "source dir",
                          "noise.obj", "private target", "do not save", self.root.name):
            self.assertNotIn(sensitive, json.dumps(doc))

    def test_explicit_private_artifacts_and_digest_binding(self):
        doc = self.invoke("_attn_fwd()\n_attn_fwd()\nraise SystemExit(0)\n", save=True)
        artifacts = doc["events"][0]["artifacts"]
        self.assertEqual(set(artifacts), {"ttir", "llir", "obj", "ptx"})
        self.assertEqual(len(list((self.output / "artifacts").iterdir())), 4)
        for name, item in artifacts.items():
            path = self.output / item["path"]
            self.assertEqual(path.suffix, "." + name)
            self.assertEqual(item["sha256"], sha256(path.read_bytes()).hexdigest())
            self.assertEqual(path.stat().st_size, item["size"])
        if os.name == "posix":
            self.assertEqual(self.output.stat().st_mode & 0o077, 0)

    def test_warmup_and_cache_files_are_not_calls(self):
        self.assertIn("No supported Triton launcher", self.failure("_attn_fwd(warmup=True)\n"))
        self.assertFalse((self.root / "launches").exists())
        self.assertFalse((self.root / "shared").exists())

    def test_launch_failure_is_not_retried(self):
        self.assertIn("backend failure", self.failure("_attn_fwd(fail=True)\n"))
        self.assertEqual((self.root / "launches").read_text(), "x")

    def test_wrong_binary_and_late_failure_publish_nothing(self):
        self.assertIn("Incomplete launch evidence", self.failure(
            "_attn_fwd(warmup=True).asm['obj']=b'not the launch'\n_attn_fwd()\n", save=True))
        self.assertIn("nonzero status", self.failure("_attn_fwd()\nraise SystemExit(7)\n", save=True))
        self.assertFalse(self.output.exists())

    def test_changed_object_after_first_return_rejects_entire_recording(self):
        self.assertIn("Incomplete launch evidence", self.failure(
            "_attn_fwd().asm['obj']=b'changed'\n_attn_fwd()\n", save=True))
        self.assertEqual((self.root / "launches").read_text(), "xx")
        self.assertFalse(self.output.exists())

    def test_cache_override_and_existing_destination_rejected(self):
        self.assertIn("private cache", self.failure("os.environ['TRITON_CACHE_DIR']='shared'\n_attn_fwd()\n"))
        self.assertFalse((self.root / "shared").exists())
        self.output.mkdir()
        self.assertIn("new output", self.failure("_attn_fwd()\n"))
        self.assertEqual((self.root / "workload").read_text(), "x")

    def test_uninstrumented_identity_tracks_backend_changes(self):
        doc = self.invoke("_attn_fwd()\n")
        standalone = """import json, triton, compiler_probe
@triton.jit
def _attn_fwd():
    pass
_attn_fwd()
print(json.dumps(compiler_probe.identity()))
"""
        def uninstrumented():
            path = os.pathsep.join([str(self.env), str(Path(probe.__file__).parent)])
            env = dict(os.environ, PYTHONPATH=path, TRITON_CACHE_DIR=str(self.root / "control"))
            return json.loads(subprocess.check_output([sys.executable, "-B", "-c", standalone],
                                                      env=env, cwd=self.root))

        self.assertEqual(uninstrumented(), doc["identity"])
        (self.env / "triton/backends/synthetic/compiler.py").write_text("# different compiler")
        self.assertNotEqual(uninstrumented()["fingerprint"], doc["identity"]["fingerprint"])

    def test_configured_external_tool_digests_do_not_run_tools(self):
        backend = "triton.backends.triton_shared"
        source = self.env / "triton/backends/synthetic/compiler.py"
        tool = self.root / "not executable"
        tool.write_bytes(b"tool bytes")
        (self.root / "buddy-llc").write_bytes(b"llc bytes")
        with patch.dict(sys.modules, {backend + ".compiler": type("Backend", (), {"__file__": str(source)})}), \
                patch.dict(os.environ, TRITON_SHARED_OPT_PATH=str(tool), BUDDY_MLIR_BINARY_DIR=str(self.root),
                           LLVM_BINARY_DIR=str(self.root)):
            self.assertEqual(probe._tools(backend), {"triton-shared-opt": sha256(b"tool bytes").hexdigest(),
                                                   "buddy-llc": sha256(b"llc bytes").hexdigest()})
