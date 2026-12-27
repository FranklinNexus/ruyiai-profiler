"""Local controller acceptance with PyTorch CPU, no Triton or target board."""
import contextlib
from importlib.util import find_spec
import io
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from ruyiai_profiler import compiler_cli, k3_phases, recorder


PYTHON = os.getenv("RUYI_TEST_TORCH_PYTHON") or sys.executable


class CompilerControllerTests(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.output = self.root / "my results"
        self.source = self.root / "my workload.py"
        self.source.write_text("from torch.nn.functional import scaled_dot_product_attention\n", "utf-8")
        self.argv = ["compiler", "compare", "--before", PYTHON, "--after", PYTHON, "--threads", "1",
                     "--warmups", "1", "--rounds", "3", "--source", str(self.source),
                     "--output", str(self.output), "--cpu-only"]
        self.shape = ["--shape", "1", "2", "3", "5", "8", "--dtype", "float32", "--seed", "9"]

    def run_cli(self, flags, err=None):
        stdout, stderr = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
            code = recorder.main(self.argv + flags)
        if err is not None:
            self.assertEqual(code, 1)
            self.assertIn(err, stderr.getvalue())
        else:
            self.assertEqual(code, 0, stderr.getvalue())

    def test_reject_before_starting_worker(self):
        with patch.object(compiler_cli, "Worker") as worker:
            self.run_cli(self.shape[:-2], "--seed")
            self.run_cli(self.shape + ["--atol","nan"], "容差")
            self.output.mkdir()
            self.run_cli(self.shape, "已存在")
            self.assertEqual(list(self.output.iterdir()), [])
            worker.assert_not_called()

    def require_torch(self):
        if not os.getenv("RUYI_TEST_TORCH_PYTHON") and (find_spec("torch") is None or find_spec("numpy") is None):
            self.skipTest("Set RUYI_TEST_TORCH_PYTHON to a Python with PyTorch and NumPy")

    def test_cpu_control_reopens_and_reproduces_trace(self):
        self.require_torch()
        self.run_cli(self.shape)
        raw = (self.output / "comparison.json").read_bytes()
        d = json.loads(raw)
        self.assertEqual([r["variant"] for r in d["timed"]], ["before","after","after","before","before","after"])
        self.assertEqual(d["scope"], "cpu")
        self.assertFalse((self.output / "source.py.txt").exists())
        page, scope = k3_phases.comparison_page(raw)
        self.assertEqual(scope, "calls")
        self.assertIsInstance(page, bytes)
        self.assertIn("未核对 Triton", page.decode("utf8"))
        self.assertEqual(k3_phases.comparison_trace(raw), (self.output / "calls.pftrace").read_bytes())

    def test_distinct_inputs_never_generate_a_result(self):
        self.require_torch()
        # A marker local to this test makes worker 2 build different tensor data.
        self.source.write_text(
            "from pathlib import Path\nimport torch\n"
            "def make_case():\n"
            "    marker=Path(__file__).with_suffix('.marker')\n"
            "    x=torch.tensor([float(marker.exists())])\n"
            "    marker.touch()\n"
            "    return (lambda t:t+1),(x,),(lambda t:1+t)\n", encoding="utf-8")
        self.run_cli(["--case"], "inputs")
        self.assertFalse(self.output.exists())
