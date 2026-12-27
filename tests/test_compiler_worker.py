"""Exercise the worker's line protocol using real PyTorch CPU in a subprocess.

Set RUYI_TEST_TORCH_PYTHON to an interpreter with torch and numpy. If it is
unset, use the current interpreter when available. No Triton or board required.
"""
from hashlib import sha256
from importlib.util import find_spec
import json
import os
from pathlib import Path
import struct
import subprocess
import sys
from tempfile import TemporaryDirectory
from textwrap import dedent
import unittest


WORKER = Path(__file__).resolve().parents[1] / "ruyiai_profiler" / "compiler_worker.py"
PYTHON = os.environ.get("RUYI_TEST_TORCH_PYTHON") or sys.executable
SDPA = """
import torch

def attention(q, k, v):
    return torch.nn.functional.scaled_dot_product_attention(q, k, v)
"""


class CompilerWorkerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not os.environ.get("RUYI_TEST_TORCH_PYTHON") and (
                find_spec("torch") is None or find_spec("numpy") is None):
            raise unittest.SkipTest("Set RUYI_TEST_TORCH_PYTHON to a Python with PyTorch and NumPy")

    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.env = dict(os.environ, TRITON_RISCV_OPENMP_THREADS="1", PYTHONDONTWRITEBYTECODE="1",
                        TORCH_HOME=str(self.root / "torch"))
        self.env.pop("TRITON_CACHE_MANAGER", None)

    def worker(self, source, *, error=None, requests=("sample", "finish"), **options):
        script = self.root / "workload.py"
        script.write_text(dedent(source).lstrip(), encoding="utf-8")
        cfg = dict(source=str(script), entry="attention", case=False, qkv=None,
                   shape=[1, 2, 3, 5, 4], dtype="float32", threads=1, seed=120321,
                   atol=1e-5, rtol=1e-5, warmups=0, cpu_only=True, save_artifacts=False)
        cfg.update(options)
        data = "\n".join([json.dumps(cfg), *requests]) + "\n"
        result = subprocess.run([PYTHON, "-B", str(WORKER), str(self.root)], cwd=self.root,
                                env=self.env, input=data.encode(), capture_output=True, timeout=60)
        log = result.stderr.decode("utf-8", errors="replace")
        rows = [json.loads(line) for line in result.stdout.splitlines()]
        self.assertTrue(rows, log)
        if error:
            self.assertEqual(result.returncode, 1, (rows, log))
            self.assertRegex(rows[-1]["error"], error)
            self.assertFalse(any("events" in row for row in rows))
        else:
            self.assertEqual(result.returncode, 0, (rows, log))
            self.assertEqual(len(rows), 1 + len(requests))
            self.assertEqual(rows[-1], {"identity": None, "events": []})
            for sample in rows[1:-1]:
                self.assertLess(sample["start_ns"], sample["end_ns"])
                self.assertLessEqual(sample["max_abs_error"], 1e-5)
                self.assertEqual(sample["output_dtype"], "torch.float32")
        return rows, log

    def test_shape_asymmetric_sdpa(self):
        rows, _ = self.worker(SDPA, requests=("sample", "sample", "finish"), warmups=1)
        ready = rows[0]["ready"]
        self.assertEqual(ready["entry"], "attention")
        self.assertEqual(ready["entry_sha256"], ready["source_sha256"])
        self.assertEqual(ready["threads"], 1)
        self.assertEqual([t["shape"] for t in ready["inputs"]],
                         [[1, 2, 3, 4], [1, 2, 5, 4], [1, 2, 5, 4]])
        self.assertEqual(ready["reference"]["shape"], [1, 2, 3, 4])
        self.assertEqual(ready["reference"]["dtype"], "torch.float64")
        self.assertLessEqual(rows[1]["end_ns"], rows[2]["start_ns"])

    def test_qkv_npz_uses_file_values(self):
        path = self.root / "qkv.npz"
        # Zero queries produce uniform weights. Both output rows must be [2, 4].
        subprocess.run([PYTHON, "-B", "-c", dedent("""
            import numpy as np
            q = np.zeros((1, 1, 2, 2), dtype=np.float32)
            k = np.ones((1, 1, 3, 2), dtype=np.float32)
            v = np.arange(6, dtype=np.float32).reshape(k.shape)
            v[..., 1] += 1
            np.savez("qkv.npz", q=q, k=k, v=v)
        """)], cwd=self.root, env=self.env, check=True, timeout=30)
        rows, _ = self.worker(SDPA, shape=None, qkv=str(path))
        ready = rows[0]["ready"]
        self.assertEqual(ready["inputs"][0]["sha256"], sha256(bytes(16)).hexdigest())
        self.assertEqual(ready["inputs"][2]["shape"], [1, 1, 3, 2])
        self.assertEqual(ready["reference"]["shape"], [1, 1, 2, 2])
        self.assertEqual(ready["reference"]["sha256"],
                         sha256(struct.pack("=4d", 2., 4., 2., 4.)).hexdigest())

    def test_case_preserves_protocol_when_user_prints(self):
        rows, log = self.worker("""
            import torch

            def twice(t):
                print("workload output", flush=True)
                return t + t

            def make_case():
                return twice, (torch.arange(6, dtype=torch.float32).reshape(2, 3),), lambda t: t * 2
        """, case=True, warmups=1)
        self.assertEqual(rows[0]["ready"]["entry"], "twice")
        self.assertEqual(rows[0]["ready"]["reference"]["shape"], [2, 3])
        self.assertEqual(rows[1]["max_abs_error"], 0)
        self.assertEqual(log.count("workload output"), 2)

    def test_wrong_reference_rejected_during_warmup(self):
        rows, _ = self.worker("""
            import torch

            def make_case():
                return torch.neg, (torch.ones(3),), lambda x: x.clone()
        """, case=True, warmups=1, error="independent reference check")
        self.assertEqual(len(rows), 1)  # No ready or sample for a failed warmup.

    def test_same_shape_input_mutation_rejected_even_with_correct_output(self):
        rows, _ = self.worker("""
            import torch

            def mutate(x):
                result = x * 2
                x.add_(1)
                return result

            def make_case():
                return mutate, (torch.ones(3),), lambda x: x + x
        """, case=True, error="Input, thread setting or CPU affinity changed")
        self.assertEqual(len(rows), 2)
        self.assertIn("ready", rows[0])

    def test_nonfinite_output_rejected(self):
        rows, _ = self.worker("""
            import torch

            def make_case():
                return lambda x: x * float("nan"), (torch.ones(3),), lambda x: x.clone()
        """, case=True, error="finite, nonempty floating-point CPU tensor")
        self.assertEqual(len(rows), 2)
        self.assertIn("ready", rows[0])

    def test_cpu_only_calculation_is_not_triton_evidence(self):
        rows, _ = self.worker(SDPA, cpu_only=False, error="No Triton compiler loaded by this workload")
        self.assertEqual(len(rows), 3)
        self.assertIn("ready", rows[0])
        self.assertIn("max_abs_error", rows[1])  # Only finish requests the diagnostic.


if __name__ == "__main__":
    unittest.main()
