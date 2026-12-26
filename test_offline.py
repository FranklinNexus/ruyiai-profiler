"""Smoke tests for the two bundled recordings. All processing stays in memory."""
from hashlib import sha256
import json
from pathlib import Path
import unittest

from ruyiai_profiler import k3_pairs, k3_phases


RECORDS = Path(k3_pairs.__file__).resolve().parents[1] / "records"


def recording(name):
    return (RECORDS / f"{name}.json").read_bytes()


class OfflineTests(unittest.TestCase):
    def summary(self, name):
        sample = json.loads(recording(name))
        result = k3_pairs.phase_summary(sample)
        self.assertEqual(result["mnk"], (512, 256, 2048))
        self.assertEqual(result["dtype"], "fp16")
        self.assertEqual(result["seed"], 120321)
        self.assertEqual(result["checked"], 512 * 256)
        self.assertEqual(result["rounds"], 48)
        self.assertEqual(result["workers"], 8)
        return result

    def test_shared_b(self):
        result = self.summary("A")
        self.assertEqual(result["names"], ("private", "shared"))
        self.assertEqual(result["medians"], (3992166.5, 1827812.5))
        self.assertEqual((result["wins"], result["ties"]), (48, 0))
        # Median of same-round changes differs from the ratio of medians.
        self.assertAlmostEqual(result["comparisons"][0]["change_pct"], -54.74574994)
        self.assertEqual(result["phases"], (
            [1363354, 779688, 12541.5, 1555104],
            [166354, 763437.5, 15416.5, 636312.5],
        ))

    def test_load_control(self):
        result = self.summary("B")
        self.assertEqual(result["names"], ("stock", "consecutive", "grouped"))
        self.assertEqual(result["medians"], (1599167, 1540062.5, 1554146))
        wins = {(c["base"], c["trial"]): c["wins"] for c in result["comparisons"]}
        self.assertEqual(wins, {(0, 1): 46, (0, 2): 41, (1, 2): 18})
        self.assertIsNone(result["phases"])

    def test_report_and_perfetto_export(self):
        # Only diagnostic calls and their recorded worker intervals belong in the trace.
        for name, slices in (("A", 2 * (1 + 8 * 4)), ("B", 3 * (1 + 8))):
            with self.subTest(record=name):
                payload = recording(name)
                digest = sha256(payload).hexdigest().encode("ascii")
                html, scope = k3_phases.comparison_page(payload)
                self.assertEqual(scope, "workers")
                self.assertIn(digest, html)
                trace = k3_phases.comparison_trace(payload)
                self.assertTrue(trace.startswith(b"\x0a"))
                self.assertIn(digest, trace)
                self.assertEqual(trace.count(b"RuyiAI CPU comparison"), slices)
                self.assertEqual("打包 B".encode() in trace, name == "A")
                for call in json.loads(payload)["diagnostic"]:
                    self.assertIn(call["arm"].encode(), html)
                    self.assertIn(call["arm"].encode(), trace)

    def assert_rejected(self, sample):
        payload = json.dumps(sample).encode()
        for export in (k3_phases.comparison_page, k3_phases.comparison_trace):
            with self.subTest(export=export.__name__), self.assertRaises(ValueError):
                export(payload)

    def test_incomplete_round_block(self):
        sample = json.loads(recording("B"))
        sample["timed"].pop()
        self.assert_rejected(sample)

    def test_diagnostic_as_timing_sample(self):
        sample = json.loads(recording("A"))
        sample["timed"][0][0]["workers"] = sample["diagnostic"][0]["workers"]
        self.assert_rejected(sample)

    def test_invalid_phase_order(self):
        sample = json.loads(recording("A"))
        worker = sample["diagnostic"][0]["workers"][0]
        worker["ready"] = worker["a_done"] - 1
        self.assert_rejected(sample)

    def test_spurious_phase_in_worker_only_record(self):
        sample = json.loads(recording("B"))
        worker = sample["diagnostic"][0]["workers"][0]
        worker["b_done"] = worker["start"] + 1
        self.assert_rejected(sample)

    def test_incomplete_output_check(self):
        sample = json.loads(recording("A"))
        sample["checked_each"] -= 1
        self.assert_rejected(sample)


if __name__ == "__main__":
    unittest.main()
