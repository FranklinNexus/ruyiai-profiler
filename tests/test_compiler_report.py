"""In-memory synthetic comparisons. No compiler, running workload, or board required."""
from copy import deepcopy
from hashlib import sha256
import json
import unittest
from unittest.mock import patch

from ruyiai_profiler import compiler_report as report
from ruyiai_profiler import k3_phases


def digest(label):
    return sha256(label.encode()).hexdigest()


def fingerprint(identity):
    raw = {key: value for key, value in identity.items() if key != "fingerprint"}
    identity["fingerprint"] = digest(json.dumps(raw, sort_keys=True, separators=(",", ":")))


def artifact(stage, label):
    key = digest(label)
    return dict(sha256=key, size=len(label), path=f"artifacts/{key}.{stage}")


def environment(side):
    ident = dict(python_version="3.13.12", python_sha256=digest("python"),
                 triton_version="3.9.0", triton_sha256=digest("package"),
                 backend="triton.backends.triton_shared", driver_sha256=digest("driver"),
                 backend_compiler_sha256=digest("backend " + side), compiler_sha256=digest("compiler"),
                 tools_sha256={"llc": digest("llc")}, jit_sha256=digest("jit"),
                 libtriton_sha256=digest("libtriton"))
    fingerprint(ident)
    source = dict(file="attention.py", line=123, sha256=digest("source"))
    launch = dict(launch=1, kernel="_attn_fwd", grid=[1, 8, 1], start_ns=100, end_ns=500,
                  evidence="launcher_returned", source=source, compile_id=digest("compile " + side),
                  object_match=True, artifacts=dict(ttir=artifact("ttir", "same high IR"),
                                                   llir=artifact("llir", "LLVM " + side),
                                                   obj=artifact("obj", "object " + side)))
    return dict(identity=ident, events=[launch])


def tensor(rows, label, dtype="torch.float16"):
    return dict(shape=[1, 8, rows, 128], stride=[8*rows*128, rows*128, 128, 1],
                dtype=dtype, offset=0, sha256=digest(label))


def comparison():
    args = [tensor(1, "q"), tensor(4096, "k"), tensor(4096, "v")]
    cfg = dict(machine="riscv64", system="Linux", python="3.13.12", torch="2.8.0", threads=8,
               affinity=list(range(8)), interop=1, source_sha256=digest("source"), entry="attention",
               entry_line=300, entry_sha256=digest("source"), inputs=args,
               reference=tensor(1, "reference", "torch.float64"))
    rows = []
    start = 10_000_000_000
    # Median durations coincide. The median of paired changes is -12.5%.
    for round_no, (before, after) in enumerate(((1, 0.5), (10, 5), (4, 5), (6, 9)), 1):
        pair = [("before", before), ("after", after)]
        for side, ms in (pair if round_no % 2 else reversed(pair)):
            end = start + int(ms * 1_000_000)
            rows.append(dict(variant=side, round=round_no, start_ns=start, end_ns=end,
                             max_abs_error=round_no*0.0001, output_dtype="torch.float16"))
            start = end + 10
    return dict(schema="ruyi.compiler.compare.v1", scope="triton", workload="sdpa",
                seed=37, generated=True, source="attention.py", warmups=3, rounds=4,
                atol=0.01, rtol=0.01, condition=cfg, timed=rows,
                environments={side: environment(side) for side in ("before", "after")})


def diagnosis():
    env = environment("before")
    build = dict(kernel="_attn_fwd", compile_id=env["events"][0]["compile_id"],
                 start_ns=10, end_ns=80, evidence="compile_returned", cache_hit=None)
    return dict(schema="ruyi.compiler.probe.v1", mode="diagnostic", script_sha256=digest("source"),
                limits=["合成诊断"], compilations=[build], **env)


def payload(sample):
    return json.dumps(sample, ensure_ascii=False, allow_nan=False).encode()


class ComparisonTests(unittest.TestCase):
    def test_recompute_pair_changes_without_mixing_diagnostic_time(self):
        sample = comparison()
        expected = deepcopy(sample)
        stats = report.summary(sample)
        self.assertEqual(sample, expected)
        self.assertEqual((stats["before_ms"], stats["after_ms"]), (5, 5))
        self.assertEqual(stats["median_paired_change_pct"], -12.5)
        self.assertEqual((stats["faster_pairs"], stats["pairs"]), (2, 4))
        self.assertAlmostEqual(stats["max_abs_error"], 0.0004)
        self.assertIn("目标文件有变化", stats["interpretation"])
        sample["summary"] = stats
        self.assertEqual(report.summary(json.loads(payload(sample))), stats)

    def test_reject_inconsistent_inputs_or_samples(self):
        for path, value in (
            ("rounds", 3), ("warmups", False), ("rtol", float("inf")), ("atol", -1),
            ("condition.reference.dtype", "torch.float16"), ("condition.entry_line", -1),
            ("environments.before.events.0.source.line", 0),
            ("environments.before.events.0.end_ns", 100),
            ("condition.threads", 0), ("condition.source_sha256", "not-a-hash"),
            ("condition.inputs.0.stride", [1, 2]), ("condition.inputs.1.stride.0", -1),
            ("condition.inputs.2.offset", True), ("condition.inputs.0.sha256", "f"*63),
            ("condition.inputs.0.shape.2", 0), ("condition.inputs.1.shape.2", 4095),
            ("condition.inputs.0.shape.1", 1), ("condition.inputs.0.dtype", "torch.bfloat16"),
            ("condition.reference.shape.2", 2), ("condition.reference.sha256", "g"*64),
            ("timed.1.variant", "before"), ("timed.2.round", 1), ("timed.3.start_ns", 0),
            ("timed.1.end_ns", 1), ("timed.2.max_abs_error", float("nan")),
            ("timed.4.max_abs_error", -1), ("timed.7.output_dtype", "torch.float32"),
            ("environments.before.events.0.object_match", False),
            ("environments.after.events.0.evidence", "compile_returned"),
            ("environments.before.events.0.artifacts.obj.path", "artifacts/../wrong.obj"),
            ("environments.after.events.0.artifacts.llir.size", 0),
            ("environments.before.events.0.artifacts.obj.sha256", digest("changed bytes")),
            ("environments.before.events.0.grid.2", 0), ("environments.after.events", []),
        ):
            sample = comparison()
            target = sample
            parts = [int(p) if p.isdigit() else p for p in path.split(".")]
            for key in parts[:-1]:
                target = target[key]
            target[parts[-1]] = value
            with self.subTest(path=path), self.assertRaises(ValueError):
                report.summary(sample)

    def test_invalid_tools_and_uniformly_wrong_precision(self):
        d = comparison()
        ident = d["environments"]["after"]["identity"]
        ident["tools_sha256"]["llc"] = "unverified"
        fingerprint(ident)
        with self.assertRaises(ValueError):
            report.summary(d)
        d = comparison()
        for row in d["timed"]:
            row["output_dtype"] = "torch.float32"
        with self.assertRaises(ValueError):
            report.summary(d)

    def test_tampered_summary_or_fingerprint_rejected_at_both_imports(self):
        for kind in ("summary", "duration", "identity", "component"):
            sample = comparison()
            sample["summary"] = report.summary(sample)
            ident = sample["environments"]["after"]["identity"]
            if kind == "summary":
                sample["summary"]["faster_pairs"] = 4
            elif kind == "duration":
                sample["timed"][-1]["end_ns"] += 2_000_000
            elif kind == "component":
                ident["backend_compiler_sha256"] = "broken"
                fingerprint(ident)
            else:
                ident["backend_compiler_sha256"] = digest("other compiler")
            for read in (k3_phases.comparison_page, k3_phases.comparison_trace):
                with self.subTest(tamper=kind, reader=read.__name__), self.assertRaises(ValueError):
                    read(payload(sample))

    def test_no_compiler_claim_for_same_compiler_or_driver_only(self):
        sample = comparison()
        envs = sample["environments"]
        after = envs["after"]
        after["identity"] = deepcopy(envs["before"]["identity"])
        for changes in ({}, {"driver_sha256": digest("new launcher")}, {"triton_version": "3.9.1"}):
            after["identity"].update(changes)
            fingerprint(after["identity"])
            with self.subTest(changed=changes):
                self.assertIn("未检测到编译器组件变化", report.summary(sample)["interpretation"])
        after["identity"]["tools_sha256"]["llc"] = digest("new LLVM")
        fingerprint(after["identity"])
        self.assertIn("无法单独归因", report.summary(sample)["interpretation"])

    def test_component_change_with_identical_objects_is_explained(self):
        sample = comparison()
        before, after = [sample["environments"][k] for k in ("before", "after")]
        after["events"][0]["artifacts"]["obj"] = before["events"][0]["artifacts"]["obj"]
        self.assertIn("目标文件相同", report.summary(sample)["interpretation"])

    def test_different_interpreter_backend_or_kernel_rejected(self):
        for change in ("python_sha256", "backend", "kernel", "grid", "source", "line", "missing_sha"):
            sample = comparison()
            env = sample["environments"]["after"]
            event = env["events"][0]
            if change in ("python_sha256", "backend"):
                env["identity"][change] = digest("other") if change == "python_sha256" else "triton.backends.cpu"
                fingerprint(env["identity"])
            elif change == "kernel":
                event["kernel"] = "_attn_bwd"
            elif change == "grid":
                event["grid"] = [8, 1, 1]
            elif change == "line":
                event["source"]["line"] += 1
            else:
                event["source"]["sha256"] = None if change == "missing_sha" else digest("other kernel")
            with self.subTest(change=change), self.assertRaises(ValueError):
                report.summary(sample)

    def test_cpu_only_scope_must_not_contain_compiler_evidence(self):
        sample = comparison()
        sample.update(scope="cpu", workload="custom", generated=False)
        with self.assertRaises(ValueError):
            report.summary(sample)
        sample["environments"] = {name: dict(identity=None, events=[]) for name in ("before", "after")}
        self.assertIn("未核对 Triton", report.summary(sample)["interpretation"])
        self.assertNotIn("_attn_fwd", report.render(sample))


class ReportAndTraceTests(unittest.TestCase):
    def test_import_renders_no_external_links_and_trace_only_contains_warm_calls(self):
        sample = comparison()
        sample["summary"] = report.summary(sample)
        raw = payload(sample)
        page, scope = k3_phases.comparison_page(raw)
        self.assertEqual(scope, "calls")
        self.assertIsInstance(page, bytes)
        self.assertEqual(page.decode("utf-8"), report.render(sample))
        self.assertNotIn(b'href=', page)
        local = report.render(sample, local=True, standalone=True)
        self.assertIn('href="calls.pftrace"', local)
        self.assertIn('href="source.py.txt"', local)
        for side, env in sample["environments"].items():
            for item in env["events"][0]["artifacts"].values():
                self.assertIn(f'href="{side}/{item["path"]}"', local)
        with patch.object(report, "encode", wraps=report.encode) as encode:
            blob = k3_phases.comparison_trace(raw)
        tracks, slices = encode.call_args.args
        self.assertEqual(tracks, {1: "Before · CPU", 2: "After · CPU"})
        self.assertEqual(slices, [(1 if c["variant"] == "before" else 2,
                                  f'{c["variant"]} #{c["round"]}', c["start_ns"], c["end_ns"])
                                 for c in sample["timed"]])
        self.assertEqual(blob, report.trace(sample))
        self.assertIn(b"Warm synchronous CPU calls", blob)
        self.assertNotIn(b"_attn_fwd", blob)
        for _, label, _, _ in slices:
            self.assertEqual(blob.count(label.encode()), 1)

    def test_duplicate_json_keys_not_accepted(self):
        raw = b'{"scope":"cpu",' + payload(comparison())[1:]
        for read in (k3_phases.comparison_page, k3_phases.comparison_trace):
            with self.assertRaises(ValueError):
                read(raw)

    def test_diagnostic_uses_separate_tracks_and_no_fabricated_compile(self):
        d = diagnosis()
        bad = deepcopy(d)
        bad["events"][0]["evidence"] = "compile_returned"
        for read in (report.diagnostic, report.diagnostic_trace):
            with self.assertRaises(ValueError):
                read(bad)
        with patch.object(report, "encode", wraps=report.encode) as encode:
            blob = report.diagnostic_trace(d)
        tracks, slices = encode.call_args.args
        self.assertEqual(tracks, {1: "Host launcher", 2: "Compile API"})
        self.assertEqual(slices, [(1, "_attn_fwd #1", 100, 500), (2, "_attn_fwd #1", 10, 80)])
        self.assertIn(b"Triton diagnostic", blob)
        self.assertIn("可能命中缓存", report.diagnostic(d))
        d["compilations"].clear()
        self.assertIn("编译耗时未知", report.diagnostic(d))
        with patch.object(report, "encode", wraps=report.encode) as encode:
            report.diagnostic_trace(d)
        self.assertEqual(encode.call_args.args[1], [(1, "_attn_fwd #1", 100, 500)])
        d["events"][0]["end_ns"] = 100
        with self.assertRaises(ValueError):
            report.diagnostic_trace(d)

    def test_escape_untrusted_text_and_allow_only_expected_artifact_links(self):
        text = '<img src=x onerror="alert(1)">&'
        sample = comparison()
        sample["source"] = text
        d = diagnosis()
        d["limits"] = [text]
        for page in (report.render(sample), report.diagnostic(d)):
            self.assertNotIn("<img", page)
            self.assertIn("&lt;img src=x onerror=&quot;alert(1)&quot;&gt;&amp;", page)
            self.assertIn("default-src 'none'", page)
        env = environment("before")
        e = env["events"][0]
        e["kernel"] = text
        e["source"]["file"] = text
        e["artifacts"]["obj"]["path"] = 'javascript:alert(1)'
        html = report.evidence(env, local=True)
        self.assertNotIn("javascript:", html)
        self.assertNotIn("<img", html)
        self.assertIn("&lt;img", html)
