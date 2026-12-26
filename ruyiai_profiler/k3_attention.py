"""Verify the explicit short-attention experiment without executing any input code."""
import hashlib
import json
import math
from statistics import median

from .k3.k3_trace import encode
from .k3_review import read_bounded, checked_stat, _unique


SIDES = ("upstream", "direct", "candidate")
CASES = (
    ([1, 2, 11, 17], False), ([1, 2, 11, 17], True),
    ([2, 3, 16, 16], True), ([1, 2, 32, 32], False),
    ([1, 2, 33, 16], True), ([1, 2, 16, 33], False),
)
ORDERS = ((0, 1, 2), (2, 1, 0), (1, 2, 0), (0, 2, 1), (2, 0, 1), (1, 0, 2))
ROUNDS = 18
MODES = ("normal", "tie", "scaled")
# Pin the reviewed implementations: source and run agreeing is insufficient if both change.
SOURCES = {
    "attention_trial.py": "2a376f345f9f0019a9097a23075f0a7333dc0161816c9da3ebccedc4198480af",
    "sdpa_ref.py": "987a2e940dd20b400827326a83a64d2ef61ab1997578508f871fbc32aee371d3",
    "sdpa_direct.py": "4a2791e74fabe1344f8b58897aa9ac81882a2f23bedd25838e9928df47871ad2",
    "sdpa_fused.py": "6ff2e15422b4c1592d2aa8be42555233789875f066bbc4b216c8587c197bad70",
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def compare(base, candidate):
    """Ratios of medians; signs and wins refer to the second implementation."""
    ref, new = median(base), median(candidate)
    return {
        "speedup": round(ref / new, 6),
        "time_change_pct": round(100 * (new / ref - 1), 6),
        "faster": sum(b < a for a, b in zip(base, candidate)),
        "tied": sum(b == a for a, b in zip(base, candidate)),
        "slower": sum(b > a for a, b in zip(base, candidate)),
    }


def errors(case, index):
    warm, extra = case["max_abs"], case["extra"]
    require(len(warm) == 3, f"Case {index}: missing primary result")
    expected = [(mode, side) for mode in MODES for side in range(3)]
    require([(r["mode"], r["side"]) for r in extra] == expected,
            f"Case {index}: invalid extra checks")
    require(all(type(r["side"]) is int and r["passed"] is True for r in extra),
            f"Case {index}: failed PyTorch check")
    # A conservative gate for this fixture: even the largest absolute error fits
    # atol alone. The on-board assert_close also allows rtol * abs(reference).
    for value in warm + [r["max_abs"] for r in extra]:
        require(type(value) in (int, float) and math.isfinite(value) and 0 <= value <= 1e-5,
                f"Case {index}: invalid error or above absolute gate: {value!r}")
    return {"primary_including_warmup": warm, **{
        mode: [r["max_abs"] for r in extra if r["mode"] == mode] for mode in MODES
    }}


def warm_trial(root):
    checked_stat(root, directory=True)
    checked_stat(root / "attention", directory=True)
    raw = read_bounded(root / "warm.json", 1 << 20)
    data = json.loads(raw, object_pairs_hook=_unique)
    require(data["sources"] == SOURCES, "Unrecognized experiment sources")
    for name, digest in SOURCES.items():
        require(hashlib.sha256(read_bounded(root / "attention" / name, 1 << 20)).hexdigest() == digest,
                f"Source mismatch: {name}")
    require((data["seed"], data["auto"], data["threads"]) == (121406, "0", "0"),
            "Unexpected seed, automatic selection or thread setting")
    require(len(data["cases"]) == len(CASES), "Incomplete case matrix")
    require(type(data["torch"]) is str and len(data["torch"]) <= 128
            and isinstance(data["affinity"], list) and len(data["affinity"]) <= 4096
            and all(type(cpu) is int and 0 <= cpu < 65536 for cpu in data["affinity"]),
            "Invalid trial environment")
    slices, annotations, results = [], {}, []
    previous = 0
    for idx, case in enumerate(data["cases"]):
        shape, causal = CASES[idx]
        require(case["shape"] == shape and case["causal"] is causal,
                f"Case {idx}: unexpected shape or mask")
        numeric = errors(case, idx)
        short = max(shape[2:]) <= 32
        route = "short fused" if short else "direct three-stage"
        names = ("Upstream", "Direct", f"Candidate ({route})")
        dims = "x".join(map(str, shape))
        mask = "causal" if causal else "bidirectional"
        durations = [[], [], []]
        require(len(case["samples"]) == ROUNDS * 3, f"Case {idx}: wrong sample count")
        for j, row in enumerate(case["samples"]):
            number, slot = divmod(j, 3)
            order = ORDERS[number % len(ORDERS)]
            require(len(row) == 4 and all(type(v) is int for v in row)
                    and row[:2] == [number, order[slot]], f"Case {idx} sample {j}: invalid order")
            _, side, start, end = row
            require(previous < start < end < 2**63, f"Case {idx} sample {j}: overlapping or invalid clock")
            previous = end
            durations[side].append(end - start)
            label = f"{names[side]} | {dims} {mask} | round {number:02d}"
            slices.append((1, label, start, end))
            annotations[label] = {
                "case_index": idx, "round": number, "side": side, "slot": slot,
                "shape": dims, "mask": mask, "implementation": SIDES[side],
                "source": ("sdpa_ref.py", "sdpa_direct.py", "sdpa_fused.py")[side],
                "measurement": "Warm Python call; branch names inferred from source. Validation outside.",
            }
        upstream, direct, candidate = durations
        results.append({
            "case_index": idx, "shape": shape, "causal": causal,
            "expected_candidate_branch": route,
            "max_abs_by_side": numeric,
            "median_us": {name: median(d) / 1000 for name, d in zip(SIDES, durations)},
            "range_us": {name: [min(d) / 1000, max(d) / 1000] for name, d in zip(SIDES, durations)},
            "direct_vs_upstream": compare(upstream, direct),
            "candidate_vs_upstream": compare(upstream, candidate),
            "candidate_vs_direct": compare(direct, candidate),
        })

    trace = encode({1: "K3 FP32 SDPA | warm Python calls"}, slices, annotations=annotations,
                   category="K3 FP32 SDPA")
    summary = {
        "scope": "Explicit implementations, auto off. Inputs prepared; output allocation and synchronous "
                 "execution included. Excludes warmup, reference and checks. Not a model or kernel trace.",
        "environment": {key: data[key] for key in ("seed", "auto", "threads", "affinity", "torch")},
        "sources_sha256": SOURCES, "warm_sha256": hashlib.sha256(raw).hexdigest(),
        "trace_sha256": hashlib.sha256(trace).hexdigest(),
        "clock": "CLOCK_MONOTONIC_RAW", "origin_ns": slices[0][2], "intervals": len(slices),
        "sides": SIDES, "rounds_per_case": ROUNDS, "order_cycle": ORDERS,
        "cycles_per_case": ROUNDS // len(ORDERS), "warmup_rounds": 3,
        "extra_checks_passed": sum(len(case["extra"]) for case in data["cases"]),
        "max_abs": max(max(values) for case in results for values in case["max_abs_by_side"].values()),
        "validation": "Board: torch.testing.assert_close(atol=1e-5, rtol=1e-4). "
                      "Offline: recorded max_abs <= 1e-5 and extra pass flags, no tensor replay.",
        "cases": results,
    }
    return summary, trace


def paired_trial(root, diagnostic):
    """Match the two separate invocations by test entry, environment and launch order."""
    try:
        summary, trace = warm_trial(root)
    except (IndexError, AttributeError, RecursionError, OverflowError, KeyError, TypeError) as err:
        raise ValueError("Invalid warm attention trial") from err
    env = diagnostic["environment"]
    require(diagnostic["script_sha256"] == SOURCES["attention_trial.py"]
            and env["machine"] == "riscv64" and env.get("board", "").startswith("SpacemiT K3")
            and all(env.get(k) == summary["environment"][k] for k in ("torch", "affinity")),
            "Attention script, CPU affinity or runtime does not match")
    events = diagnostic["events"]
    offset = 0
    for case in summary["cases"]:
        case["launch_range"] = None
        if case["case_index"] not in (0, 1, 4, 5):
            continue
        batch, heads, length, dim = case["shape"]
        s, d = (length + 7) // 8, (dim + 7) // 8
        stages = [("_score_kernel", [s,s,1]), ("_softmax_kernel", [length,1,1]),
                  ("_value_kernel", [s,d,1])] * (batch * heads)
        short = [("_short_sdpa_kernel", [batch * heads,1,1])]
        expected = stages * 2 + (short if max(length, dim) <= 32 else stages)
        case["launch_range"] = [offset + 1, offset + len(expected)]
        for kernel, grid in expected:
            require(offset < len(events), "Incomplete attention diagnostic")
            event = events[offset]
            require(event.get("kernel") == kernel and event["grid"] == grid
                    and event["threads"] == 0 and event["selected"] == "original"
                    and event["reason"] in ("other_kernel", "disabled") and event.get("compile_id"),
                    f"Unexpected attention launch at {offset + 1}")
            offset += 1
    require(offset == len(events), "Unexpected extra attention launches")
    return summary, trace
