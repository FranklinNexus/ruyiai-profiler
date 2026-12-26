"""Review same-input CPU retests or archived K3 matmul trials."""

import argparse
from itertools import combinations, permutations
import json
from pathlib import Path
import re
from statistics import median
import sys

from . import k3_review
from .k3.dispatch import FAMILY_SHA256


PHASES = ("Pack B", "Pack A", "Grid sync", "Compute + status check")
MARKS = ("start", "b_done", "a_done", "ready", "end")


def _check(ok, message):
    if not ok:
        raise ValueError(message)


def _integer(value, field, minimum=0):
    _check(type(value) is int and minimum <= value < 2**64, f"invalid {field}")
    return value


def _arms(row, where, count):
    _check(isinstance(row, list) and len(row) == count, f"{where}: expected {count} calls")
    names = tuple(call["arm"] for call in row)
    _check(all(isinstance(n, str) and n.strip() and n.isprintable() for n in names)
           and len(set(names)) == count, f"{where}: expected {count} distinct arms")
    return names


def _interval(call, previous, where):
    start = _integer(call["start"], "start")
    end = _integer(call["end"], "end")
    _check(previous <= start < end < 2**63, f"{where}: overlapping or invalid call interval")
    return end - start


def _workers(call, phased):
    workers = call["workers"]
    _check(isinstance(workers, list) and workers, "expected diagnostic workers")
    grid = {}
    durations = []
    for i, worker in enumerate(workers):
        where = f"{call['arm']} worker {i}"
        cpu = _integer(worker["cpu0"], "cpu0")
        _check(cpu == _integer(worker["cpu1"], "cpu1") and cpu not in grid,
               f"{where}: changed or duplicate CPU")
        grid[cpu] = _integer(worker["vlen"], "vlen", 1)
        if not phased:
            _check(not any(key in worker for key in MARKS[1:-1]), f"{where}: unexpected phase marks")
            _interval(worker, call["start"], where)
            _check(worker["end"] <= call["end"], f"{where}: worker ends after call")
            continue
        stamps = [_integer(worker[key], key) for key in MARKS]
        spans = [b - a for a, b in zip(stamps, stamps[1:])]
        _check(call["start"] <= stamps[0] and stamps[-1] <= call["end"] and min(spans) > 0,
               f"{where}: invalid phase boundaries")
        durations.append(spans)
    if not phased:
        return grid, None
    _check(max(w["a_done"] for w in workers) <= min(w["ready"] for w in workers),
           "grid sync finished before all workers arrived")
    return grid, [median(column) for column in zip(*durations)]


def phase_summary(sample):
    """Assign letters by diagnostic order and compare only calls from the same round."""
    _check(sample["clock"] == "CLOCK_MONOTONIC_RAW", "expected CLOCK_MONOTONIC_RAW")
    seed = _integer(sample["seed"], "seed")
    m, n, k = (_integer(x, "mnk", 1) for x in sample["mnk"])
    dtype = sample["dtype"]
    _check(isinstance(dtype, str) and dtype.strip() and dtype.isprintable(), "invalid dtype")
    checked = _integer(sample["checked_each"], "checked_each", 1)
    _check(checked == m * n, "checked_each must equal M*N")
    warmups = _integer(sample["warmups_per_arm"], "warmups_per_arm", 1)
    diagnostic = sample["diagnostic"]
    _check(isinstance(diagnostic, list) and len(diagnostic) in (2, 3), "expected two or three arms")
    count = len(diagnostic)
    names = _arms(diagnostic, "diagnostic", count)
    libs = sample["libraries"]
    _check(isinstance(libs, dict) and set(libs) == set(names)
           and all(isinstance(h, str) and re.fullmatch(r"[0-9a-fA-F]{64}", h) for h in libs.values())
           and len({h.lower() for h in libs.values()}) == count, "expected distinct library SHA-256 hashes")

    timed = sample["timed"]
    orders = set(permutations(names))
    _check(isinstance(timed, list) and timed and len(timed) % len(orders) == 0,
           f"expected complete blocks of {len(orders)} timed rounds")
    times = {name: [] for name in names}
    previous = 0
    balance = "AB/BA" if count == 2 else "all six orders"
    for i, row in enumerate(timed):
        where = f"round {i + 1}"
        order = _arms(row, where, count)
        if i % len(orders) == 0:
            remaining = orders.copy()
        _check(order in remaining, f"{where}: expected {balance} in each block")
        remaining.remove(order)
        for call in row:
            _check("workers" not in call, f"{where}: diagnostic workers in timed call")
            times[call["arm"]].append(_interval(call, previous, where))
            previous = call["end"]

    phases = []
    grid = None
    for call in diagnostic:
        _interval(call, previous, "diagnostic")
        previous = call["end"]
        current, spans = _workers(call, phased=count == 2)
        _check(grid is None or grid == current, "diagnostic CPU sets or vector lengths differ")
        grid = current
        if spans is not None:
            phases.append(spans)

    comparisons = []
    for i, j in combinations(range(count), 2):
        base, trial = times[names[i]], times[names[j]]
        deltas = [y - x for x, y in zip(base, trial)]
        comparisons.append(dict(base=i, trial=j, wins=sum(d < 0 for d in deltas),
                                ties=deltas.count(0), delta=median(deltas),
                                change_pct=median(100*d/x for d, x in zip(deltas, base))))
    result = dict(seed=seed, mnk=(m,n,k), dtype=dtype, checked=checked, warmups=warmups,
                  names=names, rounds=len(timed), medians=tuple(median(times[n]) for n in names),
                  comparisons=comparisons, workers=len(grid), phases=tuple(phases) if phases else None)
    if count == 2:
        result.update(pairs=len(timed), **{k: comparisons[0][k] for k in ("wins", "ties", "delta")})
    return result


def report(sample):
    from . import k3_retest, k3_baseline
    if k3_baseline.supports(sample):
        return k3_baseline.report(sample)
    if k3_baseline.supports_session(sample):
        return k3_baseline.session_report(sample)
    if isinstance(sample, dict) and sample.get("schema") == "ruyi.cpu.loops.v1":
        from .k3_loop_report import summary
        return json.dumps(summary(sample), indent=2)
    if isinstance(sample, dict) and "schema" in sample:
        return k3_retest.report(sample)
    result = phase_summary(sample)
    m, n, k = result["mnk"]
    seed, dtype = result["seed"], result["dtype"]
    checked, warmups = result["checked"], result["warmups"]
    if result["phases"] is None:
        rounds = result["rounds"]
        lines = [
            f"K3 matmul | seed {seed} | {dtype} M={m} N={n} K={k}",
            f"Reported by capture: {checked} outputs checked/call, {warmups} warm-ups/arm.",
            f"Timed calls only: {rounds} rounds, all six orders {rounds//6} times each.",
            "Full call medians: " + ", ".join(f"{name} {duration/1e6:.3f} ms"
                                               for name, duration in zip(result["names"], result["medians"])),
        ]
        for c in result["comparisons"]:
            trial, base = result["names"][c["trial"]], result["names"][c["base"]]
            lines.append(f"{trial} vs {base}: median paired change {c['change_pct']:+.2f}% | "
                         f"{trial} faster {c['wins']}/{rounds}, ties {c['ties']}")
        lines.append("Diagnostics only record worker intervals. No phase or instruction timings.")
        return "\n".join(lines)
    a, b = result["names"]
    left, right = result["phases"]
    ma, mb = result["medians"]
    pairs = result["pairs"]
    lines = [
        f"K3 matmul | seed {seed} | {dtype} M={m} N={n} K={k} | A={a}, B={b}",
        f"Reported by capture: {checked} outputs checked/call, {warmups} warm-ups/arm.",
        f"Timed calls only: {pairs} pairs, each arm first {pairs//2} times.",
        f"Median: A {ma/1e6:.3f} ms, B {mb/1e6:.3f} ms | B vs A {100*(mb-ma)/ma:+.1f}%",
        f"Median paired B-A: {result['delta']/1e6:+.3f} ms | B faster {result['wins']}/{pairs}, "
        f"ties {result['ties']}",
        f"Separate diagnostics: one call/arm, medians across {result['workers']} workers (ms).",
        f"{'Phase':<24} {'A':>10} {'B':>10} {'B-A':>10}",
    ]
    for label, x, y in zip(PHASES, left, right):
        lines.append(f"{label:<24} {x/1e6:10.4f} {y/1e6:10.4f} {(y-x)/1e6:+10.4f}")
    lines.append("Do not sum parallel workers. Phase changes are clues, not a causal breakdown of speedup.")
    return "\n".join(lines)


def _route_pairs(rows, group, count):
    diagnostic = group == "diag"
    _check(isinstance(rows, list) and rows and (len(rows) == 2 if diagnostic else len(rows) % 4 == 0),
           f"{group}: expected complete pairs")
    pairs = []
    for i in range(0, len(rows), 2):
        number = i // 2 + 1
        order = "AB" if number % 2 else "BA"
        times = {}
        for arm, row in zip(order, rows[i:i+2]):
            where = f"{group} pair {number} {arm}"
            _check(_integer(row["pair"], "pair") == number and row["arm"] == arm,
                   f"{where}: expected alternating AB/BA pairs")
            _check(row["exact"] is True and _integer(row["checked"], "checked") == count,
                   f"{where}: incomplete output check")
            _check(_integer(row["out_version"], "out_version") == "AB".index(arm),
                   f"{where}: unexpected output version")
            times[arm] = _integer(row["elapsed_ns"], "elapsed_ns", 1)
        pairs.append((order, times["A"], times["B"]))
    return pairs


def _stats(pairs):
    return dict(pairs=len(pairs), median_A_ms=median(x for _, x, y in pairs)/1e6,
                median_B_ms=median(y for _, x, y in pairs)/1e6,
                median_paired_ratio=median(x/y for _, x, y in pairs),
                faster_B_pairs=sum(y < x for _, x, y in pairs),
                ties=sum(y == x for _, x, y in pairs))


def _route_summary(run, diag, timing):
    env = run["environment"]
    _check(diag["mode"] == "diag" and timing["mode"] == "timing"
           and _integer(diag["pid"], "pid", 1) != _integer(timing["pid"], "pid", 1),
           "expected separate diagnostic and timing processes")
    for key in ("script_sha256", "torch", "source_sha256", "a_b_ref_sha256", "seed", "mnk", "spec"):
        _check(diag[key] == timing[key], f"recordings disagree on {key}")
    sources = diag["source_sha256"]
    hashes = diag["a_b_ref_sha256"]
    _check(isinstance(sources, dict) and set(sources) == {
        "profile_matmul.py", "test_performance_matmul.py", "auto_cpu.py", "dispatch.py"
    } and isinstance(hashes, list) and len(hashes) == 3, "expected source and input/reference hashes")
    for digest in hashes + list(sources.values()):
        k3_review._sha(digest, "source, input or reference")
    _check(diag["script_sha256"] == run["script_sha256"] and diag["torch"] == env["torch"]
           and sources["auto_cpu.py"] == env["adapter_sha256"], "diagnostic identity mismatch")
    for receipt in (diag, timing):
        _integer(receipt["seed"], "seed")
        for key, length in (("mnk", 3), ("spec", 5)):
            values = receipt[key]
            _check(isinstance(values, list) and len(values) == length
                   and all(type(x) is int and x > 0 for x in values), f"invalid {key}")
    m, n, k = diag["mnk"]
    grid, bm, bn, bk, threads = diag["spec"]
    _check(grid == ((m+bm-1)//bm) * ((n+bn-1)//bn) and k % bk == 0, "inconsistent tile configuration")
    a, b = run["events"]
    _check(a["selected"] == "original" and b["selected"] == "panel32"
           and a["executed_sha256"] == a["compiled_object_sha256"]
           and b["executed_sha256"] == FAMILY_SHA256, "expected original and panel32 family routes")
    _check(a["compile_id"] == b["compile_id"] and a["compiled_object_sha256"] == b["compiled_object_sha256"],
           "different compiled objects or compilation IDs")
    for event in (a, b):
        _check(event["shape_mnk"] == diag["mnk"] and event["kernel"] == "matmul_kernel_aligned"
               and event["dtype"] == "float16" and event["grid"] == [grid, 1, 1]
               and event["threads"] == threads, "diagnostic launch configuration mismatch")
    _route_pairs(diag["calls"], "diag", m*n)
    warmup = _route_pairs(timing["warmup"], "warmup", m*n)
    pairs = _route_pairs(timing["calls"], "timing", m*n)
    return dict(mnk=diag["mnk"], seed=diag["seed"], dtype=a["dtype"], threads=threads,
                trace_sha256=run["files"]["trace.pftrace"],
                A=a["selected"], B=b["selected"], checked_each=m*n, warmup_pairs=len(warmup),
                timed_pairs=[dict(order=order, A_ns=x, B_ns=y) for order, x, y in pairs],
                by_order={order: _stats([p for p in pairs if p[0] == order]) for order in ("AB", "BA")},
                scope="Routes observed in diagnostics only. Timed calls checked output versions, "
                      "not execution paths.", **_stats(pairs))


def route_summary(directory):
    """Recompute from the paired calls, never from timing.json's saved summary."""
    root = Path(directory)
    k3_review.checked_stat(root, directory=True)
    try:
        run = k3_review.validated_run(root / "diagnostic")
        receipts = [json.loads(k3_review.read_bounded(root / name, k3_review.MAX_MANIFEST_BYTES),
                               object_pairs_hook=k3_review._unique) for name in ("diag.json", "timing.json")]
        return _route_summary(run, *receipts)
    except (KeyError, TypeError, RecursionError, OverflowError) as exc:
        raise ValueError(f"Invalid route evidence: {exc}") from exc


def _route_report(result):
    lines = [
        f"K3 matmul | seed {result['seed']} | {result['dtype']} MNK={result['mnk']} | "
        f"{result['threads']} threads | A=original, B=panel32",
        f"{result['checked_each']} outputs exact/call; excluded diagnostics and "
        f"{result['warmup_pairs']} warm-up pairs.",
    ]
    for order, stats in [("All", result), *result["by_order"].items()]:
        lines.append(f"{order}: median A {stats['median_A_ms']:.3f} ms, B {stats['median_B_ms']:.3f} ms | "
                     f"median paired A/B {stats['median_paired_ratio']:.2f}x | "
                     f"B faster {stats['faster_B_pairs']}/{stats['pairs']}, ties {stats['ties']}")
    return "\n".join(lines + [result["scope"]])


def main(argv=None):
    parser = argparse.ArgumentParser(prog="ruyi-profiler pairs", description=__doc__)
    parser.add_argument("sample", type=Path, help="CPU retest or K3 comparison JSON, or directory with diagnostic/, diag.json and timing.json.")
    parser.add_argument("--html", type=Path, help="Write a new offline report for a comparison JSON.")
    args = parser.parse_args(argv)
    try:
        if args.sample.is_dir():
            _check(not args.html, "Use --html with a comparison JSON")
            print(_route_report(route_summary(args.sample)))
        else:
            payload = k3_review.read_bounded(args.sample, k3_review.MAX_MANIFEST_BYTES)
            if args.html:
                from .k3_phases import render
                _check(args.html.suffix.lower() == ".html", "Expected an .html output file")
                page = render(payload)
                with args.html.open("xb") as output:
                    output.write(page)
                print(args.html)
            else:
                print(report(json.loads(payload, object_pairs_hook=k3_review._unique)))
    except (OSError, ValueError, KeyError, TypeError, OverflowError, RecursionError) as exc:
        print(f"Invalid pairs sample: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
