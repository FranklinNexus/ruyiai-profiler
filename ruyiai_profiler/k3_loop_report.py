"""Offline validation, paired statistics and Perfetto output for one loop capture."""

from collections import defaultdict
import re
from statistics import median, quantiles

if __package__:
    from .k3.k3_trace import encode
else:  # Standalone copy next to k3_trace.py on the runner.
    from k3_trace import encode


_STEP = ("copy_a", "copy_b", "prepare", "dot", "carry")
_SITES = (*_STEP, "writeback")
_HASHES = {"llir", "instrumented_llir", "original_obj", "instrumented_obj",
           "inputs", "reference", "harness"}
_FIELDS = {"schema", "platform", "shape_mnk", "tile_mnk", "threads", "k_steps",
           "grid", "sites", "hashes", "warmups", "rounds", "calls"}
_CALL = {"round", "warmup", "arm", "start_ns", "end_ns", "checked", "output_sha256", "blocks"}
_ORIGIN_HASHES = ("script_sha256", "compiler_sha256", "compile_id")

SCOPE = ("计时覆盖独立 OpenMP 同步网格的分派、块执行和同步，排除编译、Python 和结果校验。"
         "复测使用新运行的输入，无法据此确认与原调用的输入内容相同。")

PHASE_LABELS = {
    "setup": "块初始化",
    "copy_a": "A 读取与转换",
    "copy_b": "B 读取与转换",
    "prepare": "累加器准备",
    "dot": "乘加循环（含内部访存）",
    "carry": "结果合并及循环维护",
    "writeback": "转换与写回",
    "finish": "块收尾",
}
LIMITS = (
    "每个正式 B 轮选最后结束的线程，并列取编号最小者。阶段并列最长时各计一次。",
    "跨轮分位数按样本排序后线性插值。占比先按每轮所选线程的块内合计计算，再取中位数。",
    "这些描述性统计只能说明观测到的耗时分布，不能证明耗时原因。",
    "A 不含内部探针，B 加入探针。两组差值衡量插桩扰动，不能当作优化收益。",
    "剔除预热后，按同轮 (B−A)/A 计算扰动百分比，再取中位数。整次同步调用单独计时。",
    "分段时间包含探针开销，乘加循环还含内部访存。无法据此分离指令耗时或认定硬件瓶颈。",
    "线程合计仅含该线程的块区间。并行线程可能重叠，不能相加作为整次调用耗时。",
    "首尾和线程块间的空隙未细分，不能认定为纯等待。线程号仅表示采集到的工作线程。",
    "校验依据是记录中的检查数量和摘要。host_test 仅用于本机验证，不能作为 K3 性能数据。",
)


def _check(ok, message):
    if not ok:
        raise ValueError(message)


def _integer(value, name, low=0, high=2**63 - 1):
    _check(type(value) is int and low <= value <= high, f"invalid {name}")
    return value


def _keys(obj, expected, name):
    _check(isinstance(obj, dict) and obj.keys() == set(expected), f"invalid {name} fields")


def _digest(value, name):
    _check(isinstance(value, str) and re.fullmatch("[0-9a-f]{64}", value), f"invalid {name}")


def _validate_origin(origin):
    _keys(origin, {"launch", "board", "affinity", *_ORIGIN_HASHES}, "origin")
    _integer(origin["launch"], "origin.launch", 1, 10_000)
    _check(origin["board"] == "SpacemiT K3 Pico ITX", "invalid origin.board")
    for name in _ORIGIN_HASHES:
        _digest(origin[name], f"origin.{name}")
    cpus = origin["affinity"]
    # Match the affinity bounds used by k3_review for a source recording.
    _check(isinstance(cpus, list) and 1 <= len(cpus) <= 4096, "invalid origin.affinity")
    last = -1
    for cpu in cpus:
        last = _integer(cpu, "origin.affinity", last + 1, 65535)


def _dimensions(values, name):
    _check(isinstance(values, list) and len(values) == 3, f"invalid {name}")
    return tuple(_integer(v, name, 1) for v in values)


def _order(number):
    return "AB" if number % 2 else "BA"


def _validate_blocks(blocks, count, threads, phases, duration, where):
    _check(isinstance(blocks, list) and len(blocks) == count, f"{where}: wrong block count")
    intervals = defaultdict(list)
    for index, block in enumerate(blocks):
        at = f"{where} block {index}"
        # One thread index followed by a boundary on either side of each phase.
        _check(isinstance(block, list) and len(block) == len(phases) + 2, f"{at}: wrong mark count")
        thread = _integer(block[0], f"{at} thread", 0, threads - 1)
        previous = -1
        for offset in block[1:-1]:
            previous = _integer(offset, f"{at} increasing offset within call", previous + 1, duration)
        # The return after the last probe can fit in a single clock tick.
        _integer(block[-1], f"{at} finish", previous, duration)
        intervals[thread].append((block[1], block[-1]))
    # Block ids are stable across scheduling choices, not necessarily temporal.
    for thread, rows in intervals.items():
        rows.sort()
        _check(all(a[1] <= b[0] for a, b in zip(rows, rows[1:])),
               f"{where}: overlapping blocks on thread {thread}")


def phase_count(steps, compact):
    return 6 if compact else 5 * steps + 3


def phase_order(steps, compact=False):
    if compact:
        return ("setup", "copy_a", "copy_b", "dot", "writeback", "finish")
    return ("setup",) + _STEP * steps + ("writeback", "finish")


def _validate(sample):
    is_k3 = isinstance(sample, dict) and sample.get("platform") == "k3"
    _keys(sample, _FIELDS | {"origin"} if is_k3 else _FIELDS, "sample")
    _check(sample["schema"] == "ruyi.cpu.loops.v1", "invalid loop schema")
    _check(sample["platform"] in ("k3", "host_test"), "invalid platform")
    if is_k3:
        _validate_origin(sample["origin"])
    m, n, k = _dimensions(sample["shape_mnk"], "shape_mnk")
    bm, bn, bk = _dimensions(sample["tile_mnk"], "tile_mnk")
    _check(m % bm == n % bn == k % bk == 0, "shape must contain whole tiles")
    threads = _integer(sample["threads"], "threads", 1, 64)
    steps = _integer(sample["k_steps"], "k_steps", 1)
    grid = _integer(sample["grid"], "grid", 1)
    _check(steps == k // bk and grid == (m // bm) * (n // bn), "inconsistent k_steps or grid")
    warmups = _integer(sample["warmups"], "warmups", 1, 32)
    rounds = _integer(sample["rounds"], "rounds", 2, 128)
    _check(rounds % 2 == 0, "expected an even number of measured rounds")
    compact = steps == 1 and isinstance(sample["sites"], dict) and len(sample["sites"]) == 4
    _check((warmups + rounds) * grid * phase_count(steps, compact) <= 100_000, "too many loop phases")
    phases = phase_order(steps, compact)
    sites = tuple(dict.fromkeys(phases[1:-1]))
    _keys(sample["sites"], sites, "sites")
    line = 0
    for site in sites:
        line = _integer(sample["sites"][site], f"sites.{site} line", line + 1)
    hashes = sample["hashes"]
    _keys(hashes, _HASHES, "hashes")
    for name, digest in hashes.items():
        _digest(digest, f"hashes.{name}")
    _check(hashes["llir"] != hashes["instrumented_llir"]
           and hashes["original_obj"] != hashes["instrumented_obj"],
           "expected distinct original and instrumented artifacts")

    calls = sample["calls"]
    _check(isinstance(calls, list) and len(calls) == 2 * (warmups + rounds), "wrong call count")
    previous = 0
    for index, call in enumerate(calls):
        warmup = index < 2 * warmups
        number = index // 2 + 1 - (0 if warmup else warmups)
        arm = _order(number)[index % 2]
        where = f"call {index} (expected {'warmup' if warmup else 'round'} {number} {arm})"
        _keys(call, _CALL, where)
        _check(call["warmup"] is warmup and call["arm"] == arm
               and _integer(call["round"], "round") == number, f"{where}: invalid order")
        start = _integer(call["start_ns"], f"{where} start_ns", previous)
        previous = _integer(call["end_ns"], f"{where} end_ns", start + 1)
        _check(_integer(call["checked"], "checked") == m * n
               and call["output_sha256"] == hashes["reference"], f"{where}: output mismatch")
        _validate_blocks(call["blocks"], grid if arm == "B" else 0, threads,
                         phases, previous - start, where)
    return phases


def _duration(call):
    return call["end_ns"] - call["start_ns"]


def _detail(pair, call, phases):
    groups = defaultdict(list)
    for index, block in enumerate(call["blocks"]):
        groups[block[0]].append((index, block))
    workers = []
    for thread, blocks in sorted(groups.items()):
        blocks.sort(key=lambda row: row[1][1])
        first, last = blocks[0][1][1], blocks[-1][1][-1]
        times = dict.fromkeys(phases, 0)
        for _, block in blocks:
            for phase, start, end in zip(phases, block[1:], block[2:]):
                times[phase] += end - start
        total = sum(times.values())
        workers.append(dict(thread=thread, blocks=[i for i, _ in blocks], phases_ns=times,
                            first_ns=first, last_ns=last, total_ns=total, gap_ns=last - first - total))
    end = max(w["last_ns"] for w in workers)
    latest = [w["thread"] for w in workers if w["last_ns"] == end]
    return dict(pair, workers=workers, head_ns=min(w["first_ns"] for w in workers),
                tail_ns=pair["b_ns"] - end, last_thread=latest[0], last_threads=latest)


def _last_worker_phases(workers):
    """One observation per measured round, even on a tie for last to finish."""
    result = {}
    for phase in workers[0]["phases_ns"]:
        times, shares = [], []
        largest = 0
        for worker in workers:
            duration = worker["phases_ns"][phase]
            if not duration:  # All finishes on this worker were below clock resolution.
                continue
            times.append(duration)
            shares.append(100 * duration / worker["total_ns"])
            largest += duration == max(worker["phases_ns"].values())
        q1 = q3 = times[0] if times else None
        if len(times) >= 2:
            q1, _, q3 = quantiles(times, n=4, method="inclusive")
        result[phase] = dict(observed_rounds=len(times), largest_rounds=largest,
                             q1_ns=q1, median_ns=median(times) if times else None, q3_ns=q3,
                             median_share_pct=median(shares) if shares else None)
    return result


def summary(sample) -> dict:
    """Use measured pairs only. All worker timestamps are relative to B's start."""
    phases = _validate(sample)
    calls = sample["calls"][2 * sample["warmups"]:]
    pairs, details, last_workers = [], [], []
    for index in range(0, len(calls), 2):
        first, second = calls[index:index + 2]
        a, b = (first, second) if first["arm"] == "A" else (second, first)
        x, y = _duration(a), _duration(b)
        pair = dict(round=a["round"], order=_order(a["round"]), a_ns=x, b_ns=y,
                    change_pct=100 * (y - x) / x,
                    actual_threads=len({block[0] for block in b["blocks"]}))
        detail = _detail(pair, b, phases)
        details.append(detail)
        pairs.append(dict(pair, last_thread=detail["last_thread"]))
        last_workers.append(next(w for w in detail["workers"] if w["thread"] == detail["last_thread"]))
    # Compare twice the median in integer ns. Resolve equal distances by round.
    ordered = sorted(p["b_ns"] for p in pairs)
    mid = len(ordered) // 2
    twice = ordered[mid - 1] + ordered[mid]
    closest = min(details, key=lambda p: abs(2 * p["b_ns"] - twice))
    unresolved = sum(row[-1] == row[-2] for c in calls for row in c["blocks"])
    limits = list(LIMITS)
    absent = [phase for phase in _SITES if phase not in sample["sites"]]
    if absent:
        limits.append("单步 K 没有独立的累加器准备和跨步合并，两个阶段不适用。A、B 读取区间含各自缓冲区分配和转换。")
    if unresolved:
        limits.append("部分块收尾未分辨，未画区间，合计只计可分辨部分。所选线程收尾全部未分辨的轮次不计入收尾分位数。")
    return dict({k: v for k, v in sample.items() if k not in ("schema", "calls")},
                schema="ruyi.cpu.loops.summary.v1", scope=SCOPE, pairs=pairs, limits=limits,
                not_applicable=absent,
                last_worker_phases=_last_worker_phases(last_workers),
                unresolved_finish_count=unresolved,
                a_median_ns=median(p["a_ns"] for p in pairs), b_median_ns=median(ordered),
                paired_pct=median(p["change_pct"] for p in pairs),
                by_order_pct={order: median(p["change_pct"] for p in pairs if p["order"] == order)
                              for order in ("AB", "BA")},
                representative=closest)


def trace(sample) -> bytes:
    """Encode every synchronous call and measured B phases on nonoverlapping tracks."""
    phases = _validate(sample)
    platform = sample["platform"]
    tracks = {1: f"{platform} | 同步调用"}
    slices, annotations = [], {}
    hashes = sample["hashes"]
    evidence = dict(scope=SCOPE, llir_sha256=hashes["llir"],
                    instrumented_llir_sha256=hashes["instrumented_llir"], inputs_sha256=hashes["inputs"])
    if platform == "k3":
        origin = sample["origin"]
        evidence.update(origin)
        evidence["affinity"] = ",".join(map(str, origin["affinity"]))
    for call in sample["calls"]:
        number, arm = call["round"], call["arm"]
        prefix = f"{'预热' if call['warmup'] else '正式'} {number} | {arm}"
        label = f"{prefix} | {'无内部探针' if arm == 'A' else '有探针'}"
        start = call["start_ns"]
        slices.append((1, label, start, call["end_ns"]))
        hash_key = "original_obj" if arm == "A" else "instrumented_obj"
        annotations[label] = dict(evidence, round=number, arm=arm, warmup=int(call["warmup"]),
                                  order=_order(number), object_sha256=hashes[hash_key],
                                  checked=call["checked"], output_sha256=call["output_sha256"])
        if call["warmup"] or arm == "A":
            continue
        for block_id, block in enumerate(call["blocks"]):
            thread = block[0]
            tracks[2 + thread] = f"{platform} | B 线程 {thread}"
            for i, phase in enumerate(phases):
                if block[i + 1] == block[i + 2]:
                    continue
                fields = dict(round=number, arm=arm, thread=thread, block_id=block_id, phase=phase,
                              llir_sha256=hashes["llir"])
                if platform == "k3":
                    fields["launch"] = sample["origin"]["launch"]
                label = f"{prefix} | T{thread} | 块 {block_id}"
                if phase in _STEP:
                    fields["k_step"] = (i - 1) // len(_STEP) + 1
                    label += f" | K{fields['k_step']}"
                if phase in _SITES:
                    fields["llir_line"] = sample["sites"][phase]
                label += f" | {phase} · {PHASE_LABELS[phase]}"
                annotations[label] = fields
                slices.append((2 + thread, label, start + block[i + 1], start + block[i + 2]))
    return encode(tracks, slices, annotations=annotations, category=f"{platform} CPU loops")
