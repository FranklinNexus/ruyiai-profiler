"""Findings for a validated, single-thread ruyi.cpu.launch.v1 trace.

Only the union of the observed host intervals is attributed. Neither static
instructions nor gaps establish a cause. Absolute clocks stay in Python ints.
"""
from hashlib import sha256
from pathlib import Path

from .k3 import auto_cpu
from .k3_review import launch_diagnosis


def _ms(ns):
    return "<0.001" if 0 < ns < 1000 else f"{ns / 1e6:.3f}"


def _selection(manifest):
    """Explain the recorded route without re-running the adapter or predicting a hit."""
    # A 'shape' decision is relative to the compiled object's expected shape.
    # An unrecognized digest can reach that branch before the object check.
    try:
        digest = sha256(Path(auto_cpu.__file__).read_bytes()).hexdigest()
    except OSError:
        return {}
    # Earlier releases used the same eligibility table before grid timing.
    if manifest.get("environment", {}).get("adapter_sha256") not in {
            digest, "a665d99f8f54fbe8978a707aabecfa3af79dd280990a22a326278c6deccbe1fe",
            "637121286b788f85dbf6a14eebc3a5c8cb25a977d03565a31eaff4eb00799cb2",
            "9d2959ad521308f55435babd8288058b200831607ffe0633fc267c0fe556157d"}:
        return {}
    family = {mnk: spec[-1] for mnk, spec in auto_cpu.FAMILY_OBJECTS.values()}
    hints = {}
    for n, e in enumerate(manifest["events"], 1):
        if e["reason"] != "shape" or not e.get("shape_mnk"):
            continue
        mnk = tuple(e["shape_mnk"])
        threads = family.get(mnk)
        if mnk not in auto_cpu.APPROVED_MNK:
            hints[str(n)] = dict(label="尺寸未覆盖", detail="panel32 尚未验证这组矩阵尺寸，本次执行 Triton 原内核。")
        elif threads and threads != e["threads"] and e.get("dtype") == "float16":
            setting = f'{e["threads"]} 线程' if e["threads"] else "运行时默认"
            hints[str(n)] = dict(label=f"仅验证 {threads} 线程",
                                 detail=f"本次线程设置为{setting}。该尺寸的专项仅验证了 {threads} 线程，"
                                        "还需匹配编译对象和数据布局。")
    return hints


def diagnose(manifest, *, routes=None, attention=None):
    events = manifest["events"]
    ranked = launch_diagnosis(events)
    total, build = ranked["total_ns"], ranked["build_ns"]
    span = events[-1]["end_ns"] - events[0]["start_ns"]
    gaps = [b["start_ns"] - a["end_ns"] for a, b in zip(events, events[1:])]
    if any(t < 0 for t in gaps) or sum(gaps) + total != span:
        raise ValueError("Expected ordered, non-overlapping host launches")
    top = ranked["groups"][0]
    focus = top["representative"]
    kernel = top["config"].get("kernel") or "未命名内核"
    count = len(top["launches"])
    findings = []

    def note(kind, title, evidence, action, launch=None):
        findings.append(dict(kind=kind, title=title, evidence=evidence, next=action, launch=launch))

    basis = "扣除已记录的构建后，" if build else ""
    if build is None:
        basis = "未记录完整构建时间，按含构建的总时长排序。"
    if ranked["execution_ns"] is not None:
        basis = "按同步执行时间排序，"
    evidence = f"{basis}{kernel} 这组配置共 {count} 次，累计 {_ms(top['rank_ns'])} ms。"
    if top["later_no_build_median_ns"] is not None:
        later = top["later_no_build_count"]
        native_mid = top["later_execution_median_ns"]
        label = "同步执行" if native_mid is not None else "调用"
        evidence += f"后续 {later} 次未观察到构建，{label}中位数 {_ms(native_mid or top['later_no_build_median_ns'])} ms。"
        action = "核对各次输入和输出，另测关闭采集后的重复调用。"
    elif count == 1:
        action = "此配置只有一次。固定输入在同一进程重复执行，分别核对首次和后续耗时。"
    else:
        action = "补齐构建计时并检查各次输入，再判断重复开销。"
    if attention:
        cases = attention["cases"]
        slower = [c for c in cases if c["median_us"]["candidate"] > c["median_us"]["direct"]]
        faster = sum(c["median_us"]["candidate"] < c["median_us"]["direct"] for c in cases)
        action = (f"看独立热调用：相对直接写回，候选在 {faster} 组中位耗时更低，{len(slower)} 组更高。"
                  "按输入尺寸检查融合和回退，诊断时间不用于算加速比。")
    elif routes:
        action = (f"另测 {routes['pairs']} 对同输入热调用，候选更快 {routes['faster_B_pairs']} 对。"
                  "按先后顺序拆开比较，再判断是否适合启用。")
    note("hotspot", f"累计耗时最高的配置 · 调用 {focus:03d}", evidence, action, focus)
    if blocks := events[focus-1].get("blocks"):
        ends = {}
        for thread, _, end in blocks:
            ends[thread] = max(ends.get(thread, 0), end)
        latest = max(ends, key=ends.get)
        longest = max(range(len(blocks)), key=lambda i: blocks[i][2]-blocks[i][1])
        thread, a, b = blocks[longest]
        _, ny, nz = events[focus-1]["grid"]
        xyz = (longest // (ny*nz), longest // nz % ny, longest % nz)
        spread = max(ends.values()) - min(ends.values())
        evidence = f"线程 {thread} 的块 {xyz} 耗时最长，为 {_ms(b-a)} ms。"
        if len(ends) > 1:
            evidence += (f"线程 {latest} 最后结束，各线程结束时差 {_ms(spread)} ms。"
                         "时差不能直接当作等待时间。")
        note("grid", f"调用 {focus:03d} · {len(blocks)} 个计算块", evidence,
             "固定输入复查长块是否总在同一坐标。检查分块边界和数据布局，关闭诊断后交错复测。", focus)
    if build:
        built = [(b["end_ns"] - b["start_ns"], n) for n, e in enumerate(events, 1)
                 if (b := e.get("launcher_build"))]
        duration, n = max(built, key=lambda pair: pair[0])
        remaining = events[n-1]["end_ns"] - events[n-1]["start_ns"] - duration
        repeat = sum(g["later_build_count"] for g in ranked["groups"])
        note("build", f"启动库构建占启动总时长的 {build / total:.1%}",
             f"{len(built)} 次启动包含构建。{n:03d} 构建 {_ms(duration)} ms，余下 {_ms(remaining)} ms 含加载、调度和执行。",
             f"同配置在首次之后还有 {repeat} 次构建，检查缓存与编译条件。" if repeat
             else "先分开统计首次准备成本和后续运行时间。", n)
    if span > total:
        pos = max(range(len(gaps)), key=gaps.__getitem__)
        note("gap", f"启动之间有 {_ms(span-total)} ms 未归类",
             f"最长一段在 {pos+1:03d} 和 {pos+2:03d} 之间，持续 {_ms(gaps[pos])} ms。"
             "这段时间可能有其他工作，无法据此认定 CPU 空闲。",
             "在调用方分别标记输入准备、算子调用和结果校验，再对齐时间线。", pos+1)
    selection = _selection(manifest)
    unmatched = [n for n, event in enumerate(events, 1) if event["reason"] == "shape"]
    if unmatched:
        labels = "、".join(f"{n:03d}" for n in unmatched[:5]) + (" 等" if len(unmatched) > 5 else "")
        note("selection", f"{len(unmatched)} 次未匹配专项配置",
             f"调用 {labels} 使用了原始 Triton 对象。仅凭执行路径无法估算性能损失。",
             "查阅下方交替对照，关注候选先跑和后跑时的差异。" if routes else
             "先确认该尺寸有正确的候选实现，再用相同输入、线程和精度交替对照。", unmatched[0])
    return dict(schema="ruyi.findings.v1", trace_sha256=manifest["files"]["trace.pftrace"],
                span_ns=span, launch_ns=total, gap_ns=span-total, build_ns=build, execution_ns=ranked["execution_ns"],
                launch_count=len(events), config_count=len(ranked["groups"]), findings=findings,
                selection=selection)
