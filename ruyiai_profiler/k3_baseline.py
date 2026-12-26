"""Read paired FlagGems b1 / panel32 holdouts from the original K3 runner."""
from datetime import datetime
from hashlib import sha256
from html import escape
import re
from statistics import median

from .k3_evidence import build_evidence


_HEADER = {"mode", "arch", "host", "pid", "seed", "shape_mnk", "layout", "dtype", "rounds",
           "warmup_calls_per_implementation", "checked_elements_per_call", "identities",
           "start", "finish", "rows"}
_ROW = {"round", "position", "order", "label", "duration_ns"}
_ORDERS = {"AB": ("b1", "panel32"), "BA": ("panel32", "b1")}
_B1_SOURCE = "82f4d3226661245ef704b00de046585539c6af52e7f74090620e7ccfb62d6f70"
_LIMITS = ("本批只测无插桩的完整调用。打包、同步、加载和乘加各自的耗时，以及插桩开销均未测。"
           "不能由总耗时推断阶段原因，结果只适用于这组输入和这两份实现。")


def supports(sample):
    """Recognize the two-arm file family. Full validation happens in summary."""
    return (isinstance(sample, dict) and sample.get("mode") == "panel32"
            and "schema" not in sample and "rows" in sample and "shape_mnk" in sample
            and isinstance(sample.get("identities"), dict)
            and sample["identities"].keys() == {"b1", "panel32"})


def _require(valid, message):
    if not valid:
        raise ValueError(message)


def _int(value, low=1, high=2**63 - 1):
    return type(value) is int and low <= value <= high


def _text(value):
    return type(value) is str and 0 < len(value) <= 255 and value.isprintable() and bool(value.strip())


def _snapshot(value):
    _require(isinstance(value, dict) and value.keys() == {"utc", "loadavg", "governor", "freq_khz"}
             and _text(value["utc"]) and len(value["utc"]) == 20
             and all(value[k] is None or _text(value[k]) for k in ("loadavg", "governor", "freq_khz")),
             "环境快照字段无效")
    return datetime.strptime(value["utc"], "%Y-%m-%dT%H:%M:%SZ")


def _validate(sample):
    _require(supports(sample) and sample.keys() == _HEADER, "需要 b1 与 panel32 的双版本成对计时文件")
    _require(_int(sample["seed"], 0, 2**64 - 1) and _int(sample["pid"]) and _text(sample["host"])
             and sample["arch"] == "riscv64" and _snapshot(sample["start"]) <= _snapshot(sample["finish"]),
             "运行环境或采集起止时间无效")
    # The archived our_mm_out build only accepts this shape. The family
    # dispatcher and other layouts have different binary identities.
    dims = sample["shape_mnk"]
    _require(dims == [512, 256, 2048] and all(_int(n) for n in dims)
             and sample["dtype"] == "fp16" and sample["layout"] == "row-major",
             "尺寸、精度或布局与此 panel32 构建不符")
    ref = build_evidence("panel32")
    a, b = (sample["identities"][k] for k in _ORDERS["AB"])
    _require(a == dict(name="mm_smt_kernel", grid=[32, 1, 1], compiler_hash=ref["vendor_compiler_hash"],
                       mm_source_sha256=_B1_SOURCE) and all(_int(x) for x in a["grid"])
             and b == dict(symbol="our_mm_out", library_sha256=ref["specialized_sha256"]),
             "厂商内核、编译标识、源码或 panel32 库身份不匹配")
    checked = sample["checked_elements_per_call"]
    _require(_int(checked) and checked == dims[0] * dims[1], "缺少每次调用覆盖全部 M×N 输出的校验记录")
    n = sample["rounds"]
    _require(_int(sample["warmup_calls_per_implementation"]) and _int(n, 2) and n % 2 == 0
             and isinstance(sample["rows"], list) and len(sample["rows"]) == 2 * n,
             "预热、轮数或计时条数无效")


def _stats(pairs):
    ma, mb = map(median, zip(*pairs))
    return dict(rounds=len(pairs), medians=(ma, mb), ratio=mb / ma,
                delta_ns=median(b - a for a, b in pairs),
                change_pct=median(100 * (b - a) / a for a, b in pairs),
                wins=sum(b < a for a, b in pairs), ties=sum(b == a for a, b in pairs),
                losses=sum(b > a for a, b in pairs))


def summary(sample):
    """Read in acquisition order. Never sort broken or unbalanced records into pairs."""
    _validate(sample)
    pairs, orders = [], []
    rows = sample["rows"]
    for i in range(sample["rounds"]):
        first, second = rows[2*i:2*i+2]
        times = {}
        for pos, row in enumerate((first, second)):
            _require(isinstance(row, dict) and row.keys() == _ROW
                     and _int(row["round"], i, i) and _int(row["position"], pos, pos)
                     and _int(row["duration_ns"]) and row["label"] in _ORDERS["AB"]
                     and row["label"] not in times, f"第 {i+1} 轮的版本、位置或耗时无效")
            times[row["label"]] = row["duration_ns"]
        order = "AB" if first["label"] == "b1" else "BA"
        _require(first["order"] == second["order"] == ",".join(_ORDERS[order])
                 and (i % 2 == 0 or order != orders[-1]), f"第 {i+1} 轮的顺序标记或双轮均衡性无效")
        orders.append(order)
        pairs.append((times["b1"], times["panel32"]))
    groups = {order: _stats([p for p, o in zip(pairs, orders) if o == order]) for order in _ORDERS}
    return dict(**_stats(pairs), by_order=groups, pairs=pairs, orders=orders, names=_ORDERS["AB"],
                mnk=tuple(sample["shape_mnk"]), seed=sample["seed"],
                warmups=sample["warmup_calls_per_implementation"], checked=sample["checked_elements_per_call"])


def _title(data):
    dims = " × ".join(map(str, data["mnk"]))
    return f'K3 矩乘 · {dims}（M × N × K）· FP16 行主序 · 种子 {data["seed"]}'


def _coverage(data):
    return (f'采集脚本在返回后用 PyTorch 参考结果逐元素比较。记录注明每次检查 {data["checked"]:,} 个输出。'
            '文件没有输出张量或逐次结果摘要，离线只能核对记录并重算计时统计。')


def _order_note(data):
    ab, ba = (data["by_order"][k]["ratio"] for k in _ORDERS)
    return (f'先跑 b1 时中位耗时之比为 {ab:.3f}，先跑 panel32 时为 {ba:.3f}，各 {data["rounds"]//2} 对。'
            '两组按执行顺序拆分，不能据此认定差异由顺序造成。')


def report(sample):
    d = summary(sample)
    a, b = d["medians"]
    return (f'{_title(d)}\n每版预热 {d["warmups"]} 次，{d["rounds"]} 对完整调用中位耗时'
            f'为 FlagGems b1 {a/1e6:.4f} ms、panel32 {b/1e6:.4f} ms。\n'
            f'panel32 / b1 中位耗时之比 {d["ratio"]:.3f}（{100*(d["ratio"]-1):+.2f}%）。'
            f'同轮 panel32 − b1 的中位数 {d["delta_ns"]/1e6:+.4f} ms，'
            f'同轮相对变化中位数 {d["change_pct"]:+.2f}%。\n'
            f'panel32 更快 {d["wins"]} 对、更慢 {d["losses"]} 对、持平 {d["ties"]} 对。'
            f'{_order_note(d)}\n{_coverage(d)}\n{_LIMITS}')


def render(sample, payload: bytes, head: str) -> bytes:
    d = summary(sample)
    a, b = d["medians"]
    vendor, panel = (sample["identities"][k] for k in d["names"])
    html = [
        head.replace("矩乘优化对照", "K3 厂商基线对照"),
        f'<h1>{escape(_title(d))}</h1>',
        f'<p>厂商 FlagGems b1 与 K3 专项 panel32　·　每版预热 {d["warmups"]} 次　·　'
        f'{d["rounds"]} 对无插桩计时</p>',
        '<h2>完整调用中位耗时</h2><div class="stats">',
        f'<div>A　FlagGems b1<strong>{a/1e6:.4f} ms</strong></div>',
        f'<div>B　panel32<strong>{b/1e6:.4f} ms</strong></div>',
        f'<div>中位耗时之比 B / A<strong>{d["ratio"]:.3f}</strong></div>',
        f'<div>中位耗时变化<strong>{100*(d["ratio"]-1):+.2f}%</strong></div></div>',
        f'<p>panel32 更快 {d["wins"]} 对、更慢 {d["losses"]} 对、持平 {d["ties"]} 对。</p>',
        '<h2>同轮差值与执行顺序</h2>',
        '<p>每轮先算 B − A 和 (B / A − 1) × 100%，再分别取中位数。负值表示 panel32 更快。'
        '上方的比值先对两版各取中位数，再相除。</p>',
        '<table><thead><tr><th>顺序</th><th>对数</th><th>中位耗时之比</th><th>差值中位数（ms）</th>'
        '<th>相对变化中位数</th><th>panel32 更快</th></tr></thead><tbody>',
    ]
    for label, g in (("全部", d), ("先 b1", d["by_order"]["AB"]), ("先 panel32", d["by_order"]["BA"])):
        html.append(f'<tr><td>{label}</td><td>{g["rounds"]}</td><td>{g["ratio"]:.3f}</td>'
                    f'<td>{g["delta_ns"]/1e6:+.4f}</td><td>{g["change_pct"]:+.2f}%</td><td>{g["wins"]}</td></tr>')
    html.extend([
        f'</tbody></table><p>{escape(_order_note(d))}</p>',
        '<h2>测量范围与证据</h2>',
        '<p>从厂商原生启动函数或专项库函数调用前计到返回，包含当次打包、计算和同步。'
        '编译、输入准备、预热和输出检查不计时。</p>',
        f'<p>{escape(_coverage(d))}</p><p>{escape(_LIMITS)}</p>',
        '<details><summary>查看逐轮原始耗时</summary><table><thead><tr><th>轮次</th><th>先运行</th>'
        '<th>b1（ns）</th><th>panel32（ns）</th><th>差值（ns）</th></tr></thead><tbody>',
    ])
    for i, ((x, y), order) in enumerate(zip(d["pairs"], d["orders"]), 1):
        html.append(f'<tr><td>{i}</td><td>{escape(_ORDERS[order][0])}</td>'
                    f'<td>{x}</td><td>{y}</td><td>{y-x:+d}</td></tr>')
    html.extend([
        '</tbody></table></details>',
        f'<footer>输入文件 SHA-256　{sha256(payload).hexdigest()}',
        f'<br>b1 源码 SHA-256　{escape(vendor["mm_source_sha256"])}',
        f'<br>b1 编译标识　{escape(vendor["compiler_hash"])}',
        f'<br>panel32 库 SHA-256　{escape(panel["library_sha256"])}',
        '<br>实现标识取自记录并与归档标识核对，未加载或重新验证二进制文件。</footer></body></html>',
    ])
    return "".join(html).encode("utf-8")


# The recorder's completed session has a different input and timing protocol
# from the 48-pair holdouts above. Only fields in the JSON are consumed.
_SESSION = {"id", "started", "finished", "status", "error", "host", "events"}
_CALL = {"variant", "round", "start_ns", "end_ns", "duration_ns", "checked_values"}
_NAMES = {"b1": "FlagGems b1", "our": "panel32"}
_SOURCE = ("会话记录显示每次核对 131,072 个输出，未保存输入种子或输出张量。"
           "现有采集源码 board_capture.py 使用种子 20261202、行主序 FP16 和 PyTorch 参考结果。"
           "仅凭文件无法复核实际输入和数值。")
_SCOPE = ("首尾两段包含启动或返回路径上的工作，不能直接当作等待或同步时间。"
          "中段包含工作区间之间的空隙，无法拆分加载和乘加。"
          "每版只另录一次诊断，不能据此估算稳定的插桩开销。")


def supports_session(sample):
    return (isinstance(sample, dict) and sample.get("status") == "complete"
            and isinstance(sample.get("events"), list) and 13 <= len(sample["events"]) <= 211
            and isinstance(sample["events"][2], dict)
            and sample["events"][2].get("type") == "launch_identity"
            and sample["events"][2].get("specialized_layout") == "panel32")


def _check_workers(event):
    vendor = event["variant"] == "b1"
    workers = event["workers"]
    _require(isinstance(workers, list) and len(workers) == (32 if vendor else 8), "工作区间数量不符")
    ids, ends = {}, {}
    for index, row in enumerate(workers):
        _require(isinstance(row, list) and len(row) == 5 and all(type(n) is int for n in row),
                 "工作区间字段无效")
        cpu, last, tid, start, end = row
        _require(cpu == last == 8 + index % 8 and ends.get(cpu, event["start_ns"]) <= start < end <= event["end_ns"],
                 "CPU 编号、工作区间顺序或起止时间无效")
        ends[cpu] = end
        if vendor:
            _require(_int(tid, 1, 2**31-1) and ids.setdefault(tid, cpu) == cpu and len(ids) <= 8,
                     "厂商回调的线程标识不一致")
        else:
            _require(tid == -1, "panel32 采集格式未提供线程 ID")


def _session(sample):
    from .k3_session import summarize

    _require(supports_session(sample) and sample.keys() == _SESSION and sample["error"] is None
             and _text(sample["id"]) and re.fullmatch("[0-9a-f]{32}", sample["id"])
             and _text(sample["host"]) and _text(sample["started"]) and _text(sample["finished"]),
             "需要已完成的 panel32 双版本会话")
    start, end = (datetime.fromisoformat(sample[k]) for k in ("started", "finished"))
    _require(start.tzinfo and end.tzinfo and start <= end, "会话起止时间无效")
    events = sample["events"]
    n = len(events) - 11
    _require(n % 2 == 0, "无插桩调用未成对")
    kinds = (["stage", "stage", "launch_identity", "stage"] + ["sample"] * n +
             ["stage", "launch_identity", "stage", "diagnostic", "diagnostic", "stage", "complete"])
    ref = build_evidence("panel32")
    constants = dict(BLOCK_SIZE_M=64, BLOCK_SIZE_N=64, BLOCK_SIZE_K=256, MICRO_M=16, MICRO_K=8, MICRO_N=32)
    last = 0
    for i, (e, kind) in enumerate(zip(events, kinds)):
        _require(isinstance(e, dict) and e.get("type") == kind and _text(e.get("message")), "会话事件错序或缺失")
        fields = {"type", "message"}
        if i and kind != "complete":
            fields.add("shape")
            _require(e.get("shape") == [512, 256, 2048] and all(_int(x) for x in e["shape"]), "矩乘尺寸无效")
        if kind == "launch_identity":
            fields.update(("mode", "grid", "vendor", "specialized_library", "specialized_sha256", "specialized_layout"))
            _require(e.get("mode") == ("timed" if i == 2 else "marked")
                     and e.get("grid") == [32, 1, 1] and all(_int(x) for x in e["grid"])
                     and e.get("vendor") == dict(name="mm_smt_kernel", constants=constants,
                                                 compiler_hash=ref["vendor_compiler_hash"])
                     and all(_int(x) for x in e["vendor"]["constants"].values())
                     and e.get("specialized_library") == "lib-panel32.so", "运行身份不符")
        elif kind in ("sample", "diagnostic"):
            fields.update(_CALL)
            marked = kind == "diagnostic"
            pos = i - (n+7 if marked else 4)
            expected = ("b1", "our", "our", "b1")[pos % 4]
            _require(all(_int(e.get(k)) for k in _CALL - {"variant"}) and e.get("variant") == expected
                     and e["round"] == pos//2 + 1 and last <= e["start_ns"], "调用轮次、版本或时间错序")
            last = e["end_ns"]
            if marked:
                fields.add("workers")
                _require("workers" in e, "缺少工作区间")
                _check_workers(e)
        elif kind == "complete":
            fields.add("samples")
            _require(_int(e.get("samples"), n, n), "会话结束事件的计时条数不符")
        _require(e.keys() == fields, "会话事件字段无效")
    # Shared validator also checks both identities, complete output coverage,
    # duration arithmetic, and containment before building either trace.
    return summarize(events, expected_layout="panel32"), events[-4:-2]


def session_trace(sample):
    from .k3.k3_trace import timelines

    data, _ = _session(sample)
    return timelines(sample["events"], data["pairs"])[0]


def _segments(call):
    first = min(w[3] for w in call["workers"])
    last = max(w[4] for w in call["workers"])
    return first - call["start_ns"], last - first, call["end_ns"] - last


def session_report(sample):
    d, diagnostic = _session(sample)
    m = d["median_ns"]
    lines = [f'K3 矩乘 512 × 256 × 2048 · {d["pairs"]} 对无插桩完整调用中位耗时',
             f'FlagGems b1 {m["b1"]/1e6:.4f} ms，panel32 {m["our"]/1e6:.4f} ms'
             f'（{d["duration_change_percent"]:+.2f}%）',
             "各另录一次诊断，依次为首个工作区间前 / 首至末（含空隙） / 末至返回，单位为 ns。"]
    for call in diagnostic:
        lines.append(_NAMES[call["variant"]] + "　" + " / ".join(map(str, _segments(call))))
    return "\n".join([*lines, _SCOPE, _SOURCE])


def session_render(sample, payload, head):
    d, diagnostic = _session(sample)
    m = d["median_ns"]
    scale = max(c["duration_ns"] for c in diagnostic)
    html = [head.replace("矩乘优化对照", "K3 调用与工作区间"),
            '<h1>FlagGems b1 与 panel32 · K3 矩乘 512 × 256 × 2048</h1>',
            f'<h2>完整调用中位耗时 · {d["pairs"]} 对无插桩计时</h2><div class="stats">',
            f'<div>FlagGems b1<strong>{m["b1"]/1e6:.4f} ms</strong></div>',
            f'<div>panel32<strong>{m["our"]/1e6:.4f} ms</strong></div>',
            f'<div>panel32 相对 b1<strong>{d["duration_change_percent"]:+.2f}%</strong></div></div>',
            '<h2>插桩诊断 · 每版各一次，不计入上方统计</h2>',
            '<table><thead><tr><th>版本</th><th>首个工作区间前</th><th>首至末（含空隙）</th>'
            '<th>末至返回</th><th>完整调用</th></tr></thead><tbody>']
    for c in diagnostic:
        html.append(f'<tr><td>{_NAMES[c["variant"]]}</td>')
        html.extend(f'<td>{t/1000:.3f} µs</td>' for t in (*_segments(c), c["duration_ns"]))
        html.append('</tr>')
    html.extend(['</tbody></table>', f'<p>{_SCOPE}</p>',
                 '<h2>按 CPU 查看工作区间</h2><p>两版从各自调用起点对齐，共用同一刻度。'
                 '竖线表示调用返回，右列为该 CPU 上最后一个区间的结束时刻。颜色区分实现。</p>'])
    for arm, c in enumerate(diagnostic):
        origin = c["start_ns"]
        label = "32 个内核回调" if not arm else "8 个工作线程区间，未记录线程 ID"
        html.append(f'<div class="arm"><strong>{_NAMES[c["variant"]]}　·　{label}</strong>')
        for cpu in range(8, 16):
            html.append(f'<div class="lane"><span>CPU {cpu:02}</span><div class="rail">')
            for i, (core, _, tid, start, end) in enumerate(c["workers"]):
                if core != cpu:
                    continue
                title = f'区间 {i}　{(end-start)/1000:.3f} µs' + (f'　线程 {tid}' if tid > 0 else '')
                html.append(f'<span class="p{arm}" title="{title}" style="left:{100*(start-origin)/scale}%;'
                            f'width:{100*(end-start)/scale}%"></span>')
                last = end - origin
            html.append(f'<span class="end" style="left:{100*c["duration_ns"]/scale}%"></span></div>'
                        f'<b>{last/1e6:.4f} ms</b></div>')
        html.append(f'<div class="lane"><span></span><div class="ticks"><span>0</span>'
                    f'<span>{scale/1e6:.4f} ms</span></div></div></div>')
    html.append(f'<p>{_SOURCE}</p><footer>文件 SHA-256　{sha256(payload).hexdigest()}'
                f'<br>b1 编译标识　{escape(d["vendor"]["compiler_hash"])}'
                f'<br>panel32 库 SHA-256　{escape(d["specialized_sha256"])}</footer></body></html>')
    return "".join(html).encode("utf-8")
