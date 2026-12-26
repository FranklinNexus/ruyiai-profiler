"""Read-only HTML projection of one validated paired CPU loop capture."""

from hashlib import sha256
from statistics import median

from .k3_loop_report import PHASE_LABELS, phase_order, summary


_STYLE = """
.scroll{overflow-x:auto}.scroll table{white-space:nowrap}.scroll .rail{min-width:130px}
.rail.timeline{min-width:380px;height:19px;background:#eef1f6}
.timeline .block{box-shadow:0 0 0 1px #fff;z-index:1;pointer-events:none}
.setup,.finish{background:#8290a8}.copy_a{background:#007f79}.copy_b{background:#29b4b2}
.prepare{background:#b17dcf}.dot{background:#3866cf}.carry{background:#ec9a36}.writeback{background:#bf5475}
.legend span{white-space:nowrap;color:#37455b;font-size:13px}
.fraction{display:inline-block;width:6vw;max-width:90px;height:8px;margin-left:8px}
details{margin:12px 0}details table{margin-top:6px}code{overflow-wrap:anywhere}
@media(max-width:620px){.fraction{display:none}.phase td:first-child{max-width:8em;white-space:normal}}
"""


def _time(ns):
    if ns < 1000:
        return f"{ns:g} ns"
    if ns < 1_000_000:
        return f"{ns / 1000:.3f} μs"
    return f"{ns / 1_000_000:.3f} ms"


def _phase_time(ns):
    # Only finish may have identical endpoints. A zero sum is below resolution.
    return _time(ns) if ns else "未分辨"


def _percent(share):
    return f"{share:.1f}%" if share >= 0.1 else "&lt;0.1%"


def _rounds(data):
    stats = data["last_worker_phases"]
    most = max(row["largest_rounds"] for row in stats.values())
    yield (f'<h2>跨轮观察 · {data["rounds"]} 轮正式 B 组</h2>'
           '<p>每轮选最后结束的线程，并列取编号最小者。占比按该线程的块内总时间计算。'
           '多个阶段并列最长时分别计数。</p>')
    unresolved = data["unresolved_finish_count"]
    if unresolved:
        yield (f'<p><strong>正式轮中有 {unresolved} 个块的收尾起止读数相同。</strong>'
               '收尾合计只含可分辨区间，未分辨不代表零耗时。'
               f'收尾分位数可用 {stats["finish"]["observed_rounds"]} 轮。</p>')
    yield ('<div class="scroll"><table class="phase"><thead><tr><th>阶段</th><th>耗时中位数</th>'
           '<th>第 25 至 75 百分位</th><th>块内占比中位数</th><th>耗时居首 / 有效轮数</th></tr></thead><tbody>')
    for key in stats:
        label = PHASE_LABELS[key]
        row = stats[key]
        style = ' class="focus"' if row["largest_rounds"] == most else ''
        yield f'<tr{style}><td>{label}</td><td>{_phase_time(row["median_ns"])}</td>'
        if row["observed_rounds"]:
            yield (f'<td>{_time(row["q1_ns"])} 至 {_time(row["q3_ns"])}</td>'
                   f'<td>{_percent(row["median_share_pct"])}</td>'
                   f'<td>{row["largest_rounds"]} / {row["observed_rounds"]}</td>')
        else:
            yield '<td>—</td><td>—</td><td>—</td>'
        yield '</tr>'
    yield ('</tbody></table></div><p>高亮标出耗时居首次数最多的阶段。'
           '这些描述性统计不能证明耗时原因，也不能把各阶段中位数相加还原一次调用。</p>')


def _phases(data, worker):
    rep = data["representative"]
    thread = worker["thread"]
    others = [w for w in rep["workers"] if w["thread"] != thread]
    largest = max(worker["phases_ns"].values())
    tie = len(rep["last_threads"]) > 1
    who = (f'{len(rep["last_threads"])} 个线程并列最后结束，选看 T{thread}' if tie
           else f'最后结束的线程 T{thread}')
    yield f'<h2>代表轮 · 第 {rep["round"]} 轮 B 组　{who}</h2>'
    yield (f'<p>本轮 B 耗时 {_time(rep["b_ns"])}，最接近 B 的中位数。'
           f'T{thread} 在调用开始后 {_time(worker["last_ns"])} 结束，'
           f'共处理 {len(worker["blocks"])} 个块，块内合计 <strong>{_time(worker["total_ns"])}</strong>。</p>')
    yield (f'<div class="scroll"><table class="phase"><thead><tr><th>阶段</th><th>T{thread} 耗时</th>'
           f'<th>占 T{thread} 块内时间</th><th>其他线程中位数</th><th>原 LLIR 行号</th></tr></thead><tbody>')
    for phase in worker["phases_ns"]:
        label = PHASE_LABELS[phase]
        duration = worker["phases_ns"][phase]
        share = 100 * duration / worker["total_ns"]
        other = _phase_time(median(w["phases_ns"][phase] for w in others)) if others else "—"
        line = data["sites"].get(phase, "—")
        style = ' class="focus"' if duration == largest else ''
        title = f"{label} · 最长" if duration == largest else label
        yield f'<tr{style}><td title="{phase}">{title}</td><td>{_phase_time(duration)}</td>'
        if duration:
            yield (f'<td>{_percent(share)}<span class="rail fraction"><span class="{phase}" '
                   f'style="left:0;width:{share:.6f}%"></span></span></td>')
        else:
            yield '<td>—</td>'
        yield f'<td>{other}</td><td>{line}</td></tr>'
    yield ('</tbody></table></div>'
           '<p>高亮为该线程累计耗时最长的阶段。各线程处理的块数可能不同。'
           'LLIR 是编译器生成的 LLVM 中间代码，行号对应加探针前的阶段入口。</p>')


def _workers(rep, blocks, threads, steps):
    scale = rep["b_ns"]
    present = rep["workers"][0]["phases_ns"]
    phases = phase_order(steps, "carry" not in present)
    yield (f'<h2>同一轮的线程分布 · 记录到 {rep["actual_threads"]} 个线程，配置 {threads} 个</h2>'
           '<p>横轴从 B 调用开始到返回。高亮行标出最后结束的线程。悬停查看块、K 步和区间耗时。</p>'
           '<div class="legend">')
    for phase in present:
        label = PHASE_LABELS[phase]
        if phase != "finish":
            yield f'<span><i class="{phase}"></i>{"初始化与收尾" if phase == "setup" else label}</span>'
    yield ('</div><div class="scroll"><table><thead><tr><th>线程</th><th>块数</th>'
           f'<th>0 至 {_time(scale)}</th><th>首块开始</th><th>末块结束</th>'
           '<th>块内合计</th><th>块间空隙</th></tr></thead><tbody>')
    for w in rep["workers"]:
        last = w["thread"] in rep["last_threads"]
        style = ' class="focus"' if last else ''
        yield (f'<tr{style}><td>T{w["thread"]}</td><td>{len(w["blocks"])}</td>'
               '<td><div class="rail timeline">')
        for index in w["blocks"]:
            start, end = blocks[index][1], blocks[index][-1]
            yield (f'<span class="block" title="块 {index} · {end-start} ns" '
                   f'style="left:{100*start/scale:.6f}%;width:{100*(end-start)/scale:.6f}%"></span>')
            for i, phase in enumerate(phases):
                left, right = blocks[index][i+1:i+3]
                if left == right:
                    continue
                step = f" · K{(i-1)//5+1}" if 1 <= i < len(phases)-2 else ""
                title = f"块 {index}{step} · {PHASE_LABELS[phase]} · {right-left} ns"
                yield (f'<span class="{phase}" title="{title}" '
                       f'style="left:{100*left/scale:.6f}%;width:{100*(right-left)/scale:.6f}%"></span>')
        yield '</div></td>'
        for field in ("first_ns", "last_ns", "total_ns", "gap_ns"):
            yield f'<td>{_time(w[field])}</td>'
        yield '</tr>'
    yield ('</tbody></table></div>'
           f'<p>调用开始至首块 {_time(rep["head_ns"])}，末块结束至返回 {_time(rep["tail_ns"])}。'
           '首尾和块间空隙没有细分，不能认定为纯等待。线程可并行，不能相加推算调用耗时。</p>')
    yield ('<details><summary>展开各线程的阶段合计（ns）</summary>'
           '<div class="scroll"><table><thead><tr><th>线程</th>')
    for phase in present:
        yield f'<th>{PHASE_LABELS[phase]}</th>'
    yield '</tr></thead><tbody>'
    for w in rep["workers"]:
        yield f'<tr><td>T{w["thread"]}</td>'
        for phase in present:
            yield f'<td>{w["phases_ns"][phase] or "未分辨"}</td>'
        yield '</tr>'
    yield '</tbody></table></div></details>'
    yield (f'<p>在工作台打开「Perfetto · 线程诊断」，搜索 <code>正式 {rep["round"]} | B | T{rep["last_thread"]} |</code>'
           ' 查看逐块、逐 K 步的区间。只有正式轮 B 组展开到线程阶段。</p>')


def _pairs(data):
    order = data["by_order_pct"]
    yield (f'<h2>探针对整次同步调用的影响 · {data["rounds"]} 对</h2><div class="stats">'
           f'<div>A 无内部探针 · 中位数<strong>{_time(data["a_median_ns"])}</strong></div>'
           f'<div>B 有探针 · 中位数<strong>{_time(data["b_median_ns"])}</strong></div>'
           f'<div>同轮扰动中位数<strong>{data["paired_pct"]:+.2f}%</strong></div></div>'
           f'<p>先 A 后 B 为 {order["AB"]:+.2f}%，先 B 后 A 为 {order["BA"]:+.2f}%，'
           f'各 {data["rounds"]//2} 轮。每组剔除 {data["warmups"]} 次预热，'
           '逐轮计算 (B − A) / A 后取中位数。正值表示 B 更慢，差异含运行波动，不能当作优化收益。</p>')
    yield ('<details><summary>逐轮计时与顺序（ns）</summary><div class="scroll"><table><thead>'
           '<tr><th>轮次</th><th>顺序</th><th>A</th><th>B</th><th>扰动</th><th>B 线程数</th>'
           '<th>所选线程</th></tr></thead><tbody>')
    for pair in data["pairs"]:
        style = ' class="focus"' if pair["round"] == data["representative"]["round"] else ''
        yield (f'<tr{style}><td>{pair["round"]}</td><td>{pair["order"]}</td><td>{pair["a_ns"]}</td>'
               f'<td>{pair["b_ns"]}</td><td>{pair["change_pct"]:+.2f}%</td><td>{pair["actual_threads"]}</td>'
               f'<td>T{pair["last_thread"]}</td></tr>')
    yield '</tbody></table></div></details>'


def render(sample, payload: str | bytes, head: str) -> bytes:
    """Use k3_phases.HEAD. The enclosing workbench provides the workers trace button."""
    data = summary(sample)
    rep = data["representative"]
    worker = next(w for w in rep["workers"] if w["thread"] == rep["last_thread"])
    call = next(c for c in sample["calls"] if not c["warmup"] and c["arm"] == "B"
                and c["round"] == rep["round"])
    raw = payload.encode("utf-8") if isinstance(payload, str) else payload
    host = data["platform"] == "host_test"
    source = "本机验证（host_test）" if host else "K3 采集"
    origin = data.get("origin")
    shape = " × ".join(map(str, data["shape_mnk"]))
    tile = " × ".join(map(str, data["tile_mnk"]))
    checked = data["shape_mnk"][0] * data["shape_mnk"][1]
    html = [
        head.replace("矩乘优化对照", "矩乘循环诊断").replace("独立优化对照", source)
            .replace("</style>", _STYLE + "</style>"),
        f'<h1>矩乘循环诊断 · {shape}</h1>',
        '<p><strong>本机验证数据，不能作为 K3 性能证据。</strong></p>' if host else
        f'<p>{origin["board"]}　·　来源调用 #{origin["launch"]}　·　原始 LLIR SHA-256 '
        f'<code>{data["hashes"]["llir"][:16]}…</code></p>',
        f'<p>分块 M × N × K 为 {tile}　·　{data["grid"]} 个输出块　·　每块沿 K 循环 {data["k_steps"]} 步</p>',
        f'<p>{data["scope"]}</p>',
        '<p>单步 K 的独立准备和跨步合并不适用。A、B 读取区间包括各自的缓冲区分配和精度转换。</p>' if data["not_applicable"] else '',
        *_rounds(data),
        *_phases(data, worker),
        *_workers(rep, call["blocks"], data["threads"], data["k_steps"]),
        *_pairs(data),
        '<h2>证据边界</h2>',
        '<p>各阶段包含探针开销。读取和转换没有拆开，乘加循环包含内部访存。'
        '仅凭本次记录，无法分离单条指令耗时或认定缓存、带宽等硬件瓶颈。</p>',
        f'<p>记录显示每次检查 {checked:,} 个输出，摘要均与参考一致。离线报告未重新计算矩阵结果。</p>',
        '<footer><details><summary>来源、文件与编译产物的 SHA-256 摘要</summary>',
        f'采集文件　{sha256(raw).hexdigest()}',
    ]
    if origin:
        html.extend([f'<br>来源调用　#{origin["launch"]} · {origin["board"]}',
                     f'<br>允许使用的 CPU 编号　{", ".join(map(str, origin["affinity"]))}',
                     f'<br>来源脚本　{origin["script_sha256"]}',
                     f'<br>编译器　{origin["compiler_sha256"]}',
                     f'<br>编译标识 compile_id　{origin["compile_id"]}'])
    for key, name in (("inputs", "输入"), ("reference", "参考输出"), ("harness", "测试程序"),
                      ("llir", "原始 LLIR"), ("instrumented_llir", "插桩 LLIR"),
                      ("original_obj", "A 目标文件"), ("instrumented_obj", "B 目标文件")):
        html.append(f'<br>{name}　{data["hashes"][key]}')
    html.append('</details></footer></body></html>')
    return "".join(html).encode("utf-8")
