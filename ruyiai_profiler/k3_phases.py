"""Standalone view of a K3 comparison. Only relative times go into the chart."""
from hashlib import sha256
from html import escape
import json

from .k3_pairs import MARKS, phase_summary
from .k3_review import _unique
from . import k3_baseline
from .k3.k3_trace import encode


LABELS = ("打包 B", "打包 A", "屏障同步", "计算与状态检查")

HEAD = """<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none';style-src 'unsafe-inline'">
<title>矩乘优化对照 · RuyiAI Profiler</title>
<style>
*{box-sizing:border-box}body{font:14px/1.55 "Segoe UI","Microsoft YaHei",sans-serif;color:#182132;
max-width:1180px;margin:auto;padding:24px 4% 42px;font-variant-numeric:tabular-nums}
header{font-weight:600;color:#3156ca}h1{font-size:24px;margin:12px 0 4px}
h2{font-size:17px;margin:24px 0 8px}p,footer,summary{color:#546176;margin:6px 0}
footer{overflow-wrap:anywhere;font-size:12px;margin-top:24px}summary{cursor:pointer}
.stats,.legend{display:flex;gap:8px 32px;flex-wrap:wrap}.stats{background:#f4f7fc;padding:14px 18px;
border-radius:8px;align-items:center}.stats strong{display:block;font-size:22px}
.stats div,.arm{overflow-wrap:anywhere;min-width:0}.stats div{flex:1 1 120px}
.legend{margin:14px 0;gap:6px 20px}.legend i,td i{display:inline-block;width:11px;height:11px;
border-radius:2px;margin-right:6px}.p0{background:#3866cf}.p1{background:#18a38b}
.p2{background:#dd8521}.p3{background:#8452be}
.arm{border-block-start:1px solid #dfe4ec;padding:10px 0}.lane{display:grid;align-items:center;
grid-template-columns:76px minmax(0,1fr) 84px;gap:8px;font-size:12px;margin:3px 0}
.lane b{text-align:right;font-weight:500}.last b{font-weight:700;color:#1f50ba}
.rail{position:relative;height:12px;background:#f2f4f8}.rail span{position:absolute;top:0;height:100%}
.rail .end{width:1px;background:#354056}.ticks{display:flex;justify-content:space-between;color:#546176}
table{width:100%;border-collapse:collapse}td,th{padding:6px 8px;text-align:right;overflow-wrap:anywhere;
border-bottom:1px solid #e2e8f0}th{color:#546176;font-weight:500;background:#f6f8fb}
td:first-child,th:first-child{text-align:left}tr.focus td{font-weight:600;background:#eef3ff}
@media(max-width:620px){.lane{grid-template-columns:53px minmax(0,1fr) 68px;gap:4px;font-size:11px}
.stats strong{font-size:18px}td,th{font-size:12px;padding:6px 3px}.legend{font-size:12px}}
</style><body><header>RuyiAI Profiler　/　独立优化对照</header>"""


def _ms(ns):
    return "&lt;0.001" if 0 < ns < 1000 else f"{ns/1e6:.3f}"


def _lanes(call, scale, name, marks, labels):
    origin = call["start"]
    elapsed = call["end"] - origin
    workers = sorted(call["workers"], key=lambda w: w["cpu0"])
    last = max(w["end"] for w in workers)
    yield f'<div class="arm"><strong>{name}</strong>　诊断调用 {_ms(elapsed)} ms'
    for w in workers:
        style = "last" if w["end"] == last else ""
        yield f'<div class="lane {style}"><span>CPU {w["cpu0"]}</span><div class="rail">'
        for i, (a,b) in enumerate(zip(marks, marks[1:])):
            left = 100 * (w[a]-origin) / scale
            width = 100 * (w[b]-w[a]) / scale
            title = f"{labels[i]}　{_ms(w[b]-w[a])} ms"
            yield f'<span class="p{i}" style="left:{left}%;width:{width}%" title="{title}"></span>'
        yield f'<span class="end" style="left:{100*elapsed/scale}%"></span></div>'
        yield f'<b>{_ms(w["end"]-origin)} ms</b></div>'
    yield '<div class="lane"><span></span><div class="ticks"><span>0</span>'
    yield f'<span>{_ms(scale/2)}</span><span>{_ms(scale)} ms</span></div></div>'
    lead = min(w["start"] for w in workers)-origin
    yield f'<p>调用至首线程开始 {_ms(lead)} ms　·　最后一个线程结束至返回 {_ms(call["end"]-last)} ms</p></div>'


def render(payload):
    return comparison_page(payload)[0]


def comparison_page(payload):
    """Return the offline report and the scope of its recorded timestamps."""
    sample = json.loads(payload, object_pairs_hook=_unique)
    if isinstance(sample, dict) and sample.get("schema") == "ruyi.compiler.compare.v1":
        from .compiler_report import render
        return render(sample).encode("utf-8"), "calls"
    if k3_baseline.supports(sample):
        return k3_baseline.render(sample, payload, HEAD), None
    if k3_baseline.supports_session(sample):
        return k3_baseline.session_render(sample, payload, HEAD), "workers"
    if isinstance(sample, dict) and sample.get("schema") == "ruyi.cpu.loops.v1":
        from .k3_loop_view import render as loop_page
        return loop_page(sample, payload, HEAD), "workers"
    if isinstance(sample, dict) and "schema" in sample:
        return _retest(sample, payload), "calls"
    return _diagnostic(sample, payload), "workers"


def comparison_trace(payload):
    """Project only intervals with recorded endpoints onto the original clock."""
    sample = json.loads(payload, object_pairs_hook=_unique)
    if isinstance(sample, dict) and sample.get("schema") == "ruyi.compiler.compare.v1":
        from .compiler_report import trace
        return trace(sample)
    if k3_baseline.supports(sample):
        raise ValueError("Durations alone do not define a timeline")
    if k3_baseline.supports_session(sample):
        return k3_baseline.session_trace(sample)
    if isinstance(sample, dict) and sample.get("schema") == "ruyi.cpu.loops.v1":
        from .k3_loop_report import trace
        return trace(sample)
    tracks, slices, details = {}, [], {}
    digest = sha256(payload).hexdigest()
    if isinstance(sample, dict) and "schema" in sample:
        from .k3_retest import summary
        data = summary(sample)
        tracks[1] = "CPU · timed synchronous calls"
        for call in sample["timed"]:
            arm, i = call["arm"], call["round"]
            label = f"{i:04d}  {arm} · {data['names'][0 if arm == 'A' else 1]}"
            slices.append((1, label, call["start_ns"], call["end_ns"]))
            details[label] = dict(round=i, checked=call["checked"], output_sha256=call["output_sha256"],
                                  input_file_sha256=digest, scope="Complete CPU call, excludes validation")
    else:
        data = phase_summary(sample)
        if data["workers"] > 512 or any(len(n) > 96 for n in data["names"]):
            raise ValueError("Oversized diagnostic")
        tracks[1] = "K3 · diagnostic calls only"
        marks, phases = (MARKS, LABELS) if data["phases"] else (("start", "end"), ("工作线程区间",))
        for arm, name, call in zip("ABC", data["names"], sample["diagnostic"]):
            title = f"{arm} · {name}"
            slices.append((1, title, call["start"], call["end"]))
            details[title] = dict(implementation_sha256=sample["libraries"][name], input_file_sha256=digest,
                                  scope="Single instrumented diagnostic, excluded from timing statistics")
            for index, worker in enumerate(sorted(call["workers"], key=lambda w: w["cpu0"]), 2):
                cpu = worker["cpu0"]
                tracks[index] = f"CPU {cpu}"
                for a, b, phase in zip(marks, marks[1:], phases):
                    label = f"{arm} · CPU {cpu} · {phase}"
                    slices.append((index, label, worker[a], worker[b]))
                    details[label] = dict(implementation=name, phase=phase, scope="Worker interval, load and FMA not isolated")
    return encode(tracks, slices, annotations=details, category="RuyiAI CPU comparison")


def _diagnostic(sample, payload):
    data = phase_summary(sample)
    if data["workers"] > 512 or any(len(n) > 96 for n in (*data["names"], data["dtype"])):
        raise ValueError("Oversized diagnostic")
    calls = sample["diagnostic"]
    scale = max(c["end"]-c["start"] for c in calls)
    names = [escape(n) for n in data["names"]]
    rounds = data["rounds"]
    dims = " × ".join(map(str, data["mnk"]))
    html = [HEAD, f'<h1>矩乘　{dims} · {escape(data["dtype"])}</h1>',
            f'<p>种子 {data["seed"]}　·　{data["workers"]} 个工作线程　·　每版预热 {data["warmups"]} 次'
            f'　·　记录显示每次校验 {data["checked"]:,} 个输出</p>']
    phased = data["phases"] is not None
    if phased:
        html.append(f'<h2>完整调用 · {rounds} 对无阶段插桩计时</h2>')
    else:
        html.append(f'<h2>完整调用 · {rounds} 轮无阶段插桩计时</h2>'
                    f'<p>每版显示完整调用的中位耗时。六种执行顺序各 {rounds//6} 轮。</p>')
    html.append('<div class="stats">')
    for arm, name, duration in zip("ABC", names, data["medians"]):
        html.append(f'<div>{arm}　{name}<strong>{_ms(duration)} ms</strong></div>')
    if phased:
        ma, mb = data["medians"]
        html.append(f'<div>中位耗时之比 − 1（B / A）<strong>{100*(mb-ma)/ma:+.1f}%</strong></div>'
                    f'<div>B 更快<strong>{data["wins"]} / {rounds} 对</strong></div>')
    html.append('</div>')
    html.append('<h2>同轮对照</h2><p>每轮计算（对照版耗时 ÷ 基准版耗时 − 1）× 100%，再取中位数。'
                '负值表示对照版更快，平局不计入胜出。</p>'
                '<table><thead><tr><th>对照版 / 基准版</th><th>成对耗时变化中位数</th>'
                '<th>对照版更快</th><th>平局</th></tr></thead><tbody>')
    for c in data["comparisons"]:
        trial, base = names[c["trial"]], names[c["base"]]
        html.append(f'<tr><td>{trial} / {base}</td><td>{c["change_pct"]:+.2f}%</td>'
                    f'<td>{c["wins"]} / {rounds}</td><td>{c["ties"]}</td></tr>')
    html.append('</tbody></table><h2>线程时间线 · 各另录一次</h2>'
                '<p>各版按调用起点对齐。竖线表示调用返回，右列为线程结束时刻。诊断调用不计入上表。</p>')
    marks, labels = (MARKS, LABELS) if phased else (("start", "end"), ("工作线程区间",))
    if not phased:
        html.append('<p>只记录了工作线程的起止时刻。打包、同步等阶段未单独采集，'
                    '无法据此分出读取和乘加耗时。</p>')
    html.append('<div class="legend">')
    html.extend(f'<span><i class="p{i}"></i>{label}</span>' for i,label in enumerate(labels))
    html.append('</div>')
    for arm, name, call in zip("ABC", names, calls):
        html.extend(_lanes(call, scale, f"{arm}　{name}", marks, labels))
    html.append('<details><summary>诊断调用与无插桩中位数的差异</summary>'
                '<p>每版只另录一次。差值含运行波动，不能据此估算稳定的插桩开销。</p>'
                '<table><thead><tr><th>实现</th><th>无插桩中位数</th><th>单次诊断</th>'
                '<th>相对变化</th></tr></thead><tbody>')
    for name, call, typical in zip(names, calls, data["medians"]):
        elapsed = call["end"] - call["start"]
        html.append(f'<tr><td>{name}</td><td>{_ms(typical)} ms</td><td>{_ms(elapsed)} ms</td>'
                    f'<td>{100*(elapsed-typical)/typical:+.2f}%</td></tr>')
    html.append('</tbody></table></details>')
    if phased:
        html.extend(_phase_table(data["phases"]))
    html.append('<footer>输入文件 SHA-256　'+sha256(payload).hexdigest())
    for arm, raw in zip("ABC", data["names"]):
        html.append(f'<br>{arm} 库 SHA-256　{sample["libraries"][raw]}')
    html.append('</footer></body></html>')
    return "".join(html).encode("utf-8")


def _retest(sample, payload):
    from .k3_retest import summary, thread_settings

    data = summary(sample)
    a, b = map(escape, data["names"])
    ma, mb = data["medians"]
    n = data["rounds"]
    ab, ba = data["by_order"]["AB"], data["by_order"]["BA"]
    tolerance = (f'相对容差 {sample["rtol"]}，绝对容差 {sample["atol"]}'
                 if sample["rtol"] or sample["atol"] else "按位精确比较")
    html = [
        HEAD.replace("矩乘优化对照", "CPU 同输入复测"),
        f'<h1>CPU 同输入复测 · {n} 轮</h1>',
        f'<p>{escape(sample["system"])} · {escape(sample["machine"])} · PyTorch {escape(sample["torch"])}'
        f'　·　{escape(thread_settings(sample))}</p>',
        '<h2>完整调用中位耗时</h2><div class="stats">',
        f'<div>A　{a}<strong>{ma/1000:.3f} μs</strong></div>',
        f'<div>B　{b}<strong>{mb/1000:.3f} μs</strong></div>',
        f'<div>同轮耗时变化中位数<strong>{data["change_pct"]:+.2f}%</strong></div>',
        f'<div>B 更快<strong>{data["wins"]} / {n} 轮</strong></div></div>',
        f'<p>每轮计算（B ÷ A − 1）× 100%，再取中位数。负值表示 B 更快，平局 {data["ties"]} 轮。</p>',
        f'<p>先 A 后 B 为 {ab:+.2f}%，先 B 后 A 为 {ba:+.2f}%，各 {n//2} 轮。</p>',
        '<h2>计时与校验范围</h2>',
        f'<p>从同步 CPU 函数调用到返回。每版预热 {sample["warmups"]} 次，预热、参考计算和校验不计入统计。'
        f'记录显示每次校验全部 {data["checked"]:,} 个输出，{tolerance}。</p>',
        '<p>版本标识来自调用方，线程数为配置值。文件只含张量描述和摘要，离线复核可重算计时统计，'
        '无法重新核对数值或确认机器代码、实际线程占用和各阶段耗时。</p>',
        '<h2>同一组输入与参考输出</h2><table><thead><tr><th>张量</th><th>类型</th>'
        '<th>尺寸</th><th>步长（元素）</th><th>偏移（元素）</th></tr></thead><tbody>',
    ]
    tensors = [(f'输入 {i}', t) for i, t in enumerate(sample["inputs"], 1)]
    tensors.append(("参考输出", sample["reference"]))
    for label, t in tensors:
        shape = " × ".join(map(str, t["shape"])) or "标量"
        stride = ", ".join(map(str, t["stride"])) or "—"
        html.append(f'<tr><td>{label}</td><td>{escape(t["dtype"])}</td><td>{shape}</td>'
                    f'<td>{stride}</td><td>{t["offset"]}</td></tr>')
    html.append('</tbody></table><details><summary>查看逐轮计时</summary>'
                '<table><thead><tr><th>轮次</th><th>顺序</th><th>A（μs）</th><th>B（μs）</th>'
                '<th>耗时变化</th></tr></thead><tbody>')
    for i, (x, y) in enumerate(data["pairs"]):
        order = "BA" if i % 2 else "AB"
        html.append(f'<tr><td>{i+1}</td><td>{order}</td><td>{x/1000:.3f}</td>'
                    f'<td>{y/1000:.3f}</td><td>{100*(y-x)/x:+.2f}%</td></tr>')
    html.append('</tbody></table></details><footer>文件 SHA-256　'+sha256(payload).hexdigest())
    for label, t in tensors:
        html.append(f'<br>{label} SHA-256　{t["sha256"]}')
    html.append('</footer></body></html>')
    return "".join(html).encode("utf-8")


def _phase_table(phases):
    html = []
    html.append('<h2>各阶段的线程中位耗时 · ms</h2><table><thead><tr><th>阶段</th>'
                '<th>A</th><th>B</th><th>B − A</th></tr></thead><tbody>')
    x, y = phases
    largest = max(range(len(x)),key=lambda i:abs(y[i]-x[i]))
    for i, label in enumerate(LABELS):
        style = 'focus' if i == largest and x[i] != y[i] else ''
        delta = y[i]-x[i]
        change = ('+' if delta>0 else '−' if delta<0 else '') + _ms(abs(delta))
        html.append(f'<tr class="{style}"><td><i class="p{i}"></i>{label}</td>'
                    f'<td>{_ms(x[i])}</td><td>{_ms(y[i])}</td><td>{change}</td></tr>')
    html.append('</tbody></table><p>高亮为线程中位耗时变化最大的一项。线程并行，阶段差值不能相加推算总提速。'
                '访存耗时未单独测量。计算区间包含状态检查，未单独计时乘加。</p>')
    return html
