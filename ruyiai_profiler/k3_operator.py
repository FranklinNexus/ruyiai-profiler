"""Export verified CPU launch evidence for internal per-operator reviews. Offline only."""
from hashlib import sha256
from html import escape
from io import BytesIO
import json
from pathlib import Path
import re
from zipfile import ZIP_DEFLATED, ZipFile

from .k3_diagnosis import diagnose
from .k3_review import WORKER_COLUMNS, launch_diagnosis, validated_run, worker_summary
from .recorder import VERSION


def _ms(ns):
    if ns is None:
        return "未记录"
    return "<0.001 ms" if 0 < ns < 1000 else f"{ns/1e6:.3f} ms"


def _build(event):
    if "launcher_build" not in event:
        return "未记录"
    span = event["launcher_build"]
    return _ms(span["end_ns"] - span["start_ns"]) if span else "未观察到"


def _files(event):
    obj = event["compiled_object_sha256"]
    ir = event.get("compile_id", obj)
    executed = event["executed_sha256"]
    yield "Triton IR", f"artifacts/{ir}.ttir"
    yield "高层 MLIR（Shared）", f"artifacts/{ir}.ttsharedir"
    yield "向量／矩阵层 MLIR", None
    yield "LLVM IR", f"artifacts/{ir}.llir"
    if obj != executed:
        yield "原编译对象汇编（本次未执行）", f"artifacts/{obj}.isa"
    yield "实际执行文件的反汇编", f"artifacts/{executed}.isa"


_MARKERS = {
    ".ttir": re.compile(rb"\btt\.(?:dot|reduce|scan|gather|histogram)\b"),
    ".ttsharedir": re.compile(rb"\b(?:linalg\.(?:batch_matmul|matmul|mmt4d|reduce|softmax|pack|generic)|vector\.(?:contract|reduction))\b"),
    ".llir": re.compile(rb"\bcall\b[^;\n@]*@(llvm\.(?:fma|fmuladd|vector\.reduce\.\w+|riscv\.smt\.vfwmadot)[.\w]*)"),
}


_OTHER = {
    ".ttir": re.compile(rb"\b(?:tt\.(?:load|store|atomic_rmw|addptr)|arith\.(?:addf|mulf|subf)|math\.(?:exp|log|sqrt))\b"),
    ".ttsharedir": re.compile(rb"\b(?:memref\.(?:copy|load|store)|arith\.(?:addf|mulf|subf)|math\.(?:exp|log|sqrt))\b"),
    ".llir": re.compile(rb"\b(?:fadd|fmul|fsub|fdiv|load|store|shufflevector)\b"),
}


_ISA_HEADER = re.compile(rb"^\s*[\da-f]+ <([^>]+)>:\s*$", re.I)
_ISA_OP = re.compile(rb"^\s*([\da-f]+):\s+(?:[\da-f]{4,16}|(?:[\da-f]{2}\s+){1,7}[\da-f]{2})\s+"
                     rb"([a-z][\w.]*)\s+([^;#]*)", re.I)
_ISA_ARITH = re.compile(rb"smt\.vfwmadot|v(?:f|fw|w)?m(?:acc|add)\.(?:vf|vv|vx)|fmadd\.[sdh]")
_ISA_REDUCE = re.compile(rb"v(?:fw?|w)?red(?:o?sum|usum|maxu?|minu?|and|or|xor)\.vs")
_ISA_MEM = re.compile(rb"v([ls])(?:(?:s|ux|ox)?(?:seg[2-8])?e(?:i)?(?:8|16|32|64)(?:ff)?|"
                      rb"[1248]r(?:e(?:8|16|32|64))?)\.v|f?([ls])(?:b|bu|h|hu|w|wu|d)")


def _isa_hints(data, symbol):
    """Match the UI's bounded window. Print only addresses and recognized mnemonics."""
    if not symbol:
        return "", ""
    inside = seen = False
    hits, recent, context = {}, [], []
    for line_no, line in enumerate(BytesIO(data), 1):
        if header := _ISA_HEADER.match(line):
            inside = header[1] == symbol.encode("ascii")
            if inside and seen:
                return "", ""
            seen |= inside
            continue
        if not inside or not (op := _ISA_OP.match(line)):
            continue
        address, name, args = op.groups()
        if _ISA_ARITH.fullmatch(name):
            kind = "compute"
        elif _ISA_REDUCE.fullmatch(name):
            kind = "reduce"
        elif (match := _ISA_MEM.fullmatch(name)) and not re.search(rb"\(\s*(sp|x2)\s*\)", args):
            kind = "load" if b"l" in match.groups() else "store"
        else:
            continue
        item = (line_no, address[:16].decode("ascii"), name.decode("ascii"), kind)
        old = hits.get("compute") or hits.get("reduce")
        if (kind not in hits or kind == "compute" and name == b"smt.vfwmadot" and hits[kind][2] != item[2]
                or kind in ("load", "store") and name.startswith(b"v") and not hits[kind][2].startswith("v")):
            hits[kind] = item
        recent = [x for x in recent if line_no - x[0] <= 16] + [item]
        anchor = hits.get("compute") or hits.get("reduce")
        if anchor != old:
            context = recent.copy()
        elif anchor and line_no - anchor[0] <= 96:
            context.append(item)
    if context:
        for key, candidates, sign in (("load", reversed(context), -1), ("store", context, 1)):
            near = next((x for x in candidates if x[3] == key and sign*(x[0]-anchor[0]) > 0), None)
            if near:
                hits[key] = near
    rows = sorted(hits.values())
    return (" · ".join(f"{name} L{n}" for n, _, name, _ in rows),
            "\n".join(f"L{n}  0x{addr}  {name}" for n, addr, name, _ in rows))


def _markers(path, data):
    """Static search hints, not a lowering map or proof of instruction execution."""
    suffix = Path(path).suffix
    pattern = _MARKERS[suffix]
    matches, fallback = {}, {}
    for i, line in enumerate(BytesIO(data), 1):
        if line.lstrip().startswith((b"//", b";", b"#", b"!")):
            continue
        # Never promote comments, location strings or arbitrary attributes into prose.
        line = line.split(b"//", 1)[0].split(b";", 1)[0].split(b" loc(", 1)[0].strip()
        found = pattern.search(line)
        bucket = matches
        if not found and not matches and len(fallback) < 2:
            found = _OTHER[suffix].search(line)
            bucket = fallback
        if found:
            name = found[found.lastindex or 0][:80].decode("ascii")
            # Only show a bounded, plain instruction prefix. Drop symbols and annotations.
            snippet = re.split(rb'["\x27{}#;\\/\x00-\x08\x0a-\x1f\x7f-\xff]', line, 1)[0]
            if (name.encode() not in snippet[:200] or b"@" in snippet.replace(b"@llvm.", b"")
                    or re.search(rb"(?i)secret|token|password|api[_-]?key|authorization", snippet)):
                snippet = name.encode()
            text = snippet[:200].decode("ascii").strip() + ("…" if len(snippet) < len(line) or len(snippet) > 200 else "")
            bucket.setdefault(name, (i, text))
            if len(matches) == 3:
                break
    selected = matches or fallback
    return (" · ".join(f"{name} L{line}" for name, (line, _) in selected.items()),
            "\n".join(f"L{line}  {text}" for line, text in selected.values()))


def _worker_facts(event):
    rows = event.get("worker_counters")
    if not rows:
        return []
    labels = {"ok": "有效", "zero": "零值待核实", "denied": "无权限", "unsupported": "不支持",
              "unavailable": "不可用", "not_running": "未运行", "multiplexed": "仅部分时段运行", "invalid": "数据异常"}
    stats = worker_summary(rows)
    text = "，".join(f"{labels[k]} {v} 块" for k, v in stats["block_status_counts"].items())
    if "user_cycles" in stats:
        text += f"。各块合计 {stats['user_cycles']:,} 周期，{stats['user_instructions']:,} 条指令"
    return [("工作线程计数", text + "。仅用户态，含计时探针，不能换算为各类指令耗时。")]


def _facts(group, events, number, rank, known, selection, native):
    event = events[number-1]
    ids = group["launches"]
    first = ids[0]
    shape = " × ".join(map(str, event.get("shape_mnk", []))) or "未记录"
    thread = event["threads"] or "运行时默认"
    detail = selection.get(str(number), {}).get("detail")
    if event["reason"] == "shape" and not detail:
        detail = "专项配置未匹配，需核对编译对象、尺寸和线程设置。"
    b = event.get("launcher_build")
    window = event.get("execution")
    rest = event["end_ns"] - event["start_ns"] - (b["end_ns"] - b["start_ns"] if b else 0)
    grid = " × ".join(map(str, event["grid"]))
    times = group["later_no_build_count"]
    later = (f"{_ms(group['later_no_build_median_ns'])}（{times} 次）" if times else
             "无符合条件的后续调用" if known else "未记录构建时间，无法区分")
    return [
        ("选中调用", f"{number:03d} · {_ms(event['end_ns']-event['start_ns'])}"),
        ("启动库构建", _build(event)),
        ("扣除构建后", _ms(rest) + "，含加载、调度和执行" if "launcher_build" in event else "未记录"),
        ("同步执行", _ms(window["end_ns"] - window["start_ns"]) + "，含接口和同步开销" if window else "未单独记录"),
        *([("原内核分块计时", f"{len(event['blocks'])} 个计算块，"
            f"{len({b[0] for b in event['blocks']})} 个线程。"
            f"最长单块 {_ms(max(b-a for _,a,b in event['blocks']))}。含插桩开销，读取与乘加未分开计时。")]
          if event.get("blocks") else []),
        *_worker_facts(event),
        ("实际执行", ("Triton-RISCV → 预编译库 panel32" if event["selected"] == "panel32" else "Triton-RISCV → 原内核")
         + " · " + event["reason"] + (" · " + detail if detail else "")),
        ("M × N × K / 类型", f"{shape} / {event.get('dtype', '未记录')}") if "shape_mnk" in event
        else ("输入形状 / 类型", "该录制未记录，需由调用脚本核对"),
        ("启动网格 / 线程设置", f"{grid} / {thread}"),
        ("同配置累计" + ("（同步执行）" if native else "（扣除已观测构建）" if known else "（含可能的构建）"),
         f"{_ms(group['rank_ns'])} · {len(ids)} 次 · 本次录制排名 {rank}"),
        ("同配置首次", f"{first:03d} · {_ms(group['first_ns'])}，其中启动库构建：{_build(events[first-1])}"),
        ("后续未观察到构建的调用中位数", later),
        *([("后续同步执行中位数", _ms(group["later_execution_median_ns"]))] if native and times else []),
    ]


def _comparison(routes, timing):
    if routes:
        by = routes["by_order"]
        return [
            f"同输入热调用，种子 {routes['seed']}。预热 {routes['warmup_pairs']} 对后测 {routes['pairs']} 对，"
            f"每次精确校验 {routes['checked_each']:,} 个输出。",
            f"中位耗时：原版 A {routes['median_A_ms']:.3f} ms，实验候选 B {routes['median_B_ms']:.3f} ms。"
            f"B 更快 {routes['faster_B_pairs']}/{routes['pairs']} 对。"
            f"B 先跑 {by['BA']['median_B_ms']:.3f} ms，后跑 {by['AB']['median_B_ms']:.3f} ms。",
            "两条路径只在另录的诊断中直接确认。热计时含分配、调度和同步，不是厂商对照，也不是整个程序耗时。"
        ]
    if timing:
        row = timing[0]
        return [
            f"独立整进程计时（含启动、导入、脚本和校验），{row['pairs']} 对。"
            f"自动选择关 / 开中位数：{_ms(row['median_ns']['off'])} / {_ms(row['median_ns']['on'])}。",
            ("已核对命令和运行时代码。" if row.get("binding") else "旧记录只核对脚本和线程数。")
            + "未核对外部输入内容；进程正常退出不证明数值正确或实际选路。不能归给单次调用。"
        ]
    return ["本报告只含诊断。无插桩对照、输出正确性和另一实现的证据须另附；不从诊断耗时计算提速。"]

_STYLE = """
body{max-width:850px;margin:36px auto;padding:0 22px;color:#1d2c42;background:white;
font:16px/1.65 system-ui,"Microsoft YaHei",sans-serif;overflow-wrap:anywhere}
header{color:#1751b8;font-weight:650;letter-spacing:.04em;border-bottom:2px solid;padding-bottom:12px}
h1{font-size:28px;line-height:1.3;margin:22px 0 12px}h2{font-size:20px;margin:26px 0 10px}
p{margin:7px 0}a{color:#174bb6;text-underline-offset:3px}
pre{white-space:pre-wrap;overflow-wrap:anywhere;background:#f4f7fb;padding:10px 14px;font:13px/1.5 monospace}
table{font-size:15px;border-collapse:collapse;width:100%;margin:12px 0}
th,td{padding:7px 12px;border-bottom:1px solid #dde3ed;text-align:left;vertical-align:top}
th{width:32%;font-weight:500;color:#415676;background:#f4f7fb}
article{border-top:2px solid #354d72;margin-top:28px}
footer{margin-top:20px;color:#52647d;font-size:14px}
@media print{article+article{break-before:page}tr,h2{break-inside:avoid}h2{break-after:avoid}}
"""


def _md(text):
    # Only _Page.table creates links, with validated archive members or numeric IDs.
    text = escape(" ".join(text.splitlines()), quote=False)
    return re.sub(r"([\\|\[\]*~])", r"\\\1", text).replace(chr(96), "&#96;")


class _Page:
    """Render the same reviewed fields for offline browsing and a wiki draft."""
    def __init__(self, title):
        self.html = ['<!doctype html><html lang="zh-CN"><meta charset="utf-8">',
                     '<meta name="viewport" content="width=device-width,initial-scale=1">',
                     f'<title>{escape(title)}</title><style>{_STYLE}</style><body>',
                     f'<header>RuyiAI Profiler · {VERSION}　/　内部诊断</header>',
                     f'<h1>{escape(title)}</h1>']
        self.md = ["# "+title, f"RuyiAI Profiler · {VERSION} · 内部诊断"]

    def line(self, text, tag="p"):
        self.html.append(f"<{tag}>{escape(text)}</{tag}>")
        self.md.append(("## " if tag == "h2" else "") + _md(text))

    def code(self, text):
        self.html.append(f"<pre><code>{escape(text)}</code></pre>")
        # Every excerpt line starts with an internally generated line number.
        self.md.append("~~~text\n" + text + "\n~~~")

    def table(self, rows):
        # A link is always a fixed relative member name, never a recording path.
        self.html.append("<table>")
        fields = ["| 项目 | 记录 |", "|---|---|"]
        for key, value in rows:
            if isinstance(value, tuple):
                label, target = value
                markup = f'<a href="{escape(target)}">{escape(label)}</a>'
                md = f"[{_md(label)}]({target})"
            else:
                markup, md = escape(value), _md(value)
            self.html.append(f"<tr><th>{escape(key)}</th><td>{markup}</td></tr>")
            fields.append(f"| {_md(key)} | {md} |")
        self.html.append("</table>")
        self.md.append("\n".join(fields))


def _sources(page, groups, events, routes, timing, attention):
    page.line("本包只含调用入口的摘要。复查输入构造、计时范围和校验方式时，请使用与摘要一致的脚本。")
    page.line("2. 对照实现与改动", "h2")
    if routes:
        page.line(f"同输入诊断确认两条路径：A 为 {routes['A']}，B 为 {routes['B']}。"
                  "热调用另测，具体代码改动需核对两版源码。")
    elif attention:
        page.line("独立计时包含上游、直接版和候选。各实现源码摘要见 evidence.json；"
                  "诊断调用范围与计时结果见第 7 节。")
    elif timing:
        page.line("对照只记录自动选择关闭和开启时的进程耗时。实际是否更换了实现，需逐次核对。")
    else:
        page.line("未附独立对照。即使录到多个内核或执行文件，也不代表它们是使用相同输入的两版实现。")
    seen = set()
    rows = []
    for _, number, _ in groups:
        event = events[number-1]
        digest = event["executed_sha256"]
        if digest in seen:
            continue
        seen.add(digest)
        rows.append((f"调用 {number:03d} · {event.get('kernel', '内核名未记录')}",
                     f"{event['selected']} · 执行文件 SHA-256 {digest[:16]}…"))
        if len(rows) == 3:
            break
    page.table(rows)


def _attention_table(page, trial):
    deltas = [case["candidate_vs_direct"]["time_change_pct"] for case in trial["cases"]]
    page.line(f"与直接版相比，候选在 {sum(v < 0 for v in deltas)} 组输入上耗时中位数更低，"
              f"{sum(v > 0 for v in deltas)} 组更高，{deltas.count(0)} 组持平。"
              "这是各组实测差异，未检验统计显著性。")
    page.line(f"独立热调用：每种输入预热 {trial['warmup_rounds']} 轮，测 {trial['rounds_per_case']} 轮。"
              "诊断编号来自另一次运行，按脚本与启动顺序匹配。")
    rows = []
    for case in trial["cases"]:
        shape = " × ".join(map(str, case["shape"]))
        mode = "因果" if case["causal"] else "双向"
        span = case["launch_range"]
        diag = f"诊断 {span[0]:03d}–{span[1]:03d}" if span else "未采诊断"
        times = case["median_us"]
        ref, direct = case["candidate_vs_upstream"], case["candidate_vs_direct"]
        rows.append((f"{shape} · {mode} · {diag}",
                     f"{times['upstream']:.3f} / {times['direct']:.3f} / {times['candidate']:.3f} μs。"
                     f"候选比上游 {ref['time_change_pct']:+.2f}%，"
                     f"比直接版 {direct['time_change_pct']:+.2f}%（快 / 平 / 慢："
                     f"{direct['faster']} / {direct['tied']} / {direct['slower']}）。"))
    page.line("形状：批次 × 头数 × 序列长度 × 头维度。中位耗时依次为上游 / 直接版 / 候选，负值表示省时。")
    page.table(rows)
    page.line(f"对照 PyTorch：记录最大绝对误差 {trial['max_abs']:.3g}，"
              f"额外校验通过 {trial['extra_checks_passed']} 项。离线核对原记录，未重新计算张量。")


def _stages(page, groups, events, markers):
    # Keep the main text short. Compare distinct executed binaries first, then
    # another cold/warm configuration if it contributes a different compilation.
    focus, binaries = [], set()
    for _, n, _ in groups:
        key = events[n-1]["executed_sha256"]
        if key not in binaries:
            binaries.add(key)
            focus.append(n)
        if len(focus) == 3:
            break
    page.line("以下按实际执行文件选取代表调用：" + "、".join(f"{n:03d}" for n in focus) +
              "。L 表示原文件行号，供定位；各层代码不保证逐条对应。")
    if any(events[n-1]["selected"] == "panel32" for n in focus):
        page.line("专项路径的中间代码来自原始 Triton 编译，专项库仅核对最终汇编。")
    for title, suffixes in (
        ("3. MLIR 高层级文件", (".ttir", ".ttsharedir")),
        ("4. MLIR 向量／矩阵层级中间表示", ()),
        ("5. LLVM 层级中间表示", (".llir",)),
        ("6. 汇编代码", (".isa",)),
    ):
        page.line(title, "h2")
        if not suffixes:
            page.line("待补：本次未单独保存向量或矩阵层 MLIR。下游指令不能还原该层的变换过程。")
            continue
        seen = set()
        for n in focus:
            for label, path in _files(events[n-1]):
                if not path or not path.endswith(suffixes) or path in seen:
                    continue
                if path not in markers:
                    page.line(f"{n:03d} · {label}：待补原始文件。")
                    continue
                seen.add(path)
                hint, code = markers[path]
                page.table([(f"{n:03d} · {label}", (hint or Path(path).name, path))])
                if code:
                    page.code(code)
        if suffixes == (".isa",):
            page.line("仅标出目标函数内匹配的静态指令。优先选计算前 16 行内最近的读、后 96 行内最早的写。"
                      "缺少邻近匹配时在函数内查找。行序不能证明数据依赖、执行次数或耗时。")


def _reason(page, events, groups, routes, attention):
    if attention:
        page.line("按相同形状和掩码比较候选与直接版。根据第 7 节的诊断编号检查实际启动的内核，"
                  "再逐项改变实现、复测耗时。仅凭总耗时还不能确定每项改动的贡献。")
    elif routes:
        page.line("用第 7 节中候选先跑和后跑的中位数检查顺序差异。"
                  "要确认具体改动的贡献，需固定输入和执行条件，每次只改变一个因素。")
    else:
        n = groups[0][1]
        e = events[n-1]
        if e.get("execution"):
            page.line("同步执行从原生函数入口计至返回，包含接口和同步开销。内部计算、打包和等待需另行计时。")
        elif e.get("launcher_build"):
            page.line(f"{n:03d} 的启动库构建是实测子区间，已包含在调用中。余下时间还包括加载和调度，"
                      "需要重复同一输入才能区分首次准备和稳定执行。")
        else:
            page.line("当前证据能定位需要复查的调用。要区分加载、调度与计算，还需单独的阶段计时。")
        page.line("固定输入、精度和线程，只改变一个因素。逐轮核对输出，交错测两版无插桩耗时；"
                  "另采同输入的时间线，核对目标阶段是否随改动缩短。")


def _render(run, groups, known, routes, timing, markers, findings, attention, selection):
    env, files, events = run["environment"], run["files"], run["events"]
    native = all("execution" in e for e in events)
    label = events[groups[0][1]-1].get("kernel", "Triton CPU") if len(groups) == 1 else "Triton CPU"
    page = _Page(label + "｜" + (f"调用 {groups[0][1]:03d}" if len(groups) == 1 else f"{len(groups)} 组内核配置"))
    page.line("诊断结论与下一步", "h2")
    if not (routes or timing or attention):
        page.line("只有本次诊断，可定位耗时较多的调用。缺少同输入独立对照，尚不能判断哪版更快。")
    elif timing:
        page.line("另附整进程对照。进程耗时差异不能直接归因于某次调用。")
    for finding in findings:
        page.line(finding["title"] + "：" + finding["evidence"])
        page.line("建议：" + finding["next"])
    if not findings:
        page.line("选中配置暂无独立诊断结论，请核对下方调用记录与对照。")
    page.line("1. 统一计时与项目测试 Triton 源文件", "h2")
    page.line("本次诊断记录当前 Python 线程的同步启动，包含加载和调度，不代表纯计算或端到端耗时。"
              "按内核、编译与执行文件、网格和已知输入配置分组；同组不保证输入内容相同。")
    page.table([
        ("运行环境", f"{env.get('board',env['machine'])} · Python {env.get('python','未记录')} · "
         f"Triton {env['triton']} · PyTorch {env['torch']}"),
        ("调用入口 SHA-256", run["script_sha256"]),
        ("整次诊断轨迹", (f"在 Perfetto 打开 trace.pftrace，按调用编号查找（共 {len(events)} 次）", "trace.pftrace")),
        ("逐次时间与文件摘要", ("evidence.json", "evidence.json")),
    ])
    _sources(page, groups, events, routes, timing, attention)
    _stages(page, groups, events, markers)
    page.line("7. 性能表现 · 独立对照", "h2")
    if attention:
        _attention_table(page, attention)
    else:
        for line in _comparison(routes, timing):
            page.line(line)
    page.line("8. 为什么？如何验证优化？", "h2")
    _reason(page, events, groups, routes, attention)
    page.line("附录 · 调用与证据索引", "h2")
    details = groups[:12]
    if len(groups) > len(details):
        page.line(f"正文展开前 {len(details)} 组。全部 {len(groups)} 组的逐次记录与文件摘要在 evidence.json；"
                  "其余配置可按调用编号单独导出。")
    if len(groups) > 1:
        page.line("按累计同步执行时间排序。" if native else
                  "按累计诊断耗时排序" + ("，扣除已观察到的启动库构建。" if known else "，含可能的构建时间。"))
        page.table([(f"#{rank} · {_ms(group['rank_ns'])}",
                     (f"{n:03d} · {group['config'].get('kernel', '内核名未记录')} · {group['config']['selected']}",
                      f"#launch-{n}" if index < len(details) else "evidence.json"))
                    for index, (rank, n, group) in enumerate(groups)])
    for rank, n, group in details:
        e = events[n-1]
        page.html.append(f'<article id="launch-{n}">')
        page.md.append(f'<a id="launch-{n}"></a>')
        page.line(f"{n:03d} · {e.get('kernel', '内核名未记录')}", "h2")
        page.table(_facts(group, events, n, rank, known, selection, native))
        rows = []
        for label, path in _files(e):
            if path and path in files:
                hint, _ = markers[path]
                rows.append((label, (hint or Path(path).name, path)))
            else:
                rows.append((label, "待补：未单独采集" if path is None else "待补：未记录"))
        page.table(rows)
        page.html.append("</article>")
    return {"report.html": "\n".join(page.html + ["</body></html>"]).encode(),
            "report.md": ("\n\n".join(page.md) + "\n").encode()}


def operator_bundle(source, launch=None, *, routes=None, timing=None, attention=None):
    """Use a verified ProgramReplay. A changed recording must never mix with the open page."""
    run = validated_run(source.root)
    if run != source.manifest or (routes and routes["trace_sha256"] != run["files"]["trace.pftrace"]):
        raise ValueError("Recording changed; reopen it before exporting")
    if attention is not None and (routes or timing or
            attention["sources_sha256"]["attention_trial.py"] != run["script_sha256"] or
            any(run["environment"].get(k) != attention["environment"][k] for k in ("torch", "affinity"))):
        raise ValueError("Attention trial does not match this recording")
    diagnosis = launch_diagnosis(run["events"])
    if launch is not None and (type(launch) is not int or not 1 <= launch <= diagnosis["launch_count"]):
        raise ValueError("Launch number is outside the recording")
    groups = [(rank, launch or group["representative"], group)
              for rank, group in enumerate(diagnosis["groups"], 1)
              if launch is None or launch in group["launches"]]
    selected = set(groups[0][2]["launches"]) if launch is not None else None
    analysis = diagnose(run, routes=routes, attention=attention)
    findings = [f for f in analysis["findings"]
                if selected is None or f["launch"] is None or f["launch"] in selected]
    artifacts = {path for _, n, _ in groups for _, path in _files(run["events"][n-1])
                 if path in run["files"]}
    artifacts.add("trace.pftrace")
    evidence = dict(schema="ruyi.operator.report.v1", version=VERSION, scope=diagnosis["scope"],
                    script_sha256=run["script_sha256"], environment=run["environment"],
                    findings=findings, rank_by=diagnosis["rank_by"],
                    recording_launch_count=diagnosis["launch_count"],
                    interval_totals={k: analysis[k] for k in ("span_ns","launch_ns","gap_ns","build_ns","execution_ns")},
                    files={k: run["files"][k] for k in sorted(artifacts)}, configurations=[])
    for rank, n, group in groups:
        samples = []
        for i in group["launches"]:
            e = run["events"][i-1]
            b = e.get("launcher_build")
            window = e.get("execution")
            samples.append(dict(launch=i, duration_ns=e["end_ns"]-e["start_ns"],
                                execution_ns=window["end_ns"]-window["start_ns"] if window else None,
                                launcher_build_ns=b["end_ns"]-b["start_ns"] if b else
                                (0 if "launcher_build" in e else None)))
            if "blocks" in e:
                samples[-1]["grid_blocks"] = dict(
                    columns=["team_thread", "start_from_native_ns", "end_from_native_ns"],
                    order="x,y,z (z fastest)", rows=e["blocks"])
                if "worker_counters" in e:
                    samples[-1]["worker_counters"] = dict(
                        columns=WORKER_COLUMNS, order="grid_blocks", rows=e["worker_counters"],
                        scope="Worker user mode including clock probes. Only status ok has counts.",
                        **worker_summary(e["worker_counters"]))
            elif "block_status" in e:
                samples[-1]["block_status"] = e["block_status"]
        evidence["configurations"].append(dict(rank=rank, focus=n, group=group, samples=samples))
    if timing:
        evidence["process"] = {k: timing[0][k] for k in ("pairs", "samples", "median_ns", "scope")}
    if routes:
        evidence["warm_comparison"] = routes
    if attention:
        evidence["attention"] = attention
    buffer = BytesIO()
    symbols = {}
    for _, n, _ in groups:
        e = run["events"][n-1]
        symbols.setdefault(e["compiled_object_sha256"], set()).add(e.get("kernel"))
        if e["selected"] == "panel32":
            symbols.setdefault(e["executed_sha256"], set()).add("our_a100_16x32")
    with ZipFile(buffer, "w", ZIP_DEFLATED, compresslevel=3) as archive:
        markers = {}
        for path in sorted(artifacts):
            data = source.read(path)
            if path.endswith(".isa"):
                candidates = symbols.get(Path(path).stem, set())
                markers[path] = _isa_hints(data, next(iter(candidates)) if len(candidates) == 1 else None)
            elif path != "trace.pftrace":
                markers[path] = _markers(path, data)
            archive.writestr(path, data)
        documents = _render(run, groups, diagnosis["build_ns"] is not None, routes, timing, markers,
                            findings, attention, analysis["selection"])
        documents["evidence.json"] = (json.dumps(evidence, indent=2, ensure_ascii=False) + "\n").encode()
        for path, payload in documents.items():
            archive.writestr(path, payload)
        checks = {**evidence["files"], **{path: sha256(data).hexdigest() for path, data in documents.items()}}
        archive.writestr("SHA256SUMS", "".join(f"{digest}  {path}\n" for path, digest in sorted(checks.items())))
    return buffer.getvalue()


def export(directory, output, launch=None, measurement=None, *, attention=None):
    from .k3_live import ProgramReplay
    from .k3_measure import load_measurement
    from .k3_pairs import route_summary

    folder = Path(directory)
    if folder.name == "run.json" and folder.is_file():
        folder = folder.parent
    routes = None
    if not (folder / "run.json").is_file() and (folder / "diagnostic/run.json").is_file():
        if (folder / "diag.json").is_file():
            if measurement:
                raise ValueError("Use the route comparison on its own")
            routes = route_summary(folder)
        folder = folder / "diagnostic"
    if output.suffix.lower() != ".zip" or output.resolve().is_relative_to(folder.resolve()):
        raise ValueError("Use a new .zip file outside the diagnostic folder")
    source = ProgramReplay(folder)
    timing = load_measurement(measurement, source.manifest) if measurement else None
    payload = operator_bundle(source, launch, routes=routes, timing=timing, attention=attention)
    with output.open("xb") as handle:
        handle.write(payload)
