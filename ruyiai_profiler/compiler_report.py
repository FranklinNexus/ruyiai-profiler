"""Validate imported comparisons before displaying results or exporting Perfetto."""
from hashlib import sha256
from html import escape
import json
import math
import re
from statistics import median
from .k3.k3_trace import encode

SCHEMA = "ruyi.compiler.compare.v1"
SIDES = ("before", "after")
LABELS = {"before": "改动前", "after": "改动后"}
HEAD = """<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'; base-uri 'none'">
<title>编译与执行 · RuyiAI Profiler</title><style>
*{box-sizing:border-box}body{max-width:1120px;margin:auto;padding:32px 4%;font:15px/1.65 "Segoe UI","Microsoft YaHei",sans-serif;
color:#162d45;overflow-wrap:anywhere;font-variant-numeric:tabular-nums}header,a{color:#145bb7}header{font-weight:650}
h1{font-size:26px;margin:16px 0 4px}h2{font-size:19px;margin:26px 0 6px}p{margin:7px 0;color:#475d74}
section{background:#edf5ff;padding:14px 20px;border-radius:10px;margin:14px 0}strong{font-size:21px}
table{border-collapse:collapse;width:100%;text-align:left}th,td{vertical-align:top;padding:8px 9px;border-bottom:1px solid #dfe6ee}
th{color:#4c6581}div{overflow:auto}code,pre{font:13px/1.5 Consolas,monospace;white-space:pre-wrap}
summary{cursor:pointer;color:#145bb7}details{margin:14px 0}small{color:#546c83}
@media(max-width:600px){body{padding:16px;font-size:14px}h1{font-size:21px}th,td{padding:6px}table{min-width:460px}}
</style><header>RuyiAI Profiler　/　本机分析</header>"""


def order(i):
    return SIDES if i % 2 == 0 else SIDES[::-1]


def check(ok):
    if not ok:
        raise ValueError("对照记录不完整或不一致")


def digest(value):
    return isinstance(value, str) and re.fullmatch("[0-9a-f]{64}", value)


def valid_tensor(t):
    check(isinstance(t, dict) and digest(t["sha256"]) and isinstance(t["shape"], list)
          and isinstance(t["stride"], list) and len(t["shape"]) == len(t["stride"]) <= 64
          and all(type(v) is int and 0 < v <= 2**40 for v in t["shape"])
          and all(type(v) is int and v >= 0 for v in t["stride"] + [t["offset"]])
          and t["dtype"] in ("torch.float16", "torch.float32", "torch.float64", "torch.bfloat16"))


def valid_environment(env):
    check(isinstance(env, dict))
    ident = env["identity"]
    check(isinstance(ident, dict) and ident["backend"] in ("triton.backends.triton_shared", "triton.backends.cpu"))
    check(all(type(ident[k]) is str and 0 < len(ident[k]) <= 192 for k in ("python_version", "triton_version")))
    check(isinstance(ident["tools_sha256"], dict) and
          all(re.fullmatch(r"[A-Za-z0-9_.+-]{1,128}", k) and digest(v) for k,v in ident["tools_sha256"].items()))
    check(all(ident[k] is None or digest(ident[k]) for k in ("libtriton_sha256", "jit_sha256")))
    raw = {k: v for k, v in ident.items() if k != "fingerprint"}
    check(sha256(json.dumps(raw, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
          == ident["fingerprint"] and all(digest(ident[k]) for k in
          ("compiler_sha256", "backend_compiler_sha256", "driver_sha256", "python_sha256", "triton_sha256")))
    events = env["events"]
    check(isinstance(events, list) and 0 < len(events) <= 256)
    for i, e in enumerate(events):
        check(isinstance(e, dict) and e["object_match"] is True and type(e["launch"]) is int and e["launch"] == i+1 and
              type(e["start_ns"]) is int and type(e["end_ns"]) is int and
              0 <= e["start_ns"] < e["end_ns"] < 2**63 and
              e["evidence"] == "launcher_returned" and isinstance(e["kernel"], str) and 0 < len(e["kernel"]) <= 192
              and isinstance(e["source"], dict) and isinstance(e["grid"], list) and len(e["grid"]) == 3
              and all(type(x) is int and 0 < x < 2**31 for x in e["grid"]))
        check(isinstance(e["artifacts"], dict) and "obj" in e["artifacts"])
        check(type(e["source"]["line"]) is int and e["source"]["line"] > 0 and digest(e["source"]["sha256"]))
        if i:
            check(events[i-1]["end_ns"] <= e["start_ns"])
        for key, a in e["artifacts"].items():
            check(isinstance(a, dict) and re.fullmatch("[a-z0-9]+", key) and digest(a["sha256"])
                  and type(a["size"]) is int and a["size"] > 0)
            if "path" in a:
                check(a["path"] == f"artifacts/{a['sha256']}.{key}")
            if "derived_from_obj" in a:
                check(key == "isa" and a["derived_from_obj"] == e["artifacts"]["obj"]["sha256"]
                      and digest(a["objdump_sha256"]))


def difference(data):
    a, b = [data["environments"][side] for side in SIDES]
    if data["scope"] == "cpu":
        check(a == b == dict(identity=None, events=[]))
        return "仅测 CPU 函数，未核对 Triton。"
    for env in (a, b):
        valid_environment(env)
    x, y = a["identity"], b["identity"]
    if x["backend"] != y["backend"] or x["python_sha256"] != y["python_sha256"]:
        raise ValueError("Python 或后端不同，无法作同条件编译器对照")
    def keys(env):
        return [(e["kernel"], e["grid"], e["source"]["sha256"], e["source"]["line"])
                for e in env["events"]]
    if keys(a) != keys(b) or not all(digest(k[2]) for k in keys(a)):
        raise ValueError("两边启动的内核、源码或网格不一致，或缺少源码证据")
    comp = ("compiler_sha256", "backend_compiler_sha256", "libtriton_sha256", "tools_sha256")
    if all(x.get(k) == y.get(k) for k in comp):
        return "未检测到编译器组件变化，不能归因于编译器优化。"
    if x["driver_sha256"] != y["driver_sha256"]:
        return "驱动和编译器均有变化，无法单独归因。"
    def objects(env):
        return [e["artifacts"]["obj"]["sha256"] for e in env["events"]]
    if objects(a) == objects(b):
        return "编译器组件有变化，诊断中的目标文件相同。"
    return "编译器组件和诊断目标文件有变化。时间差仍需单因素复验。"


def summary(d):
    check(isinstance(d, dict) and d["schema"] == SCHEMA and d["scope"] in ("triton", "cpu")
          and d["workload"] in ("custom", "sdpa") and type(d["rounds"]) is int and 2 <= d["rounds"] <= 1000
          and type(d["warmups"]) is int and 1 <= d["warmups"] <= 100
          and all(type(d[k]) in (int, float) and math.isfinite(d[k]) and d[k] >= 0 for k in ("atol", "rtol")))
    c = d["condition"]
    check(isinstance(c, dict) and type(c["threads"]) is int and 0 < c["threads"] <= 1024
          and digest(c["source_sha256"]) and isinstance(c["inputs"], list) and 0 < len(c["inputs"]) <= 256)
    check(c["entry_sha256"] is None or digest(c["entry_sha256"]))
    check(c["entry_line"] is None or type(c["entry_line"]) is int and c["entry_line"] > 0)
    for t in c["inputs"] + [c["reference"]]:
        valid_tensor(t)
    if d["workload"] == "sdpa":
        check(len(c["inputs"]) == 3)
        q, k, v = c["inputs"]
        check(len(q["shape"]) == len(k["shape"]) == 4 and k["shape"] == v["shape"]
              and q["shape"][:2] == k["shape"][:2] and q["shape"][-1] == k["shape"][-1]
              and q["dtype"] == k["dtype"] == v["dtype"] and c["reference"]["shape"] == q["shape"]
              and c["reference"]["dtype"] == "torch.float64")
    check(isinstance(d["environments"], dict) and set(d["environments"]) == set(SIDES))
    note = difference(d)
    if d["scope"] == "triton":
        check(all(env["identity"]["python_version"] == c["python"] for env in d["environments"].values()))
    rows = d["timed"]
    check(isinstance(rows, list) and len(rows) == d["rounds"] * 2)
    values = {side: [] for side in SIDES}
    end = 0
    for i, row in enumerate(rows):
        side = order(i//2)[i % 2]
        check(isinstance(row, dict) and row["variant"] == side and type(row["round"]) is int and row["round"] == i//2 + 1
              and all(type(row[k]) is int for k in ("start_ns", "end_ns"))
              and end <= row["start_ns"] < row["end_ns"] < 2**63
              and type(row["max_abs_error"]) in (int, float) and math.isfinite(row["max_abs_error"])
              and row["max_abs_error"] >= 0 and row["output_dtype"] == rows[0]["output_dtype"])
        check(row["output_dtype"] in ("torch.float16", "torch.bfloat16", "torch.float32", "torch.float64"))
        if d["workload"] == "sdpa":
            check(row["output_dtype"] == q["dtype"])
        end = row["end_ns"]
        values[side].append(end-row["start_ns"])
    a, b = [values[side] for side in SIDES]
    result = dict(before_ms=median(a)/1e6, after_ms=median(b)/1e6,
                  faster_pairs=sum(y < x for x, y in zip(a, b)), pairs=len(a),
                  median_paired_change_pct=100*median((y-x)/x for x, y in zip(a, b)),
                  max_abs_error=max(row["max_abs_error"] for row in rows), interpretation=note)
    if "summary" in d:
        check(d["summary"] == result)
    return result


def esc(value):
    return escape(str(value))


def table(titles, rows):
    return ("<div><table><thead><tr>" + "".join("<th>"+esc(t)+"</th>" for t in titles) +
            "</tr></thead><tbody>" + "".join("<tr>" + "".join(f"<td>{v}</td>" for v in row) +
            "</tr>" for row in rows) + "</tbody></table></div>")


def evidence(env, local, prefix=""):
    ident = env["identity"]
    info = (f"<p>{esc(ident['backend'])} · Triton {esc(ident['triton_version'])} · "
            f"环境指纹 <code>{esc(ident['fingerprint'][:16])}</code></p>")
    rows = []
    for e in env["events"]:
        source = e["source"]
        where = esc(source["file"] or "未知") + " · " + esc(source["line"] or "行号未知")
        if e.get("tensors"):
            where += "<details><summary>张量参数</summary><pre>" + esc(
                json.dumps(e["tensors"], ensure_ascii=False, indent=2)) + "</pre></details>"
        parts = []
        for name, item in e["artifacts"].items():
            label = f"{esc(name)} <code>{esc(item['sha256'][:10])}</code>"
            relative = f"artifacts/{item['sha256']}.{name}"
            if local and item.get("path") == relative and re.fullmatch(r"artifacts/[0-9a-f]{64}\.[a-z0-9]+", relative):
                label = f'<a href="{prefix}{relative}">{label}</a>'
            parts.append(label)
        rows.append([esc(e["launch"]), esc(e["kernel"])+"<br>"+where, esc(e["grid"]),
                     f"{(e['end_ns']-e['start_ns'])/1e6:.6f}", "<br>".join(parts)])
    if not any("isa" in e["artifacts"] or "asm" in e["artifacts"] for e in env["events"]):
        info += "<p>本次没有可查看的汇编。原始目标文件可用匹配平台的 llvm-objdump -d 查看。</p>"
    return (info + table(["序号","内核 · 文件与起始行","网格","启动器 ms","产物 · 摘要"], rows)
            + "<details><summary>查看组件指纹</summary><pre>" +
            esc(json.dumps(ident, ensure_ascii=False, indent=2)) + "</pre></details>")


def diagnostic(d, local=False):
    validate_diagnostic(d)
    page = HEAD + "<h1>Triton 脚本诊断</h1><p>主线程 · 主机时钟 · 仅用于定位调用和生成代码</p>"
    page += f"<p>脚本摘要 <code>{esc(d['script_sha256'])}</code></p>"
    if local:
        page += '<a href="source.py.txt">打开提交的脚本</a>　'
    page += '<a href="diagnostic.pftrace">Perfetto 诊断轨迹</a><h2>编译接口</h2>'
    if d.get("compilations"):
        page += table(["内核", "主机耗时 ms", "编译标识"], [
            [esc(c["kernel"]), f"{(c['end_ns']-c['start_ns'])/1e6:.6f}", esc(c["compile_id"])]
            for c in d["compilations"]])
    else:
        page += "<p>未观察到编译接口返回，编译耗时未知。</p>"
    page += ("<p>接口可能命中缓存，不能与启动器耗时相减。</p><h2>启动器调用</h2>"
             "<p>可能包含加载、调度和启动库构建。异步返回不代表设备执行完成。</p>")
    page += ("<p>展开张量参数可看形状、类型和步长。启动器中的张量可能包含输出或临时缓冲区。</p>"
             if any(e.get("tensors") for e in d["events"]) else
             "<p>启动器未暴露可识别的张量参数，无法确认实际输入形状。</p>")
    page += evidence(d, local)
    return page + "".join("<p>"+esc(s)+"</p>" for s in d["limits"]) + "</html>"


def render(d, local=False, standalone=False):
    s, c = summary(d), d["condition"]
    sdpa = d["workload"] == "sdpa"
    page = HEAD + ("<h1>非因果 Attention" if sdpa else "<h1>自定义算子") + " · CPU 热调用对照</h1>"
    page += f"<p>{esc(d['source'])} · {esc(c['entry'])} · {esc(c['threads'])} 线程 · 每侧预热 {d['warmups']} 次</p>"
    page += ("<section><strong>中位数　%.6f → %.6f ms</strong>" % (s["before_ms"], s["after_ms"]) +
             f"<p>改动后更快 {s['faster_pairs']} / {s['pairs']} 对　逐对耗时变化中位数 "
             f"{s['median_paired_change_pct']:+.2f}%</p><b>{esc(s['interpretation'])}</b></section>"
             "<p>同步 CPU 函数入口至返回，含函数内部的分配与调度。预热、参考计算、结果校验和另录诊断均在计时外。"
             "函数内若发生重新编译，仍计入耗时。未测单条读取或乘加。</p>")
    if local:
        page += '<a href="source.py.txt">打开提交的脚本</a>　'
    if standalone:
        page += '<a href="calls.pftrace">Perfetto 热调用</a>'
    page += "<h2>两侧核对的输入</h2>" + table(["参数","形状","类型","步长","内容摘要"], [
        ["QKV"[i] if sdpa else str(i+1), esc(t["shape"]), esc(t["dtype"]), esc(t["stride"]),
         f"<code>{esc(t['sha256'][:16])}</code>"] for i,t in enumerate(c["inputs"])])
    page += (f"<p>每次输出对照{' FP64 参考' if sdpa else '自定参考函数'} · "
             f"atol {esc(d['atol'])} · rtol {esc(d['rtol'])} · 计时样本最大绝对误差 {s['max_abs_error']:.6g}</p>"
             "<details><summary>输入、参考输出摘要和运行环境</summary><pre>" +
             esc(json.dumps(c, ensure_ascii=False, indent=2)) + "</pre></details>")
    if d["scope"] == "triton":
        page += ("<h2>另录的内核与编译产物</h2><p>两边计时结束后各追加一次诊断，"
                 "核对启动器收到的目标文件。只代表诊断调用，无法证明每次热调用的内部路径。</p>")
        a, b = [d["environments"][name] for name in SIDES]
        changes = [k for k in a["identity"] if k != "fingerprint" and
                   a["identity"][k] != b["identity"].get(k)]
        page += "<p>变化的组件字段　" + esc("、".join(changes) or "未观察到") + "</p>"
        def changed(x, y):
            for key in sorted(x.keys() | y.keys()):
                if key not in x or key not in y:
                    yield key + " 仅一侧提供"
                elif x[key]["sha256"] != y[key]["sha256"]:
                    yield key
        page += table(["内核", "内容摘要有变化的产物"], [
            [esc(x["kernel"]), esc("、".join(changed(x["artifacts"], y["artifacts"])) or "未观察到")]
            for x,y in zip(a["events"], b["events"])])
        for side in SIDES:
            page += "<h3>"+LABELS[side]+"</h3>" + evidence(d["environments"][side], local, side+"/")
    page += "<h2>逐轮计时</h2>" + table(["轮次","顺序","改动前 ms","改动后 ms","耗时变化"], [
        [str(i+1), " → ".join(LABELS[name] for name in order(i)), f"{pair['before']/1e6:.6f}",
         f"{pair['after']/1e6:.6f}", f"{(pair['after']/pair['before']-1)*100:+.2f}%"]
        for i in range(d["rounds"]) for pair in [
            {r["variant"]:r["end_ns"]-r["start_ns"] for r in d["timed"][2*i:2*i+2]}]])
    return page + "<p>导入时复算记录的汇总。文件内容本身没有第三方认证。</p></html>"


def trace(d):
    summary(d)
    slices = [(SIDES.index(r["variant"])+1, f"{r['variant']} #{r['round']}", r["start_ns"], r["end_ns"])
              for r in d["timed"]]
    return encode({1:"Before · CPU", 2:"After · CPU"}, slices, category="Warm synchronous CPU calls")


def validate_diagnostic(d):
    check(isinstance(d, dict) and d["schema"] == "ruyi.compiler.probe.v1" and d["mode"] == "diagnostic"
          and digest(d["script_sha256"]) and isinstance(d["events"], list) and 0 < len(d["events"]) <= 10000
          and isinstance(d["compilations"], list) and len(d["compilations"]) <= 10000)
    for kind, status in (("events", "launcher_returned"), ("compilations", "compile_returned")):
        for i, event in enumerate(d[kind]):
            check(isinstance(event, dict) and event["evidence"] == status
                  and type(event["start_ns"]) is int and type(event["end_ns"]) is int
                  and 0 <= event["start_ns"] < event["end_ns"] < 2**63)
            if kind == "events":
                check(event["launch"] == i+1 and event["object_match"] in (True, None)
                      and isinstance(event["artifacts"], dict) and event["artifacts"])


def diagnostic_trace(d):
    validate_diagnostic(d)
    slices = [(track, f"{e['kernel']} #{i+1}", e["start_ns"], e["end_ns"])
              for track, key in ((1,"events"), (2,"compilations"))
              for i,e in enumerate(d.get(key, [])) if e["end_ns"] > e["start_ns"]]
    if not slices:
        raise ValueError("无有效诊断区间")
    return encode({1:"Host launcher", 2:"Compile API"}, slices, category="Triton diagnostic")
