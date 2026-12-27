"""Local, opt-in diagnostics and paired measurements for developer-owned workloads."""
import argparse
import contextlib
import json
import math
import os
from pathlib import Path
import queue
import shutil
import subprocess
import sys
import tempfile
import threading
from html import escape

from . import compiler_probe as probe
from . import compiler_report as report


class Worker:
    def __init__(self, python, scratch, cfg, timeout, label):
        self.timeout, self.label = timeout, label
        self.scratch = scratch
        scratch.mkdir(mode=0o700)
        env = os.environ.copy()
        for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                    "TRITON_RISCV_OPENMP_THREADS"):
            env[key] = str(cfg["threads"])
        env.update(PYTHONDONTWRITEBYTECODE="1", PYTHONUTF8="1")
        self.proc = subprocess.Popen([python, "-B", str(Path(__file__).with_name("compiler_worker.py")),
                                      str(scratch)], env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE)
        self.replies = queue.Queue()
        self.reader = threading.Thread(target=self.read, daemon=True)
        self.reader.start()

    def read(self):
        try:
            for line in self.proc.stdout:
                self.replies.put(line)
        finally:
            self.replies.put(b"")

    def request(self, op):
        try:
            self.proc.stdin.write((op + "\n").encode("ascii"))
            self.proc.stdin.flush()
            line = self.replies.get(timeout=self.timeout)
        except queue.Empty:
            raise ValueError(f"{self.label} 超时，未生成对照结果") from None
        if not line:
            raise ValueError(f"{self.label} 子进程提前退出")
        result = json.loads(line)
        if "error" in result:
            raise ValueError(f"{self.label} · {result['error']}")
        return result

    def close(self):
        if self.proc.poll() is None:
            self.proc.kill()
        self.proc.wait()
        self.reader.join(timeout=1)
        self.proc.stdout.close()
        self.proc.stdin.close()


def _config(args):
    if not args.source.is_file() or args.source.suffix.lower() != ".py":
        raise ValueError("请选择包含函数定义的 .py 文件")
    if args.shape and (min(args.shape) < 1 or max(args.shape) > 2**30):
        raise ValueError("B H M N D 必须是正整数")
    if args.shape and args.seed is None:
        raise ValueError("生成输入时请指定 --seed")
    if not (1 <= args.threads <= 1024 and 2 <= args.rounds <= 1000 and
            1 <= args.warmups <= 100 and 1 <= args.timeout <= 86400 and
            all(math.isfinite(n) and n >= 0 for n in (args.atol, args.rtol))):
        raise ValueError("请检查线程数、轮数、超时和校验容差")
    if args.cpu_only and args.save_artifacts:
        raise ValueError("--cpu-only 没有编译产物")
    if args.case and args.entry or args.dtype and not args.shape:
        raise ValueError("--case 使用 make_case()，--dtype 只用于 --shape")
    if os.getenv("RUYI_K3_AUTO") == "1":
        raise ValueError("请关闭自动专项替换后再测原程序")
    return dict(source=str(args.source.resolve()), case=args.case, shape=args.shape,
                qkv=str(args.qkv.resolve(strict=True)) if args.qkv else None, seed=args.seed or 0,
                entry=args.entry or "scaled_dot_product_attention", dtype=args.dtype or "float16",
                warmups=args.warmups, threads=args.threads, atol=args.atol, rtol=args.rtol,
                cpu_only=args.cpu_only, save_artifacts=args.save_artifacts)


def compare(args, stage):
    cfg = _config(args)
    result = dict(schema=report.SCHEMA, scope="cpu" if cfg["cpu_only"] else "triton",
                  workload="custom" if cfg["case"] else "sdpa", source=args.source.name,
                  seed=cfg["seed"], generated=bool(cfg["shape"]), warmups=args.warmups,
                  rounds=args.rounds, atol=args.atol, rtol=args.rtol, timed=[], environments={})
    with contextlib.ExitStack() as stack:
        workers = {}
        for name in ("before", "after"):
            temp = stack.enter_context(tempfile.TemporaryDirectory(dir=stage.parent))
            worker = Worker(getattr(args, name), Path(temp) / name, cfg, args.timeout, name)
            stack.callback(worker.close)
            workers[name] = worker
            condition = worker.request(json.dumps(cfg, ensure_ascii=True))["ready"]
            if name == "before":
                result["condition"] = condition
            else:
                changed = [k for k in condition if condition[k] != result["condition"].get(k)]
                if changed:
                    raise ValueError("两侧条件不同，已停止 · " + ", ".join(changed))
        for i in range(args.rounds):
            for name in report.order(i):
                row = workers[name].request("sample")
                result["timed"].append(dict(round=i+1, variant=name, **row))
        for name, worker in workers.items():
            result["environments"][name] = worker.request("finish")
            if worker.proc.wait(timeout=args.timeout):
                raise ValueError(f"{name} failed on exit")
            if args.save_artifacts:
                (stage / name).mkdir(mode=0o700)
                (worker.scratch / "artifacts").rename(stage / name / "artifacts")
    summary = report.summary(result)
    result["summary"] = summary
    return result


def _source_view(data, out, paired):
    """An offline text viewer for files explicitly saved with this recording."""
    from urllib.parse import quote
    entries = [(out / "source.py.txt", "提交的脚本")]
    seen = set()
    for side, env in (data["environments"].items() if paired else [("", data)]):
        for event in env["events"]:
            for stage, item in event["artifacts"].items():
                if stage in ("obj", "cubin", "hsaco", "spv"):
                    continue
                if not report.digest(item["sha256"]) or not stage.isalnum() or item["path"] != f"artifacts/{item['sha256']}.{stage}":
                    raise ValueError("无法核对产物路径")
                path = out / side / item["path"]
                if path in seen:
                    continue
                seen.add(path)
                if probe._file_hash(path) != item["sha256"]:
                    raise ValueError("产物内容已变化")
                label = f"{report.LABELS.get(side, '')} {event['kernel']} · {stage} · {item['sha256'][:10]}"
                entries.append((path, label))
    links = []
    for path, label in entries:
        if path.stat().st_size > 4 << 20:
            continue
        try:
            lines = path.read_text(encoding="utf-8").splitlines()
        except UnicodeError:
            continue
        if len(lines) > 40000:
            continue
        relative = path.relative_to(out).as_posix()
        view = path.with_name(path.name + ".html")
        text = report.HEAD + "<style>a:target{background:#ffe58e;color:#162d45}</style><h1>" + escape(label) + "</h1><p>行号按保存的文件计算</p><pre>"
        text += "\n".join(f'<a id="L{n}" href="#L{n}">{n:5}</a>  {escape(line)}'
                          for n, line in enumerate(lines, 1))
        view.write_text(text + "</pre></html>", encoding="utf-8")
        links.append(f'<a href="{quote(relative)}.html">{escape(label)}</a>')
        if path == out / "source.py.txt":
            digest = probe._file_hash(path)
            envs = data["environments"].values() if paired else [data]
            locations = {(event["kernel"], event["source"]["line"]) for env in envs for event in env["events"]
                         if event["source"]["sha256"] == digest and event["source"]["line"]}
            for symbol, line in sorted(locations):
                if 0 < line <= len(lines):
                    links.append(f'<a href="source.py.txt.html#L{line}">{escape(symbol)} · 第 {line} 行</a>')
    if not links:
        return ""
    return "<h2>带行号的代码</h2><p>" + "<br>".join(links) + "</p>"


def save(data, out, source, save_artifacts):
    paired = data["schema"] == report.SCHEMA
    if save_artifacts:
        expected = data["condition"]["source_sha256"] if paired else data["script_sha256"]
        shutil.copyfile(source, out / "source.py.txt")
        if probe._file_hash(out / "source.py.txt") != expected:
            raise ValueError("源码已更改，无法核对文件")
    if paired:
        payload = json.dumps(data, ensure_ascii=False, allow_nan=False, indent=2)
        (out / "comparison.json").write_text(payload, encoding="utf-8")
        page = report.render(data, local=save_artifacts, standalone=True)
        (out / "calls.pftrace").write_bytes(report.trace(data))
    else:
        page = report.diagnostic(data, local=save_artifacts)
        (out / "diagnostic.pftrace").write_bytes(report.diagnostic_trace(data))
    if save_artifacts:
        page = page.removesuffix("</html>") + _source_view(data, out, paired) + "</html>"
    (out / "report.html").write_text(page, encoding="utf-8")


def parser():
    cmd = argparse.ArgumentParser(prog="ruyi-profiler compiler", description=__doc__)
    sub = cmd.add_subparsers(dest="action", required=True)
    rec = sub.add_parser("record", help="Observe Triton launches in a trusted script, once")
    rec.add_argument("--python", default=sys.executable, help="Python with your Triton installation")
    rec.add_argument("script", help="Use -- script.py [args...]")
    rec.add_argument("args", nargs=argparse.REMAINDER)
    ab = sub.add_parser("compare", help="Compare a synchronous CPU function in two Python environments")
    for name in ("before", "after"):
        ab.add_argument("--" + name, required=True, help="Python executable path")
    ab.add_argument("--source", type=Path, required=True, help="Trusted Python file defining the same workload")
    group = ab.add_mutually_exclusive_group(required=True)
    group.add_argument("--qkv", type=Path, help="NumPy .npz with q, k and v (copied to contiguous CPU tensors)")
    group.add_argument("--shape", nargs=5, type=int, metavar=("B", "H", "M", "N", "D"))
    group.add_argument("--case", action="store_true", help="Use make_case() returning (fn, inputs, reference)")
    ab.add_argument("--entry", help="Noncausal SDPA callable, default scaled_dot_product_attention")
    ab.add_argument("--dtype", choices=("float16","bfloat16","float32","float64"))
    ab.add_argument("--seed", type=int, help="Required for --shape")
    ab.add_argument("--threads", required=True, type=int)
    ab.add_argument("--rounds", type=int, default=12)
    ab.add_argument("--warmups", type=int, default=3)
    ab.add_argument("--timeout", type=int, default=300, help="Per worker request, seconds")
    ab.add_argument("--atol", type=float, default=0.001)
    ab.add_argument("--rtol", type=float, default=0.001)
    ab.add_argument("--cpu-only", action="store_true", help="CPU control only. No Triton claim.")
    for task in (ab, rec):
        task.add_argument("--output", type=Path, required=True, help="New private directory")
        task.add_argument("--save-artifacts", action="store_true",
                          help="Also save submitted source and raw compiler files. May expose private data.")
    return cmd


def main(argv=None):
    args = parser().parse_args(argv)
    out = args.output.absolute()
    try:
        if os.path.lexists(out):
            raise ValueError("结果目录已存在，请指定新目录")
        out.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
            stage = Path(tmp) / "result"
            if args.action == "record":
                data = probe.run(args.python, args.script, args.args, stage,
                                 save_artifacts=args.save_artifacts)
                source = Path(args.script)
                message = f"诊断启动 {len(data['events'])} 次 · {data['identity']['backend']}"
            else:
                stage.mkdir(mode=0o700)
                data = compare(args, stage)
                source = args.source
                message = json.dumps(data["summary"], ensure_ascii=False)
            save(data, stage, source, args.save_artifacts)
            if os.path.lexists(out):
                raise ValueError("结果目录已存在")
            stage.rename(out)
        print(message)
        print(out / "report.html")
        return 0
    except subprocess.CalledProcessError as exc:
        print(f"诊断未通过，子进程退出码 {exc.returncode}。请检查目标 Python、Triton 与实际启动。", file=sys.stderr)
    except (OSError, ValueError, TypeError, KeyError, RuntimeError, subprocess.TimeoutExpired) as exc:
        print(f"compiler · {exc}", file=sys.stderr)
    return 1
