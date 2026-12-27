"""Loopback workstation UI for a configured K3 board. Requires only Python and SSH."""
import argparse
import datetime
from decimal import Decimal
import hashlib
import json
import mimetypes
import os
from pathlib import Path
import re
import shutil
import threading
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import unquote, urlsplit

from .k3_layout import selected_layout

MODULES = Path(__file__).resolve().parent
ROOT = MODULES.parent
DEFAULT_VIEWER = ROOT / "work/vendor/perfetto-ui/v59.1"
if not DEFAULT_VIEWER.is_dir():
    DEFAULT_VIEWER = MODULES / "perfetto" if (MODULES / "perfetto").is_dir() else ROOT / "perfetto"


class Sessions:
    def __init__(self, directory, host, remote_dir):
        self.directory = Path(directory) if directory is not None else Path.home() / "RuyiAI-Profiler" / "captures"
        self.directory.mkdir(exist_ok=True, parents=True)
        self.host, self.remote_dir = host, remote_dir
        self.lock = threading.RLock()
        self.active = None
        self.records = {}
        self.imported_id = None
        for path in self.directory.glob("*/session.json"):
            if not re.fullmatch(r"[0-9a-f]{32}", path.parent.name):
                continue
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
                if (not isinstance(data, dict) or data["id"] != path.parent.name or
                        not isinstance(data["events"], list) or not isinstance(data.get("started"), str)
                        or data.get("status") not in {"recording","failed","complete","interrupted"}):
                    continue
                if data["id"] in self.records:
                    continue
                if data["status"] == "recording":
                    data["status"], data["error"] = "interrupted", "The local recorder stopped. Start a new capture."
                self.records[data["id"]] = data
            except (ValueError, KeyError, TypeError, OSError):
                continue

    def attach_recording(self, path):
        """Replay a CLI recording in memory, never writing into its directory."""
        from .k3_session import load_recording, summarize
        source = Path(path)
        if source.is_dir():
            source = source / ("session.json" if (source/"session.json").is_file() else "events.jsonl")
        events = load_recording(source)
        summarize(events)
        rid = hashlib.sha256(json.dumps(events, sort_keys=True).encode()).hexdigest()[:32]
        if rid in self.records:
            raise ValueError("This capture ID already exists")
        modified = datetime.datetime.fromtimestamp(source.stat().st_mtime, datetime.timezone.utc)
        self.records[rid] = dict(id=rid, started=modified.isoformat(timespec="seconds"),
                                 status="complete", host="file", events=events)
        self.imported_id = rid

    def history(self):
        with self.lock:
            runs = [dict({k: v for k, v in r.items() if k != "events"}, source=self.source(r["id"]))
                    for r in self.records.values()]
            return sorted(runs, key=lambda r: (r["source"] == "imported", r["source"] == "personal", r["started"]), reverse=True)

    def source(self, rid):
        if rid == self.imported_id:
            return "imported"
        return "personal"

    def trace_path(self, rid):
        return self.directory / rid / "trace.pftrace"


def live_trace(events):
    from .k3.k3_trace import VARIANT_NAMES, encode
    samples = [e for e in events if e.get("type") == "sample"]
    if not samples:
        return None
    spans = [(1, f"{VARIANT_NAMES[e['variant']]} | round {e['round']}", e["start_ns"], e["end_ns"]) for e in samples]
    return encode({1: "K3 GEMM | Timed launches"}, spans)


class ProgramReplay:
    """Only serve named, validated artifacts from one private program recording."""
    def __init__(self, directory):
        from .k3_review import validated_run
        self.root = Path(directory).resolve()
        self.manifest = validated_run(self.root)

    def read(self, name):
        from .k3_review import read_bounded
        expected = self.manifest["files"].get(name)
        if not expected or not re.fullmatch(
                r"trace\.pftrace|artifacts/[0-9a-f]{64}\.(?:ttir|ttsharedir|llir|isa)", name):
            raise KeyError(name)
        path = self.root / name
        if path.resolve() != path:
            raise ValueError("Invalid artifact")
        payload = read_bounded(path)
        if hashlib.sha256(payload).hexdigest() != expected:
            raise ValueError("Recording changed")
        return payload


def serve(host, remote_dir, output_dir, perfetto_dir, port=8796, open_browser=False, recording=None, measurement=None,
          collect=False, attention=None, sources=(), offline=False):
    from .k3_jobs import ProgramJobs, command_request
    if collect and recording is not None:
        raise ValueError("Choose --collect for a new run or --recording for replay")
    sessions = Sessions(output_dir, host, remote_dir)
    jobs = ProgramJobs(sessions)
    from .k3_source import SourceIndex
    source_index = SourceIndex(sources)
    job_routes = ("/api/k3-jobs", "/api/collect")

    def route_replay(folder):
        from .k3_pairs import route_summary
        summary = route_summary(folder)
        source = ProgramReplay(folder / "diagnostic")
        if source.manifest["files"]["trace.pftrace"] != summary["trace_sha256"]:
            raise ValueError("Diagnostic changed during review")
        return source, summary

    program = comparison = None
    if recording is not None:
        source = Path(recording)
        if source.name == "run.json" and source.is_file():
            source = source.parent
        if (source / "diagnostic/run.json").is_file() and (source / "diag.json").is_file():
            if measurement is not None or attention is not None:
                raise ValueError("Use a route comparison folder on its own")
            program, comparison = route_replay(source)
        elif (source / "run.json").is_file():
            program = ProgramReplay(source)
        else:
            sessions.attach_recording(recording)
    timed = None
    if measurement is not None:
        if program is None:
            raise ValueError("Use --measurement with --recording pointing to a CPU program recording")
        from .k3_measure import load_measurement
        timed = load_measurement(measurement, program.manifest)
    trial = None
    if attention is not None:
        if program is None or timed is not None:
            raise ValueError("Use --attention with a separate SDPA --recording and no --measurement")
        from .k3_attention import paired_trial
        trial = paired_trial(Path(attention), program.manifest)
    checking = threading.Lock()
    viewer = Path(perfetto_dir).resolve()
    if not (viewer / "index.html").is_file():
        raise SystemExit("The local Perfetto viewer was not found. Set --perfetto-dir to the extracted viewer.")

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_):
            pass

        def handle_one_request(self):
            try:
                super().handle_one_request()
            except (ConnectionAbortedError, ConnectionResetError, BrokenPipeError):
                # Navigating away can cancel a preview or a status poll mid-write.
                self.close_connection = True

        def local(self):
            return self.headers.get("Host") in {f"127.0.0.1:{self.server.server_port}", f"localhost:{self.server.server_port}"}

        def reply(self, payload, mime, code=200, *, filename=None, trace_scope=None):
            self.send_response(code)
            self.send_header("Content-Type", mime)
            self.send_header("Content-Length", str(len(payload)))
            if trace_scope:
                self.send_header("X-Ruyi-Trace", trace_scope)
            if filename:
                self.send_header("Content-Disposition", f'attachment; filename="{filename}"')
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.end_headers()
            self.wfile.write(payload)

        def as_json(self, data, code=200):
            self.reply(json.dumps(data, ensure_ascii=False).encode(), "application/json", code)

        def asset(self, path):
            if not path.is_file():
                return self.send_error(404)
            mime = {".js": "text/javascript", ".wasm": "application/wasm", ".svg": "image/svg+xml", ".html": "text/html; charset=utf-8",
                    ".pftrace": "application/octet-stream"}.get(path.suffix) or mimetypes.guess_type(path)[0]
            self.send_response(200)
            self.send_header("Content-Type", mime or "application/octet-stream")
            self.send_header("Content-Length", str(path.stat().st_size))
            self.send_header("X-Frame-Options", "SAMEORIGIN")
            # Keep this bundled viewer in-browser even on workstations with a
            # separate trace_processor HTTP daemon listening on localhost:9001.
            self.send_header("Content-Security-Policy", "connect-src 'self' blob: data:; form-action 'self'")
            if path.name.startswith("k3_"):
                self.send_header("Cache-Control", "no-store")
            self.end_headers()
            with path.open("rb") as stream:
                shutil.copyfileobj(stream, self.wfile)

        def do_POST(self):
            origin = self.headers.get("Origin")
            if not self.local() or (origin and origin != "http://" + self.headers.get("Host", "")):
                return self.send_error(403)
            if offline and self.path in ("/api/check", *job_routes):
                return self.as_json({"error": "离线分析模式。录制请运行 python -m ruyiai_profiler open --host MY_K3 --collect"}, 403)
            if self.path not in ("/api/check", "/api/hotspots", "/api/command-preview", "/api/phases", "/api/phase-trace", *job_routes):
                return self.send_error(404)
            if self.headers.get("X-Ruyi-Capture") != "1":
                return self.as_json({"error": "Start the capture from your local recorder."}, 403)
            if self.path in ("/api/phases", "/api/phase-trace"):
                from .k3_phases import comparison_page, comparison_trace
                from .k3_review import MAX_MANIFEST_BYTES
                if not origin or self.headers.get_content_type() != "application/json":
                    return self.send_error(403)
                try:
                    size = int(self.headers.get("Content-Length", "-1"))
                    if not 0 < size <= MAX_MANIFEST_BYTES or self.headers.get("Transfer-Encoding"):
                        return self.send_error(413)
                    payload = self.rfile.read(size)
                    if self.path == "/api/phase-trace":
                        return self.reply(comparison_trace(payload), "application/octet-stream")
                    page, scope = comparison_page(payload)
                except (ValueError, KeyError, ArithmeticError, RecursionError, TypeError):
                    return self.as_json({"error":"Invalid phase comparison"},422)
                return self.reply(page, "text/html; charset=utf-8", trace_scope=scope)
            if self.path in job_routes or self.path == "/api/command-preview":
                if not origin or self.headers.get_content_type() != "application/json":
                    return self.as_json({"error":"Use the local recording form."},403)
                try:
                    n = int(self.headers.get("Content-Length","-1"))
                    if not 0 < n <= 32*1024 or self.headers.get("Transfer-Encoding"):
                        return self.as_json({"error":"Use at most 32 KiB for script and arguments."},413)
                    request = json.loads(self.rfile.read(n))
                except (ValueError,RecursionError):
                    return self.as_json({"error":"Invalid recording request."},400)
                try:
                    if self.path == "/api/command-preview":
                        return self.as_json(command_request(request))
                    rid = jobs.start(request)
                except ValueError as exc:
                    return self.as_json({"error":str(exc)},422)
                except RuntimeError as exc:
                    return self.as_json({"error":str(exc)},409)
                except OSError:
                    return self.as_json({"error":"Check local capture folder permissions and free space."},500)
                return self.as_json({"id":rid},202)
            if self.path == "/api/hotspots":
                from .hotspots import analyze
                try:
                    size = int(self.headers.get("Content-Length", "-1"))
                    if not 0 < size <= 32*1024*1024:
                        return self.as_json({"error": "Choose a JSON capture up to 32 MiB."}, 413)
                    report = analyze(json.loads(self.rfile.read(size), parse_float=Decimal))
                except (ValueError, KeyError, AttributeError, ArithmeticError, IndexError,
                        RecursionError, TypeError):
                    return self.as_json({"error": "Expected a complete single-thread Buddy CPU dataset or Triton host benchmark JSON."}, 422)
                return self.as_json(report)
            if self.path == "/api/check":
                from .k3_session import check_board
                if not checking.acquire(blocking=False):
                    return self.as_json(dict(ok=False, layout=selected_layout(), message="A check is already running."))
                try:
                    return self.as_json(check_board(host, remote_dir))
                except (OSError, ValueError, RuntimeError) as exc:
                    return self.as_json(dict(ok=False, layout=selected_layout(), message=str(exc)))
                finally:
                    checking.release()

        def do_GET(self):
            if not self.local():
                return self.send_error(403)
            route = unquote(urlsplit(self.path).path)
            if route in ("/compiler", "/compiler/"):
                return self.asset(MODULES / "k3_compiler.html")
            if route in ("/compiler/commands.js", "/commands.js"):
                return self.asset(MODULES / "k3_compiler.js")
            if offline and route in ("/", "/collect", "/collect/", "/k3", "/k3/"):
                return self.reply(b'<meta charset="utf-8"><title>RuyiAI Profiler</title>'
                                  b'<h1>Offline analysis</h1><a href="/program?open=phases">Open analysis</a>'
                                  b'<p>To record on your own configured board, replace MY_K3 with your SSH alias.</p>'
                                  b'<pre>python -m ruyiai_profiler open --host MY_K3 --collect</pre>',
                                  "text/html; charset=utf-8")
            if route in job_routes:
                return self.as_json(dict(jobs.state(), offline=offline))
            if route in ("/collect","/collect/"):
                return self.asset(MODULES / "k3_collect.html")
            if route in ("/k3_collect.js","/k3_collect.css"):
                return self.asset(MODULES / route[1:])
            if route in ("/program", "/program/") or (route == "/" and program):
                return self.asset(MODULES / "k3_program.html")
            if route in ("/k3_program.js", "/k3_program.css", "/k3_source.js", "/k3_blocks.js"):
                return self.asset(MODULES / route[1:])
            job = re.fullmatch(r"/api/recordings/([a-f0-9]{32})(?:/(.+))?", route)
            if job or route == "/api/program" or route.startswith("/api/program/"):
                paired_routes = None
                attention_data = None
                if job:
                    try:
                        source, timing = jobs.open(job[1])
                    except KeyError:
                        return self.as_json({"error":"Recording unavailable."},404)
                    except (ValueError,OSError):
                        return self.as_json({"error":"Recording or timing validation failed."},409)
                    name = job[2] or ""
                else:
                    source, timing = program, timed
                    attention_data = trial
                    paired_routes = comparison
                    name = route[len("/api/program/"):]
                if not source:
                    return self.as_json({"error": "Open a CPU recording folder first."}, 404)
                if not name:
                    return self.as_json(source.manifest)
                loop = re.fullmatch(r"loop-plan/([1-9][0-9]{0,4})", name)
                if loop:
                    from .k3_loop_plan import _from_verified
                    try:
                        return self.as_json(_from_verified(source.root, source.manifest, int(loop[1])))
                    except (ValueError, OSError, KeyError):
                        return self.as_json({"error": "Cannot verify loop boundaries."}, 409)
                request = re.fullmatch(r"source/([1-9][0-9]{0,4})", name)
                if request:
                    if self.headers.get("X-Ruyi-Capture") != "1":
                        return self.send_error(403)
                    idx = int(request[1]) - 1
                    if idx >= len(source.manifest["events"]):
                        return self.send_error(404)
                    try:
                        return self.as_json(source_index.lookup(source, idx))
                    except (ValueError, OSError, KeyError):
                        return self.as_json({"error": "Source unavailable."}, 409)
                if name == "diagnosis":
                    from .k3_diagnosis import diagnose
                    return self.as_json(diagnose(source.manifest, routes=paired_routes,
                                                 attention=attention_data[0] if attention_data else None))
                report = re.fullmatch(r"operator-report/(all|[1-9][0-9]{0,4})\.zip", name)
                if report:
                    from .k3_operator import operator_bundle
                    number = None if report[1] == "all" else int(report[1])
                    try:
                        payload = operator_bundle(source, number, routes=paired_routes, timing=timing,
                                                  attention=attention_data[0] if attention_data else None)
                    except (ValueError, OSError, KeyError):
                        return self.as_json({"error":"Cannot verify the selected recording. Reopen it and retry."},409)
                    slug = f"{number:03d}" if number else "all"
                    return self.reply(payload, "application/zip", filename=f"operator-{slug}.zip")
                if name == "routes":
                    return self.as_json(paired_routes)
                if name == "measurement":
                    return self.as_json(timing[0] if timing else None)
                if name == "attention" and not job:
                    return self.as_json(attention_data[0] if attention_data else None)
                if name == "warm.pftrace" and attention_data:
                    return self.reply(attention_data[1], "application/octet-stream")
                if timing and name == "samples.pftrace":
                    return self.reply(timing[1], "application/octet-stream")
                try:
                    data = source.read(name)
                except KeyError:
                    return self.send_error(404)
                except (ValueError, OSError):
                    return self.as_json({"error": "Recording changed. Reopen the complete folder."}, 409)
                mime = "application/octet-stream" if name == "trace.pftrace" else "text/plain; charset=utf-8"
                return self.reply(data, mime)
            if route == "/" and sessions.imported_id:
                return self.asset(MODULES / "k3_session.html")
            if route in ("/", "/k3", "/k3/"):
                return self.asset(MODULES / "k3_collect.html")
            if route in ("/k3_mark.svg", "/k3_perfetto.js", "/k3_live.css"):
                return self.asset(MODULES / route[1:])
            if route.startswith("/perfetto/"):
                path = (viewer / (route[10:] or "index.html")).resolve()
                if not path.is_relative_to(viewer):
                    return self.send_error(403)
                return self.asset(path)
            if route == "/api/state":
                return self.as_json(dict(host=host, remote_dir=remote_dir, layout=selected_layout(), review_trace=True, sessions=sessions.history()))
            match = re.fullmatch(r"/api/runs/([0-9a-f]{32})(?:/(trace\.pftrace|live\.pftrace|review\.pftrace|samples\.pftrace|summary\.json|chrome-trace\.json|hatchet-literal\.json))?", route)
            if not match:
                return self.send_error(404)
            rid, file = match.groups()
            with sessions.lock:
                record = sessions.records.get(rid)
                if record is None:
                    return self.send_error(404)
                data = dict(record, events=list(record["events"]), source=sessions.source(rid))
            if file in ("summary.json", "samples.pftrace"):
                if data["status"] != "complete":
                    return self.as_json({"error": "Choose a completed K3 recording."}, 409)
                from .k3_session import summarize
                try:
                    row = summarize(data["events"])
                except (ValueError, KeyError, TypeError) as exc:
                    return self.as_json({"error": str(exc)}, 422)
                if file == "summary.json":
                    return self.reply(json.dumps(row, indent=2).encode(), "application/json", filename=f"{rid}-{file}")
                return self.reply(live_trace(data["events"]), "application/octet-stream", filename=f"{rid}-{file}")
            if file in ("chrome-trace.json", "hatchet-literal.json"):
                if data["status"] != "complete":
                    return self.as_json({"error": "Choose a completed K3 recording."}, 409)
                from .k3.export_interop import export
                try:
                    chrome, hatchet = export(data)
                except (ValueError, TypeError, KeyError) as exc:
                    return self.as_json({"error": f"Cannot export this K3 diagnostic: {exc}"}, 422)
                payload = chrome if file == "chrome-trace.json" else hatchet
                return self.reply(json.dumps(payload).encode(), "application/json", filename=f"{rid}-{file}")
            if file == "trace.pftrace" and data["status"] == "complete" and data["source"] != "imported":
                return self.asset(sessions.trace_path(rid))
            if file in ("review.pftrace","trace.pftrace") and data["status"] == "complete":
                from .k3.k3_trace import timelines
                rounds = max((e["round"] for e in data["events"] if e.get("type") == "sample"), default=0)
                try:
                    marked, _ = timelines(data["events"], rounds)
                except (ValueError, KeyError, TypeError):
                    return self.as_json({"error": "The saved events do not contain a complete K3 diagnostic."}, 422)
                return self.reply(marked, "application/octet-stream")
            if file == "live.pftrace":
                partial = live_trace(data["events"])
                if partial:
                    return self.reply(partial, "application/octet-stream")
            if file:
                return self.send_error(404)
            self.as_json(data)

    server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    url = f"http://127.0.0.1:{server.server_port}/"
    if collect:
        url += "collect"
    elif offline:
        url += "program?open=phases"
    print(f"RuyiAI Profiler: {url}", flush=True)
    if open_browser:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


def add_arguments(parser):
    parser.add_argument("--attention", type=Path, help="Check a separate warm SDPA trial folder against its diagnostic recording")
    parser.add_argument("--collect", action="store_true", help="Start on the K3 recording form without running a script")
    parser.add_argument("--measurement", type=Path, help="Show a separate cpu measure result beside CPU diagnostics")
    parser.add_argument("--recording", type=Path, help="Replay a saved CLI capture directory or session")
    parser.add_argument("--source", type=Path, action="append", default=[],
                        help="Link a local Python kernel file to matching launches for this session only. Repeatable.")
    parser.add_argument("--layout", choices=("panel32","wide64"), help="Kernel layout for board checks (default: panel32)")
    parser.add_argument("--host", default=os.environ.get("RUYI_K3_HOST", "k3.invalid"), help="Your K3 SSH alias")
    parser.add_argument("--remote-dir", default=os.environ.get("RUYI_K3_DIR", "ruyi-k3-profiler"),
                        help="Prepared board environment, absolute or relative to your SSH home")
    parser.add_argument("--output-dir", type=Path,
                        help="Store and read local recordings here. Default: ~/RuyiAI-Profiler/captures.")
    parser.add_argument("--perfetto-dir", type=Path, default=DEFAULT_VIEWER)
    parser.add_argument("--port", type=int, default=8796)
    parser.add_argument("--open", action="store_true")


def run(args):
    if getattr(args, "layout", None):
        os.environ["RUYI_K3_LAYOUT"] = args.layout
    selected_layout()
    return serve(args.host, args.remote_dir, args.output_dir, args.perfetto_dir, args.port, args.open,
                 getattr(args, "recording", None), getattr(args, "measurement", None), getattr(args, "collect", False),
                 getattr(args, "attention", None), getattr(args, "source", ()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    add_arguments(parser)
    raise SystemExit(run(parser.parse_args()))
