"""Local K3 program jobs. Only opaque IDs and progress survive a restart."""
import datetime
import hashlib
import json
import os
from pathlib import Path
import re
import threading
from time import monotonic
import uuid

from . import k3_cpu, k3_measure
from .k3_command import parse_command
from .k3_review import checked_stat, read_bounded


_ID = re.compile("[a-f0-9]{32}")
_RUNNING = {"running", "fetching", "measuring"}
_MESSAGES = {
    "running": "Recording one diagnostic on the board.",
    "fetching": "Downloading and validating the recording. Your program is not running again.",
    "measuring": "Diagnostic saved. Comparing full processes with automatic selection off and on.",
    "complete": "Recording verified.",
    "interrupted": "Recorder stopped. Try downloading the finished capture without running the program again.",
    "partial": "Diagnostic saved. Timings were not completed. No automatic retries.",
    "failed": "Recording failed. Check SSH, the board runtime and the script on K3.",
}


def validate_request(data):
    if not isinstance(data, dict):
        raise ValueError("Expected a recording request.")
    if data.keys() == {"recover"}:
        if not isinstance(data["recover"], str) or not _ID.fullmatch(data["recover"]):
            raise ValueError("Invalid recording ID.")
        return
    if data.keys() - {"blocks", "counters"} != {"script", "arguments", "threads", "auto", "pairs"}:
        raise ValueError("Check the script, arguments and run settings.")
    if type(data.get("blocks", False)) is not bool or (data.get("blocks") and data["auto"]):
        raise ValueError("分块计时仅支持 Triton 原内核。")
    if type(data.get("counters", False)) is not bool or (data.get("counters") and not data.get("blocks")):
        raise ValueError("工作线程计数需要开启原内核分块计时。")
    path, argv = data["script"], data["arguments"]
    if (not isinstance(path, str) or not path.endswith(".py") or not 3 < len(path) <= 2048
            or re.match(r"(?:python(?:\d+(?:\.\d+)*)?|py)(?:\.exe)?\s+", path, re.I)
            or path.startswith(("-", "~")) or path.strip() != path
            or not path.isprintable() or "\\" in path or ".." in path.split("/")):
        raise ValueError("Use a .py path on K3, absolute or relative to the SSH home directory.")
    if (not isinstance(argv, list) or len(argv) > 128
            or any(not isinstance(a, str) or not a or len(a) > 4096 or not a.isprintable() for a in argv)):
        raise ValueError("参数最多 128 项，每项 1 至 4096 个可打印字符。")
    if (type(data["auto"]) is not bool or type(data["threads"]) is not int or data["threads"] not in (0,8)
            or type(data["pairs"]) is not int or data["pairs"] not in (0,2,4)):
        raise ValueError("Choose a supported thread count and comparison length.")


def command_request(data):
    """Normalize preview and submission identically, before creating any job."""
    if not isinstance(data, dict) or data.keys() - {"blocks", "counters"} != {"command", "threads", "auto", "pairs"}:
        raise ValueError("请核对运行命令和录制设置。")
    request = dict(data)
    request.update(parse_command(request.pop("command")))
    validate_request(request)
    return request


def _verified(folder):
    from .k3_live import ProgramReplay
    checked_stat(folder, directory=True)
    return ProgramReplay(folder)


def _seconds(value):
    # Exclude booleans, non-finite values and integers unsafe in the browser.
    return type(value) in (int, float) and 0 <= value < 2**53


def _restore_progress(record, saved):
    status = saved["status"]
    elapsed = saved.get("elapsed_s")
    if status not in _RUNNING and _seconds(elapsed):
        record["elapsed_s"] = elapsed
    # Old jobs reused the original ID and start date on download retries.
    # Without an explicit flag the scope of their elapsed time is unknown.
    retry = saved.get("download_only")
    if type(retry) is not bool:
        return
    record["download_only"] = retry
    times = saved.get("stage_durations_s")
    if not isinstance(times, dict) or not all(_seconds(t) for t in times.values()):
        return
    stages = ["fetching"] if retry else ["running", "fetching"]
    if record["pairs"] and not retry:
        stages.append("measuring")
    if status in _RUNNING:
        if status not in stages:
            return
        stages = stages[:stages.index(status)]
    elif status == "partial":
        stages = stages[:2]  # Failed measurement or a download-only recovery.
    elif status == "failed":
        stages = [] if retry or not times else ["running"]
    if times.keys() != set(stages):
        return
    # Up to three stages and their total are rounded independently to ms.
    if status not in _RUNNING:
        total = sum(times.values())
        if "elapsed_s" not in record or total > elapsed + 0.002:
            return
        if (status == "complete" or (status == "partial" and retry)) and elapsed > total + 0.002:
            return
    record["stage_durations_s"] = times


class ProgramJobs:
    """Allow only one active recording or recovery per recorder."""
    def __init__(self, sessions):
        self.sessions = sessions
        self.base = sessions.directory / "programs"
        self.host = sessions.host
        self.board = hashlib.sha256(self.host.encode()).hexdigest()
        self.records = {}
        self.worker = None
        if self.base.exists():
            checked_stat(self.base, directory=True)
            for directory in self.base.iterdir():
                if _ID.fullmatch(directory.name):
                    self._restore(directory)

    def _restore(self, directory):
        try:
            checked_stat(directory, directory=True)
            row = json.loads(read_bounded(directory / "job.json", 4096))
            if (not isinstance(row, dict) or row.get("board") != self.board
                    or row.get("id") != directory.name or row["status"] not in _MESSAGES
                    or not re.fullmatch(r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d\+00:00", row["started"])):
                return
            status = row["status"]
            ready = (directory / "diagnostic" / "run.json").is_file()
            measured = ready and (directory / "timing" / "summary.json").is_file()
            # Never restart remote execution on startup. The viewer validates
            # the full recording and measurement again before serving anything.
            if status in _RUNNING:
                status = ("complete" if measured else "partial") if ready else "interrupted"
            if not ready and status in {"complete","partial"}:
                status = "interrupted"
            pairs = row.get("pairs",0)
            if type(pairs) is not int or pairs not in (0,2,4):
                return
            if status == "complete" and (pairs or row.get("measured")) and not measured and ready:
                status = "partial"
            self.records[directory.name] = dict(id=directory.name, started=row["started"],
                status=status, message=_MESSAGES[status], ready=ready, pairs=pairs,
                measured=measured and status == "complete", stage_durations_s={},
                can_fetch=not ready and (status == "interrupted" or row.get("can_fetch") is True))
            _restore_progress(self.records[directory.name], row)
        except (OSError, KeyError, TypeError, ValueError, RecursionError):
            return

    def state(self):
        with self.sessions.lock:
            jobs = [dict(r) for r in reversed(self.records.values())]
            for job in jobs:
                job["stage_durations_s"] = job["stage_durations_s"].copy()
                if job["status"] in _RUNNING:
                    now = monotonic()
                    job["elapsed_s"] = round(now - self._attempt_started, 3)
                    job["stage_elapsed_s"] = round(now - self._stage_started, 3)
            jobs.sort(key=lambda r:r["started"], reverse=True)
            return dict(host=self.host, active=self.sessions.active, jobs=jobs)

    def _save(self, record):
        folder = self.base / record["id"]
        checked_stat(folder, directory=True)
        temp = folder / (uuid.uuid4().hex + ".tmp")
        # Never persist exception text, user script paths, arguments or output.
        keep = {k:v for k,v in record.items() if k!="message"}
        with temp.open("x", encoding="ascii") as f:
            json.dump(dict(keep,board=self.board),f)
        temp.replace(folder / "job.json")

    def start(self, data):
        if isinstance(data, dict) and "command" in data:
            data = command_request(data)
        else:
            validate_request(data)
        with self.sessions.lock:
            if self.sessions.active:
                raise RuntimeError("A job is already running. Wait for it to finish.")
            self.base.mkdir(mode=0o700, exist_ok=True)
            checked_stat(self.base, directory=True)
            if "recover" in data:
                rid = data["recover"]
                previous = self.records.get(rid)
                if not previous or not previous["can_fetch"] or previous["ready"]:
                    raise ValueError("Select a recording with a pending download.")
                record = dict(previous, status="fetching", message=_MESSAGES["fetching"], can_fetch=False)
                record.pop("elapsed_s", None)
            else:
                rid = uuid.uuid4().hex
                (self.base / rid).mkdir(mode=0o700)
                now = datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")
                record = dict(id=rid, started=now, status="running", message=_MESSAGES["running"], pairs=data["pairs"],
                              ready=False, measured=False, can_fetch=False)
            # Only one job can run. Keep monotonic timestamps local to this
            # attempt; a download retry reuses the recording ID, not its clock.
            record.update(download_only="recover" in data, stage_durations_s={})
            self._attempt_started = self._stage_started = monotonic()
            self._save(record)
            self.records[rid] = record
            worker = threading.Thread(target=self._work, args=(rid,data),daemon=True)
            self.sessions.active = rid
            self.worker = worker
            try:
                worker.start()
            except RuntimeError:
                self.sessions.active = None
                self._update(rid, "failed")
                raise RuntimeError("Could not start the recorder. Try again.") from None
            return rid

    def _update(self, rid, status, message=None, **flags):
        with self.sessions.lock:
            row = self.records[rid]
            now = monotonic()
            previous = row["status"]
            # A retry with timing pairs stops at partial after a successful
            # download. A failed stage contributes only to the attempt total.
            recovered = status == "partial" and row["download_only"]
            if previous in _RUNNING and previous != status and (
                    status in _RUNNING or status == "complete" or recovered):
                row["stage_durations_s"][previous] = round(now - self._stage_started, 3)
            if status not in _RUNNING:
                row["elapsed_s"] = round(now - self._attempt_started, 3)
            elif status != previous:
                self._stage_started = now
            row.update(status=status, message=message or _MESSAGES[status], **flags)
            self._save(row)

    def _work(self, rid, data):
        destination = self.base / rid
        recording = destination / "diagnostic"
        timing = destination / "timing"
        phase = "fetching" if "recover" in data else "running"
        try:
            if phase == "running":
                options = {k: True for k in ("blocks", "counters") if data.get(k)}
                k3_cpu.capture_program(self.host, rid, data["script"], data["arguments"],
                                       data["threads"], data["auto"], **options)
                phase = "fetching"
                self._update(rid, phase)
            k3_cpu.fetch(self.host, rid, recording, quiet=True)
            program = _verified(recording)
            if "recover" in data and self.records[rid]["pairs"]:
                self._update(rid,"partial","Diagnostic recovered. No timing runs were started on retry.", ready=True)
                return
            if data.get("pairs"):
                phase = "measuring"
                self._update(rid, phase)
                k3_measure.measure_program(self.host, data["script"], data["arguments"],
                                           data["threads"], data["pairs"], timing)
                k3_measure.load_measurement(timing, program.manifest)
            self._update(rid, "complete", ready=True, measured=phase=="measuring")
        except Exception as exc:
            partial = phase == "measuring"
            status = "partial" if partial else "failed"
            recover = phase == "fetching" or isinstance(exc, k3_cpu.BoardConnectionError)
            # SSH and measurement interfaces expose fixed English messages only.
            # Unexpected exceptions can include arguments or local paths.
            message = str(exc) if isinstance(exc,RuntimeError) else _MESSAGES[status]
            if partial:
                message = "Diagnostic saved. " + (message if isinstance(exc, RuntimeError)
                    else "Timing could not be matched or verified. Check arguments and runtime.")
            elif phase == "fetching" and not isinstance(exc, RuntimeError):
                message = "Transfer or validation failed. Check SSH and available disk space."
            try:
                self._update(rid, status, message, ready=partial, measured=False,
                             can_fetch=not partial and recover and not os.path.lexists(recording))
            except (OSError,ValueError):
                # The in-memory update still tells the user that the run stopped.
                pass
        finally:
            with self.sessions.lock:
                self.sessions.active = None

    def open(self, rid):
        with self.sessions.lock:
            record = self.records.get(rid)
            if not record or not record["ready"]:
                raise KeyError(rid)
            measured = record["measured"]
        directory = self.base / rid
        checked_stat(self.base, directory=True)
        checked_stat(directory, directory=True)
        program = _verified(directory / "diagnostic")
        timing = None
        if measured:
            try:
                timing = k3_measure.load_measurement(directory / "timing", program.manifest)
            except (ValueError,OSError):
                with self.sessions.lock:
                    record.update(status="partial", measured=False,
                                  message="Timing file missing or invalid. Diagnostic verified.")
        return program, timing
