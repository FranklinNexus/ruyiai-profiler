"""Compare complete, independent K3 script processes with auto selection off and on."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import statistics
import sys
import tempfile

from .k3.k3_trace import encode
from .k3_cpu import _program_argv, _run_board

SCOPE = ("Board process wall time from starting ruyi-cpu.sh run to exit, including shell, "
         "Python startup, imports, JIT and script execution. Not kernel time.")
POLICY = ("Auto on requests selection; it does not prove that a specialized kernel ran. "
          "Exit status is checked, not output accuracy.")
_BACKEND_FIELDS = ("driver_sha256", "compiler_sha256", "adapter_sha256")
_BINDING_FIELDS = ("command_hmac", "runtime_sha256", *_BACKEND_FIELDS)
# Run in the SSH user's home. Only the controller can write to the reporting
# channel; no script streams or command lines become evidence.
_BOARD = r'''
import hashlib, json, os, re, signal, subprocess, sys, time
from pathlib import Path

runner = Path("ruyi-profiler-triton39-11b5b8d/ruyi-cpu.sh")
script = Path(config["argv"][0])
clock_ns = lambda: time.clock_gettime_ns(time.CLOCK_MONOTONIC_RAW)

def expired(signum, frame):
    raise TimeoutError

signal.signal(signal.SIGALRM, expired)

def digest(path):
    if not path.is_file():
        raise SystemExit(21)
    with path.open("rb") as src:
        h = hashlib.sha256()
        for block in iter(lambda: src.read(1 << 20), b""):
            h.update(block)
        return h.hexdigest()

before = digest(script)
if not runner.is_file():
    raise SystemExit(25)
runner_hash = digest(runner)
layer = runner.with_name("active").resolve()
sys.path.insert(0, str(runner.resolve().parent))

def read_binding():
    try:
        from k3_binding import binding
        info = binding(config["argv"])
    except (ImportError, OSError, RuntimeError, ValueError):
        raise SystemExit(25)
    if (not isinstance(info, dict) or set(info) != set(config["fields"])
            or any(not isinstance(v, str) or not re.fullmatch("[0-9a-f]{64}", v) for v in info.values())):
        raise SystemExit(25)
    return info.copy()

info = read_binding()
command = ["bash", str(runner), "run", *config["argv"]]
rows = []

def execute(pair, auto):
    env = dict(os.environ, TRITON_RISCV_OPENMP_THREADS=str(config["threads"]),
               RUYI_K3_AUTO=str(int(auto)))
    start = clock_ns()
    child = subprocess.Popen(command, env=env, stdin=subprocess.DEVNULL,
                             stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                             start_new_session=True)
    try:
        # A blocking wait avoids the 50-ms polling granularity of older
        # Python subprocess.wait(timeout=...) implementations on Linux.
        signal.alarm(config["timeout"])
        status = child.wait()
        end = clock_ns()
    except TimeoutError:
        try:
            os.killpg(child.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        child.wait()
        raise SystemExit(22)
    finally:
        signal.alarm(0)
    if status:
        raise SystemExit(28 if status == 3 else 23)
    if (digest(script) != before or digest(runner) != runner_hash
            or runner.with_name("active").resolve() != layer or read_binding() != info):
        raise SystemExit(24)
    rows.append([pair, auto, start, end])

for pair in range(config["pairs"] + 1):
    for auto in ((True, False) if pair and pair % 2 == 0 else (False, True)):
        execute(pair, auto)
print(json.dumps([before, digest(script), runner_hash, rows, info]))
'''


def _request(argv, threads, pairs, timeout):
    config = dict(argv=argv, threads=threads, pairs=pairs, timeout=timeout, fields=_BINDING_FIELDS)
    # One ASCII JSON line (strings and integers only) inside a quoted here-doc.
    # The shell never evaluates or expands the user's arguments.
    return ('set -eu\ncd "$HOME"\nexec python3 -I -B - <<\'RUYI_TIMING\'\nconfig = '
            + json.dumps(config) + "\n" + _BOARD + "\nRUYI_TIMING\n").encode("ascii")


def _checked_binding(info):
    if (not isinstance(info, dict) or info.keys() != set(_BINDING_FIELDS)
            or any(not isinstance(v, str) or not re.fullmatch("[0-9a-f]{64}", v) for v in info.values())):
        raise ValueError("Missing or invalid command and runtime binding")
    return info


def _summarize(payload, pairs, threads, *, legacy=False):
    invalid = ValueError("Incomplete or inconsistent K3 process measurements")
    try:
        before, after, runner, rows, *extra = json.loads(payload)
    except (TypeError, ValueError, RecursionError):
        raise invalid from None
    if len(extra) != (0 if legacy else 1):
        raise ValueError("Unexpected command and runtime binding; check the board setup")
    if (before != after or not all(isinstance(v, str) and re.fullmatch("[0-9a-f]{64}", v)
                                    for v in (before, runner))
            or not isinstance(rows, list) or len(rows) != (pairs + 1) * 2):
        raise invalid
    previous = 0
    readings = []
    for i, row in enumerate(rows):
        if not isinstance(row, list) or len(row) != 4:
            raise invalid
        pair, auto, start, end = row
        expected = i // 2
        expected_auto = bool(i % 2) if expected == 0 or expected % 2 else not bool(i % 2)
        if (type(pair) is not int or pair != expected
                or auto is not expected_auto
                or type(start) is not int or type(end) is not int or not previous <= start < end < 2**63):
            raise invalid
        previous = end
        readings.append(dict(pair=pair, auto=auto, start_ns=start, end_ns=end, duration_ns=end-start))
    samples = readings[2:]
    values = {label: [row["duration_ns"] for row in samples if row["auto"] is enabled]
              for label, enabled in (("off", False), ("on", True))}
    medians = {label: statistics.median(series) for label, series in values.items()}
    summary = dict(schema="ruyi.cpu.measure.v1", scope=SCOPE, interpretation=POLICY,
                clock="CLOCK_MONOTONIC_RAW", threads=threads, pairs=pairs,
                script_sha256=before, script_sha256_after=after, runner_sha256=runner,
                warmups=readings[:2], samples=samples, median_ns=medians,
                median_change_percent=100 * (medians["on"] / medians["off"] - 1),
                auto_on_faster_pairs=sum(on < off for off, on in zip(values["off"], values["on"])))
    if not legacy:
        summary["binding"] = _checked_binding(extra[0])
    return summary


def _trace(summary):
    slices = [(1, f"Pair {row['pair']} | auto {'on' if row['auto'] else 'off'}",
               row["start_ns"], row["end_ns"]) for row in summary["samples"]]
    return encode({1: "Board processes | requested policy, not kernel identity"},
                  slices, category="K3 process wall time")


def load_measurement(folder, program):
    """Verify paired command/runtime identities; only two legacy reports may omit both."""
    from .k3_review import read_bounded, checked_stat
    folder = Path(folder).absolute()
    checked_stat(folder, directory=True)
    try:
        row = json.loads(read_bounded(folder / "summary.json", 1 << 20))
        pairs, threads = row["pairs"], row["threads"]
        if type(pairs) is not int or pairs not in range(2,101,2) or type(threads) is not int or threads not in (0,8):
            raise ValueError("Invalid measurement configuration")
        if row["script_sha256"] != program["script_sha256"] or any(
                e["threads"] != threads for e in program["events"]):
            raise ValueError("Measurement and recording require the same script and thread setting")
        readings = [[e["pair"], e["auto"], e["start_ns"], e["end_ns"]]
                    for e in row["warmups"] + row["samples"]]
        payload = [row["script_sha256"], row["script_sha256_after"], row["runner_sha256"], readings]
        if ("binding" in row) != ("binding" in program):
            raise ValueError("Cannot pair a legacy report with a bound report; collect both with the same setup")
        if "binding" in row:
            info = _checked_binding(row["binding"])
            recording = _checked_binding(program["binding"])
            if info["command_hmac"] != recording["command_hmac"]:
                raise ValueError("Command or arguments differ between measurement and recording")
            if info != recording:
                raise ValueError("Runtime or backend differs between measurement and recording")
            env = program.get("environment")
            if not isinstance(env, dict) or any(info[k] != env.get(k) for k in _BACKEND_FIELDS):
                raise ValueError("Recorded backend environment does not match the binding")
            payload.append(info)
        checked = _summarize(json.dumps(payload), pairs, threads, legacy="binding" not in row)
    except (KeyError, TypeError, RecursionError) as exc:
        raise ValueError("Incomplete process measurements") from exc
    trace = _trace(checked)
    checked["samples_pftrace_sha256"] = hashlib.sha256(trace).hexdigest()
    if checked != row or trace != read_bounded(folder / "samples.pftrace"):
        raise ValueError("Inconsistent process measurements or trace")
    return checked, trace


def _publish(output, summary):
    trace = _trace(summary)
    summary["samples_pftrace_sha256"] = hashlib.sha256(trace).hexdigest()
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        stage = Path(tmp) / "measurement"
        stage.mkdir(mode=0o700)
        (stage / "samples.pftrace").write_bytes(trace)
        (stage / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        if os.path.lexists(output):
            raise ValueError("Output directory already in use")
        stage.rename(output)


def measure_program(host, script, arguments, threads, pairs, output, *, timeout=600):
    """Measure once per planned sample, publish atomically and return summary.json as a dict."""
    argv = _program_argv(script, arguments, threads)
    if type(pairs) is not int or pairs not in range(2, 101, 2):
        raise RuntimeError("Choose an even number of pairs from 2 to 100.")
    if type(timeout) is not int or not 1 <= timeout <= 3600:
        raise RuntimeError("Choose a timeout of 1 to 3600 seconds per process.")
    try:
        output = Path(output).absolute()
        if os.path.lexists(output):
            raise RuntimeError("Use a new output directory.")
        output.parent.mkdir(parents=True, exist_ok=True)
    except (OSError, TypeError, ValueError):
        raise RuntimeError("Choose a new writable measurement directory.") from None

    request = _request(argv, threads, pairs, timeout)
    payload = _run_board(host, request, (2 * pairs + 2) * timeout + 60, reply=True)
    try:
        summary = _summarize(payload, pairs, threads)
    except (ValueError, TypeError):
        raise RuntimeError("Invalid measurement or binding. Check the board setup and script stability.") from None
    try:
        _publish(output, summary)
    except (OSError, TypeError, ValueError):
        raise RuntimeError("Cannot publish measurement. Check output permissions and available space.") from None
    return summary


def main(argv=None):
    p = argparse.ArgumentParser(prog="ruyi-profiler cpu measure", description=__doc__,
                                epilog="Runs the script twice for warm-up and twice per pair. " + POLICY)
    p.add_argument("--host", default=os.getenv("RUYI_K3_HOST", "k3.invalid"))
    p.add_argument("--threads", type=int, choices=(0, 8), default=8)
    p.add_argument("--pairs", type=int, default=2, help="Even number of AB/BA pairs (2..100)")
    p.add_argument("--timeout", type=int, default=600, help="Seconds per process, including warm-up (1..3600)")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("script", help="Existing board script, absolute or relative to the SSH user's home")
    p.add_argument("arguments", nargs=argparse.REMAINDER)
    args = p.parse_args(argv)
    if args.pairs not in range(2, 101, 2) or not 1 <= args.timeout <= 3600:
        p.error("Expected an even pair count from 2 to 100 and a timeout from 1 to 3600 seconds")
    try:
        print(f"Running 2 warm-ups and {args.pairs} alternating off/on pairs. {SCOPE}", flush=True)
        summary = measure_program(args.host, args.script, args.arguments, args.threads,
                                  args.pairs, args.output, timeout=args.timeout)
    except RuntimeError as exc:
        print(f"CPU measurement failed: {exc}", file=sys.stderr)
        return 1
    medians = summary["median_ns"]
    print(f"Process medians: off {medians['off']/1e6:.3f} ms, on {medians['on']/1e6:.3f} ms "
          f"({summary['median_change_percent']:+.1f}%). {POLICY}\n{args.output.absolute()}")
    return 0
