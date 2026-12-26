"""Manage an isolated RISC-V runtime and collect a board-resident Python script."""
import argparse
from base64 import b64encode
from pathlib import Path
import os
import re
import shlex
import subprocess
import tempfile
from uuid import uuid4

from .k3_ssh import ssh_command
from .k3_review import review

ROOT = "ruyi-profiler-triton39-11b5b8d"


class BoardConnectionError(RuntimeError):
    """SSH lost the final status. A recording may be recoverable by ID."""


def remote(host, script, timeout):
    subprocess.run(ssh_command(host), input=("set -eu\numask 077\n" + script + "\n").encode(),
                   timeout=timeout, check=True)


def install(host):
    package = Path(__file__).resolve().parent
    src = package / "board_setup/k3_triton39"
    if not src.is_dir():
        src = package.parent / "deploy/k3_triton39"
    files = [src / name for name in ["install_overlay.py", "record.py", "k3_binding.py",
                                     "ruyi-cpu.sh", "build_panels.sh"]]
    files += [package / name for name in ("k3_review.py", "k3_pmu.py", "k3_retest.py")]
    files += [package / name for name in ("k3_loop_ir.py", "k3_loop_native.py",
                                          "k3_loop_report.py", "k3_loop_capture.py")]
    files += [src.parent / "k3_setup_assets" / name
              for name in ("panel32-worker.cpp", "panel32-pack.S", "panel32-micro.S")]
    files += [package / "k3" / name for name in ["auto_cpu.py", "dispatch.py", "k3_trace.py"]]
    script = (src / "setup.sh").read_text(encoding="utf-8")
    script += """
exec 8>"$HOME/ruyi-k3-profiler/.ruyi-profiler-capture.lock"
flock -n 8 || { echo "Board busy. Retry later." >&2; exit 3; }
"""
    for path in files:
        content = path.read_text(encoding="utf-8").encode()
        target = path.name
        script += (f"printf %s {b64encode(content).decode()} | base64 -d > {target}.new\n"
                   f"mv -T {target}.new {target}\n")
    script += 'bash build_panels.sh\npython3.13 install_overlay.py\n'
    remote(host, script, 720)
    print(f"Ready: ~/{ROOT}/ruyi-cpu.sh (auto selection defaults to off)")


def _program_argv(script, arguments, threads):
    if type(threads) is not int or threads not in (0, 8):
        raise RuntimeError("Choose 0 or 8 CPU threads.")
    if (not isinstance(script, str) or not script or script.startswith("-")
            or any(ord(c) < 32 for c in script)):
        raise RuntimeError("Enter a board script path relative to your SSH home, or an absolute path.")
    if not isinstance(arguments, (tuple, list)) or any(
            not isinstance(item, str) or "\0" in item for item in arguments):
        raise RuntimeError("Supply the script arguments as a list of strings without NUL characters.")
    argv = [script, *arguments]
    try:
        for item in argv:
            item.encode("utf-8")
    except UnicodeEncodeError:
        raise RuntimeError("Use valid UTF-8 for the script path and arguments.") from None
    return argv


def _run_board(host, payload, timeout, *, reply=False):
    """Send one private request over SSH stdin; never echo board output or retry."""
    try:
        result = subprocess.run(ssh_command(host), input=payload, timeout=timeout,
                                stdout=subprocess.PIPE if reply else subprocess.DEVNULL,
                                stderr=subprocess.DEVNULL)
    except subprocess.TimeoutExpired:
        raise BoardConnectionError("SSH timed out. Check the board job before starting another run.") from None
    except (OSError, ValueError, RuntimeError, subprocess.SubprocessError):
        raise RuntimeError("SSH unavailable. Check the host alias, SSH client and key access.") from None
    if result.returncode == 255:
        raise BoardConnectionError("SSH connection failed. Check the host alias, network and key access.")
    if result.returncode:
        messages = {
            21: "Board script not found or unreadable. Check the path relative to your SSH home.",
            22: "Board script timed out. Check its runtime before starting another run.",
            23: "Script or launcher failed. Check the command directly in the board environment.",
            24: "Script, command or runtime changed during comparison. Use a stable setup.",
            25: "CPU runtime or command binding unavailable. Run ruyi-profiler cpu setup first.",
            26: "Recording ID already exists. Fetch that recording or choose a new ID.",
            27: "No complete CPU launch recording. Check script arguments and the Triton CPU backend.",
            28: "Board may be busy or the script exited with code 3. Check the board job.",
            29: "Evidence export failed or the script exited with code 29. Check the compiler cache and artifact limits before rerunning.",
            30: "Block capture requires an updated private K3 recorder.",
            31: "Worker counters require an updated private K3 recorder.",
        }
        raise RuntimeError(messages.get(result.returncode, "Board request failed. Check SSH and CPU setup."))
    return result.stdout if reply else None


def _job(capture_id):
    if not isinstance(capture_id, str) or not re.fullmatch("[0-9a-f]{32}", capture_id):
        raise RuntimeError("Use a 32-character lowercase hexadecimal recording ID.")
    return f"{ROOT}/capture-{capture_id}"


def capture_program(host, capture_id, script, arguments, threads, auto, *, blocks=False, counters=False):
    """Record once on K3. Transfer is a separate, independently recoverable step."""
    job = _job(capture_id)
    argv = _program_argv(script, arguments, threads)
    if type(auto) is not bool:
        raise RuntimeError("Choose whether to enable automatic selection.")
    if type(blocks) is not bool or (blocks and auto):
        raise RuntimeError("Block capture requires the original Triton kernel.")
    if type(counters) is not bool or (counters and not blocks):
        raise RuntimeError("Worker counters require original kernel block capture.")
    request = f"""set -eu
umask 077
cd "$HOME"
set -- {shlex.join(argv)}
test -f "$1" && test -r "$1" || exit 21
for file in {ROOT}/ruyi-cpu.sh {ROOT}/record.py {ROOT}/k3_binding.py \
{ROOT}/active/triton/backends/triton_shared/auto_cpu.py ruyi-k3-profiler/env.sh; do
  test -r "$file" || exit 25
done
if [ -e {job} ] || [ -L {job} ]; then exit 26; fi
export RUYI_CAPTURE_BLOCKS={int(blocks)}
export RUYI_CAPTURE_COUNTERS={int(counters)}
if [ "$RUYI_CAPTURE_COUNTERS" = 1 ]; then
  grep -q 'RUYI_CAPTURE_COUNTERS' {ROOT}/record.py &&
    grep -q 'validate_worker_counters' {ROOT}/k3_review.py &&
    grep -q 'RUYI_CAPTURE_COUNTERS' {ROOT}/active/triton/backends/triton_shared/driver.py &&
    grep -q 'RUYI_CAPTURE_COUNTERS' {ROOT}/active/triton/backends/triton_shared/auto_cpu.py || exit 31
fi
if [ "$RUYI_CAPTURE_BLOCKS" = 1 ]; then
  test -r {ROOT}/k3_pmu.py && grep -q 'RUYI_CAPTURE_BLOCKS' {ROOT}/record.py &&
    grep -q 'instrument_blocks' {ROOT}/active/triton/backends/triton_shared/driver.py || exit 30
fi
export RUYI_K3_AUTO={int(auto)} TRITON_RISCV_OPENMP_THREADS={threads} RUYI_CAPTURE_BUILDS=1 RUYI_CAPTURE_EXECUTION=1
status=0
timeout -k 10 600 bash {ROOT}/ruyi-cpu.sh record {job} "$@" </dev/null >/dev/null 2>&1 || status=$?
case "$status" in
  0) test -s {job}/run.json && test -s {job}/trace.pftrace || exit 27 ;;
  2) exit 27 ;;
  3) exit 28 ;;
  29) exit 29 ;;
  124|137) exit 22 ;;
  *) exit 23 ;;
esac
"""
    _run_board(host, request.encode("utf-8"), 660)


def record(args):
    output = args.output.absolute()
    if os.path.lexists(output):
        raise ValueError("Use a new recording directory")
    output.parent.mkdir(parents=True, exist_ok=True)
    capture_id = uuid4().hex
    print(f"Recording ID: {capture_id}. If transfer stops after capture, run "
          f"ruyi-profiler cpu fetch --host {args.host} --output NEW_DIR {capture_id}", flush=True)
    capture_program(args.host, capture_id, args.script, args.arguments, args.threads, args.auto,
                    blocks=args.blocks or args.counters, counters=args.counters)
    print(f"Private board copy: ~/{_job(capture_id)}")
    fetch(args.host, capture_id, output)


def fetch(host, capture_id, output, *, quiet=False):
    """Recover a completed recording without launching the user's program."""
    job = _job(capture_id)
    try:
        ssh_command(host)  # Validate the host before constructing the SCP operand.
    except (OSError, ValueError, RuntimeError):
        raise RuntimeError("Check the SSH host alias and OpenSSH installation.") from None
    try:
        output = Path(output).absolute()
        if os.path.lexists(output):
            raise RuntimeError("Use a new recording directory.")
        output.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
            stage = Path(tmp) / "profile"
            subprocess.run(["scp", "-qr", "-o", "BatchMode=yes", "-o", "ConnectTimeout=45",
                            f"{host}:{job}", str(stage)], check=True, timeout=180,
                           stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL if quiet else None,
                           stderr=subprocess.DEVNULL if quiet else None)
            review(stage)
            if os.path.lexists(output):
                raise RuntimeError("Output already in use. Choose a new directory.")
            stage.rename(output)
    except subprocess.SubprocessError:
        raise RuntimeError("Transfer failed. Check SSH and fetch the existing recording ID again.") from None
    except (OSError, ValueError, TypeError):
        if not quiet:
            raise
        raise RuntimeError("Cannot save or verify recording. Check the recording ID and output directory.") from None
    if not quiet:
        print(review(output))


def main(argv):
    if argv and argv[0] == "measure":
        from .k3_measure import main as measure
        return measure(argv[1:])
    p = argparse.ArgumentParser(prog="ruyi-profiler cpu", description=__doc__)
    actions = p.add_subparsers(dest="action", required=True)
    setup = actions.add_parser("setup", help="Install the pinned backend beside your existing K3 environment")
    actions.add_parser("measure", help="Compare complete processes with selection off/on; see measure --help")
    capture = actions.add_parser("record", help="Run an existing board script from your SSH home")
    resume = actions.add_parser("fetch", help="Recover a finished diagnostic without rerunning the script")
    resume.add_argument("--output", type=Path, required=True)
    resume.add_argument("capture_id")
    for cmd in (setup, capture, resume):
        cmd.add_argument("--host", default=os.getenv("RUYI_K3_HOST","k3.invalid"))
    capture.add_argument("--output", type=Path, required=True)
    capture.add_argument("--threads", type=int, choices=(0, 8), default=0)
    mode = capture.add_mutually_exclusive_group()
    mode.add_argument("--auto", action="store_true", help="Allow validated FP16 GEMM substitution")
    mode.add_argument("--blocks", action="store_true", help="Trace original grid programs and probe PMU availability after the script")
    mode.add_argument("--counters", action="store_true", help="Trace original grid programs and count user cycles/instructions on each worker (high overhead)")
    capture.add_argument("script", help="Path to your Python script on K3, absolute or relative to the SSH home")
    capture.add_argument("arguments", nargs=argparse.REMAINDER, help="Arguments passed to the script")
    args = p.parse_args(argv)
    try:
        if args.action == "setup":
            install(args.host)
        elif args.action == "fetch":
            fetch(args.host, args.capture_id, args.output)
        else:
            record(args)
    except subprocess.CalledProcessError as exc:
        p.exit(1, f"CPU command failed (exit {exc.returncode}). See the board error above.\n")
    except (OSError, ValueError, RuntimeError, subprocess.TimeoutExpired) as exc:
        p.exit(1, f"CPU command failed: {exc}\n")
    return 0
