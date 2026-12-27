"""RuyiAI Profiler | replay, measure and inspect K3 workloads."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

VERSION = "0.5.0rc20"
COMMANDS = {
    "compiler":"Record your own Triton script or compare two CPU environments",
    "open":"Record your script or open a saved recording",
    "check":"Check SSH access and the selected K3 build without launching kernels",
    "inspect":"Verify a saved session offline",
    "review":"Verify an offline CPU program profile and show each executed kernel",
    "loops":"Check original matmul loop boundaries or review paired CPU phase timings",
    "operator-report":"Export local HTML, Markdown, IR, ISA and Perfetto evidence from a saved CPU recording",
    "pairs":"Review a same-input CPU retest or a two/three-way K3 matmul trial",
    "cpu":"Prepare the pinned Triton-RISCV CPU runtime or record a board script",
    "hotspots":"Rank self time in a Buddy CPU dataset or Triton host trace",
    "setup":"Prepare dependencies in your own K3 account (first installation only)",
}


def main(argv=None):
    args = list(sys.argv[1:] if argv is None else argv)
    parser = argparse.ArgumentParser(prog="ruyi-profiler", description=__doc__,
                    formatter_class=argparse.RawDescriptionHelpFormatter,
                    epilog="\n".join(f"  {k:<10} {v}" for k,v in COMMANDS.items()))
    parser.add_argument("--version", action="version", version=VERSION)
    parser.add_argument("command", choices=COMMANDS)
    task = parser.parse_args(args[:1]).command
    del args[:1]
    if task == "compiler":
        from .compiler_cli import main as compiler
        return compiler(args)
    if task == "loops":
        from .k3_loops import main as loops
        return loops(args)
    if task == "pairs":
        from .k3_pairs import main as pairs
        return pairs(args)
    if task == "cpu":
        from .k3_cpu import main as cpu
        return cpu(args)
    if task == "hotspots":
        from .hotspots import main as run
        return run(args)
    if task == "setup":
        setup = Path(__file__).with_name("board_setup")/"k3_board_setup.py"
        if not setup.is_file():
            setup = Path(__file__).resolve().parents[1]/"deploy/k3_board_setup.py"
        return subprocess.call([sys.executable,str(setup),*args])
    from . import k3_live
    from .k3_session import summarize, format_summary, load_recording, check_board
    cmd = argparse.ArgumentParser(prog=f"ruyi-profiler {task}",description=COMMANDS[task])
    if task == "open":
        k3_live.add_arguments(cmd)
        cmd.add_argument("--no-browser", action="store_true")
        cmd.set_defaults(port=0)
    elif task == "operator-report":
        cmd.add_argument("directory", type=Path, help="Recording folder containing run.json or diagnostic/")
        cmd.add_argument("--attention", type=Path, help="Verified SDPA trial directory with warm.json")
        cmd.add_argument("--launch", type=int, help="One-based launch number. Default: all configurations")
        cmd.add_argument("--measurement", type=Path, help="Optional matching process measurement for your recording")
        cmd.add_argument("--output", required=True, type=Path, help="New .zip file outside the recording")
    elif task == "review":
        cmd.add_argument("directory", type=Path, help="Profile folder containing run.json")
        view = cmd.add_mutually_exclusive_group()
        view.add_argument("--summary", action="store_true", help="Show build time and top launch configurations")
        view.add_argument("--json", action="store_true", help="Export all ranked configurations and Perfetto launch IDs")
    elif task == "inspect":
        cmd.add_argument("recording", type=Path,
                         help="Recording directory, session.json or events.jsonl")
        cmd.add_argument("--json", action="store_true")
    else:
        cmd.add_argument("--host", default=os.environ.get("RUYI_K3_HOST","k3.invalid"))
        cmd.add_argument("--remote-dir", default=os.environ.get("RUYI_K3_DIR","ruyi-k3-profiler"))
        cmd.add_argument("--layout", choices=("panel32","wide64"))
    a = cmd.parse_args(args)
    try:
        if task == "operator-report":
            from .k3_operator import export
            directory = a.directory
            trial = None
            if a.attention:
                from .k3_attention import paired_trial
                if a.measurement:
                    raise ValueError("Use attention with a diagnostic folder and no process timing")
                trial = paired_trial(a.attention, k3_live.ProgramReplay(directory).manifest)[0]
            export(directory, a.output, a.launch, a.measurement, attention=trial)
            print(f"Internal report: {a.output} (extract, then open report.html)")
            return 0
        if task == "open":
            a.open = not a.no_browser
            return k3_live.run(a)
        if task == "review":
            from .k3_review import review
            report = review(a.directory, summary=a.summary, as_json=a.json)
            print(report)
            return 0
        if task == "inspect":
            s = summarize(load_recording(a.recording))
            if a.json:
                print(json.dumps(s, indent=2))
            else:
                print(a.recording)
                print(format_summary(s))
                print(f"All {s['checked_values_per_call']} outputs checked per call. Diagnostic calls excluded.")
            return 0
        if task == "check":
            if a.layout:
                os.environ["RUYI_K3_LAYOUT"] = a.layout
            print(check_board(a.host, a.remote_dir)["message"])
            return 0
    except (OSError, ValueError, TypeError, KeyError, RuntimeError, subprocess.TimeoutExpired) as exc:
        print(f"{task}: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
