"""Inspect recorded CPU loops or project a fresh paired measurement. Always offline."""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import sys

from .k3_loop_plan import plan
from .k3_loop_report import summary, trace
from .k3_review import MAX_MANIFEST_BYTES, _unique, read_bounded


def _check_recording(data, directory):
    if data["platform"] != "k3":
        raise ValueError("a host test cannot be attached to a K3 recording")
    origin = data["origin"]
    expected = plan(directory, origin["launch"])
    row = expected["launches"][0]
    if (not row["eligible"] or expected["script_sha256"] != origin["script_sha256"]
            or expected["compiler_sha256"] != origin["compiler_sha256"]
            or row["compiled_object_sha256"] != data["hashes"]["original_obj"]
            or row["llir_sha256"] != data["hashes"]["llir"]
            or row["grid"] != [data["grid"], 1, 1]
            or any(row[k] != data[k] for k in ("shape_mnk", "tile_mnk", "threads", "k_steps", "sites"))):
        raise ValueError("recording and loop experiment have different code or launch conditions")
    return dict(trace_sha256=expected["trace_sha256"], launch=row["launch"], code_match=True,
                historical_inputs_verified=False)


def main(argv=None):
    p = argparse.ArgumentParser(prog="ruyi-profiler loops", description=__doc__)
    sub = p.add_subparsers(dest="action", required=True)
    check = sub.add_parser("plan", help="Check original LLVM loop boundaries without executing anything")
    check.add_argument("directory", type=Path, help="Diagnostic directory containing run.json")
    check.add_argument("--launch", type=int, help="1-based launch number (default: all)")
    report = sub.add_parser("report", help="Validate a loop capture and print JSON")
    report.add_argument("sample", type=Path)
    report.add_argument("--recording", type=Path, help="Verify program, object, IR and grid against a K3 diagnostic")
    report.add_argument("--html", type=Path, help="New offline HTML report")
    report.add_argument("--trace", type=Path, help="New Perfetto .pftrace file")
    args = p.parse_args(argv)
    try:
        if args.action == "plan":
            data = plan(args.directory, args.launch)
        else:
            raw = read_bounded(args.sample, MAX_MANIFEST_BYTES)
            sample = json.loads(raw, object_pairs_hook=_unique)
            data = summary(sample)
            data["sample_sha256"] = sha256(raw).hexdigest()
            if args.recording:
                data["recording"] = _check_recording(data, args.recording)
            outputs = []
            for path, ext in ((args.html, ".html"), (args.trace, ".pftrace")):
                if path and (path.suffix.lower() != ext or os.path.lexists(path) or not path.parent.is_dir()):
                    raise ValueError(f"choose a new {ext} file in an existing directory")
            if args.html:
                from .k3_loop_view import render
                from .k3_phases import HEAD
                outputs.append((args.html, render(sample, raw, HEAD)))
            if args.trace:
                outputs.append((args.trace, trace(sample)))
            for path, payload in outputs:
                with path.open("xb") as handle:
                    handle.write(payload)
        print(json.dumps(data, allow_nan=False, ensure_ascii=True, indent=2))
    except (OSError, ValueError, KeyError, TypeError, ArithmeticError, RecursionError) as exc:
        print(f"Invalid loop evidence: {exc}", file=sys.stderr)
        return 2
    return 0
