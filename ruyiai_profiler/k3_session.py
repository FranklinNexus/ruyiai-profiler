"""One validated timing summary shared by CLI, archive and HTTP exports."""
import json
from pathlib import Path
from statistics import median
import subprocess

from .k3.k3_trace import timelines
from .k3_evidence import build_evidence
from .k3_layout import selected_layout


def summarize(events, *, expected_layout=None):
    ids = [e for e in events if e["type"] == "launch_identity"]
    if len(ids) != 2 or sorted(e["mode"] for e in ids) != ["marked", "timed"]:
        raise ValueError("Need both timed and marked launch identities")
    timed, marked = sorted(ids, key=lambda e: e["mode"], reverse=True)
    layout = timed.get("specialized_layout")
    if not layout and timed.get("specialized_sha256") == build_evidence("wide64")["specialized_sha256"]:
        layout = "wide64"  # archived pre-selector recordings
    if layout not in ("wide64", "panel32") or expected_layout and expected_layout != layout:
        raise ValueError("The loaded kernel does not match the requested layout")
    for field in ("specialized_layout","specialized_library","specialized_sha256","vendor","grid","shape"):
        if timed.get(field) != marked.get(field):
            raise ValueError(f"Different {field} in timed and diagnostic calls")
    ref = build_evidence(layout)
    if timed.get("specialized_sha256") != ref["specialized_sha256"]:
        raise ValueError("Kernel fingerprint differs from the verified build")
    samples = [e for e in events if e["type"] == "sample"]
    rounds = len(samples) // 2
    if not 1 <= rounds <= 100:
        raise ValueError("Expected 1 to 100 complete pairs")
    # This checks full outputs, worker containment, one sample per variant/round
    # and non-overlap. Never compute a winner from a partial trace.
    timelines(events, rounds)
    groups = {v: [e["duration_ns"] for e in samples if e["variant"] == v] for v in ("b1", "our")}
    b1, our = (median(group) for group in groups.values())
    overlap = max(map(min, groups.values())) <= min(map(max, groups.values()))
    return dict(schema="ruyiai.k3.timing.v1", shape_mnk=[512, 256, 2048], dtype="fp16", layout=layout,
                scope="Uninstrumented synchronous native calls including packing and sync. Excludes warm-up and output checks.",
                checked_values_per_call=512*256, pairs=rounds,
                vendor=timed["vendor"], specialized_sha256=timed["specialized_sha256"],
                vendor_reference_matches=timed["vendor"].get("compiler_hash")==ref["vendor_compiler_hash"],
                median_ns={"b1":b1, "our":our}, duration_change_percent=100*(our-b1)/b1,
                ranges_overlap=overlap,
                caution="Repeat with more pairs before drawing conclusions." if overlap or rounds < 6 else None,
                pairs_ns=[{e["variant"]:e["duration_ns"] for e in samples if e["round"]==r}
                          for r in range(1, rounds+1)])


def format_summary(row):
    m = row["median_ns"]
    return (f"{row['pairs']} pairs | b1 {m['b1']/1e6:.3f} ms | {row['layout']} {m['our']/1e6:.3f} ms"
            f" | median time {row['duration_change_percent']:+.1f}% vs b1"
            + (f"\n{row['caution']}" if row["caution"] else ""))


def load_recording(path):
    path = Path(path)
    if path.is_dir():
        path = path / ("session.json" if (path/"session.json").is_file() else "events.jsonl")
    if path.name == "events.jsonl":
        return [json.loads(line) for line in path.read_bytes().splitlines() if line.strip()]
    data = json.loads(path.read_bytes())
    if data.get("status") != "complete":
        raise ValueError("Select a completed session.json or events.jsonl")
    return data["events"]


def check_board(host, remote_dir):
    """Explicit read-only preflight. It neither installs dependencies nor runs a benchmark."""
    from .k3_ssh import ssh_command, CHECK_WORKSPACE, _environment
    layout = selected_layout()
    script = _environment(remote_dir) + CHECK_WORKSPACE + """
test "$(uname -m)" = riscv64 || { echo "Expected a RISC-V K3 board." >&2; exit 2; }
for cmd in flock timeout sha256sum; do
    command -v "$cmd" >/dev/null || { echo "Missing board tool: $cmd" >&2; exit 2; }
done
for f in py/usr/bin/python3.13 site/torch/__init__.py site/triton/backends/spine_triton/driver.py; do
    test -r "$f" || { echo "Missing $f. Run the board setup first." >&2; exit 2; }
done
sha256sum "our_v2/lib-$RUYI_K3_LAYOUT.so"
"""
    try:
        result = subprocess.run(ssh_command(host), input=script.encode(), stdout=subprocess.PIPE,
                                stderr=subprocess.PIPE, timeout=32)
    except subprocess.TimeoutExpired:
        raise RuntimeError("SSH timed out. Check the network and your SSH alias, then try again.") from None
    if result.returncode:
        error = result.stderr.decode(errors="replace").strip()[-500:]
        if "does not exist" in error or "Missing " in error or "prepared" in error:
            raise RuntimeError(error + " See the board setup instructions.")
        raise RuntimeError(f"Check SSH access to {host} (BatchMode). {error}")
    lines = result.stdout.decode(errors="replace").splitlines()
    if not lines or lines[-1].split()[:1] != [build_evidence(layout)["specialized_sha256"]]:
        raise RuntimeError(f"Unexpected {layout} library fingerprint. Verify your K3 setup.")
    return {"ok":True, "layout":layout,
            "message":f"Connected to {host}. Board files and {layout} fingerprint verified. No benchmark ran."}
