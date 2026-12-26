"""Export the two *marked* K3 GEMM launches from a completed recorder session.

Run: python -m ruyiai_profiler.k3.export_interop SESSION.json NEW_DIRECTORY
The Chrome timeline and Hatchet literal forest describe the same measured intervals.
Uninstrumented benchmark samples, artificial gap slices, and unobserved activity
are intentionally excluded. Child workers overlap: do not sum their wall times.
"""
import argparse
import json
from pathlib import Path

from .k3_trace import VARIANT_NAMES


def export(session):
    if not session.get("id") or session.get("status") != "complete":
        raise ValueError("Expected a completed K3 recorder session with an id")
    rows = [e for e in session["events"] if e["type"] == "diagnostic"]
    if sorted(r["variant"] for r in rows) != ["b1", "our"]:
        raise ValueError("Expected one marked launch for each measured variant")
    rows.sort(key=lambda r: r["start_ns"])
    origin = rows[0]["start_ns"]
    if rows[0]["end_ns"] > rows[1]["start_ns"]:
        raise ValueError("The recorded synchronous host calls overlap")
    events, roots = [], []
    # Chrome numbers for pid/tid here identify display tracks, not OS threads.
    lanes = {0: "Marked host calls"}

    def interval(name, cat, lane, start, end, args):
        duration = end - start
        if not all(type(n) is int for n in (start, end)) or duration <= 0:
            raise ValueError("Expected integer ns endpoints and a positive duration")
        events.append(dict(name=name, cat=cat, ph="X", pid=1, tid=lane,
                           ts=(start-origin)/1000, dur=duration/1000,
                           args=dict(args, start_ns=start, end_ns=end, duration_ns=duration)))
        # Literal 'wall_ns' is the observed span of this individual event.
        # There is no invented exclusive time, parent sum or session-duration metric.
        return {"frame": {"name": name, "type": "function"}, "metrics": {"wall_ns": duration},
                "children": []}

    for r in rows:
        v, a, b = r["variant"], r["start_ns"], r["end_ns"]
        variant = VARIANT_NAMES[v]
        if b-a != r["duration_ns"] or len(r["workers"]) != (32 if v == "b1" else 8):
            raise ValueError("Inconsistent launch duration or missing worker intervals")
        cid = f"{session['id']}:marked:{v}"
        args = dict(run_id=session["id"], correlation_id=cid, variant=v)
        root = interval(variant, "host_call", 0, a, b, args)
        seen = {}
        for j,(cpu, end_cpu, tid, start, end) in enumerate(r["workers"]):
            if cpu != end_cpu or cpu not in range(8,16) or not a <= start < end <= b:
                raise ValueError("Unstable CPU or worker outside its recorded parent")
            seen.setdefault(cpu, []).append((start,end))
            lanes[cpu] = f"K3 A100 CPU {cpu:02d}"
            detail = dict(args, cpu=cpu)
            if tid >= 0:
                detail["os_tid"] = tid
            kind = "callback" if v == "b1" else "worker"
            child = interval(f"{variant} / {kind} {j:02d}", kind, cpu, start, end, detail)
            root["children"].append(child)
        for spans in seen.values():
            ordered = sorted(spans)
            if any(end > start for (_,end), (start,_) in zip(ordered,ordered[1:])):
                raise ValueError("Overlapping intervals on one CPU track")
        roots.append(root)
    metadata = [dict(name="thread_name", ph="M", pid=1, tid=lane, args=dict(name=name))
                for lane, name in lanes.items()]
    return dict(traceEvents=metadata+events, displayTimeUnit="ns"), roots


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("session", type=Path)
    p.add_argument("output", type=Path, help="new output directory")
    args = p.parse_args()
    chrome, hatchet = export(json.loads(args.session.read_bytes()))
    args.output.mkdir(parents=True, exist_ok=False)
    for name, data in [("chrome-trace.json", chrome), ("hatchet-literal.json", hatchet)]:
        (args.output / name).write_text(json.dumps(data, indent=2)+"\n", encoding="utf-8")


if __name__ == "__main__":
    main()
