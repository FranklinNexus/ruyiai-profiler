"""Encode native Perfetto TrackEvent packets using their stable protobuf wire fields."""
from collections import defaultdict


VARIANT_NAMES = {"b1": "FlagGems b1", "our": "RuyiAI K3 Specialized"}


def _unsigned(value):
    out = bytearray()
    while value >= 128:
        out.append((value & 127) | 128)
        value >>= 7
    out.append(value)
    return bytes(out)


def _number(field, value):
    return _unsigned(field << 3) + _unsigned(value)


def _blob(field, value):
    if isinstance(value, str):
        value = value.encode("utf-8")
    return _unsigned((field << 3) | 2) + _unsigned(len(value)) + value


def encode(tracks, slices, *, annotations=None, category="K3 FP16 GEMM"):
    """Encode board-clock slices and optional named details used by the native inspector."""
    def packet(fields):
        return _blob(1, _number(10, 1) + fields)

    payload = bytearray(packet(_number(13, 1)))
    for uuid, name in tracks.items():
        payload += packet(_blob(60, _number(1, uuid) + _blob(2, name)))
    origin = min(row[2] for row in slices)
    events = [(t, begin, uuid, name) for uuid, name, start, end in slices
              for t, begin in [(start, True), (end, False)]]
    for timestamp, begin, uuid, name in sorted(events):
        event = _number(9, 1 if begin else 2) + _number(11, uuid)
        if begin:
            event += _blob(23, name) + _blob(22, category)
            for key, value in (annotations or {}).get(name, {}).items():
                # TrackEvent.debug_annotations (4); DebugAnnotation.name (10),
                # string_value (6) and uint_value (3).
                field = _number(3, value) if isinstance(value, int) else _blob(6, value)
                event += _blob(4, _blob(10, key) + field)
        payload += packet(_number(8, timestamp - origin) + _blob(11, event))
    return bytes(payload)


def timelines(events, rounds):
    samples = [e for e in events if e["type"] == "sample"]
    diagnostics = [e for e in events if e["type"] == "diagnostic"]
    names = VARIANT_NAMES
    wanted_rounds = {(i, v) for i in range(1,rounds + 1) for v in names}
    if (len(samples) != rounds * 2 or {(e["round"],e["variant"]) for e in samples} != wanted_rounds
            or len(diagnostics) != 2 or {e["variant"] for e in diagnostics} != set(names)):
        raise ValueError("The K3 run ended with missing calls")
    for e in samples + diagnostics:
        if (e["shape"] != [512,256,2048] or e["checked_values"] != 512*256
                or not (0 < e["start_ns"] < e["end_ns"] and e["end_ns"]-e["start_ns"] == e["duration_ns"])):
            raise ValueError("Invalid K3 capture timestamps or shape")

    host = 1
    marked = []
    annotations = {}
    ms = {e["variant"]: f"{e['duration_ns']/1e6:.3f} ms" for e in diagnostics}
    comparison = f"FlagGems b1: {ms['b1']}; RuyiAI K3 Specialized: {ms['our']}"
    # The fixed-width track label remains visible even when slices are too narrow for text.
    tracks = {host: f"b1 {ms['b1']} / RuyiAI {ms['our']} | Marked launches"}
    for e in diagnostics:
        name = names[e["variant"]]
        label = f"{name} | 512×256×2048 | {ms[e['variant']]}"
        marked.append((host, label, e["start_ns"], e["end_ns"]))
        annotations[label] = {
            "measurement": "Synchronous host call in the instrumented diagnostic; not a benchmark sample.",
            "both_marked_calls": comparison,
        }
        workers = e["workers"]
        if len(workers) != (32 if e["variant"] == "b1" else 8):
            raise ValueError(f"Incomplete {name} worker capture")
        vendor = e["variant"] == "b1"
        kind = "callback" if vendor else "worker"
        for index, (cpu, end_cpu, tid, start, end) in enumerate(workers):
            if cpu != end_cpu or not (8 <= cpu <= 15 and e["start_ns"] <= start < end <= e["end_ns"]):
                raise ValueError(f"Invalid CPU identity or interval in {name} {kind} {index}")
            tracks[cpu] = f"K3 A100 | CPU {cpu:02}"
            label = f"{name} | {kind} {index:02}"
            marked.append((cpu, label, start, end))
            annotations[label] = {
                "program_id": index, "cpu_at_entry_and_exit": cpu,
                "measurement": (
                    "One dispatched grid program; start/end recorded around its kernel callback." if vendor else
                    "One worker interval: packs inputs, waits at the grid barrier, computes multiple output microtiles."),
            }
            if tid >= 0:
                annotations[label]["thread_id"] = tid
    first, second = sorted(diagnostics, key=lambda e: e["start_ns"])
    gap_start, gap_end = first["end_ns"], second["start_ns"]
    if gap_start < gap_end:
        gap = f"Between launches | {(gap_end-gap_start)/1e6:.3f} ms"
        marked.append((host, gap, gap_start, gap_end))
        annotations[gap] = {
            "bounds": f"{names[first['variant']]} host call returned → {names[second['variant']]} host call began.",
            "measurement": "Elapsed host time between recorded calls; no sleep is inserted by the harness. "
                           "Output checks, trace handling and output reset are not individually timed. "
                           "This interval is excluded from both launch durations.",
        }
    measured = [(host, f"{names[e['variant']]} | round {e['round']}", e["start_ns"], e["end_ns"])
                for e in samples]
    for slices in (marked, measured):
        ends = defaultdict(int)
        for track, label, start, end in sorted(slices, key=lambda row: row[2]):
            if start < ends[track]:
                raise ValueError(f"Overlapping intervals on the same K3 track at {label}")
            ends[track] = end
    return encode(tracks, marked, annotations=annotations), encode({host:"K3 GEMM | Timed launches"}, measured)
