"""Bounded offline validation of CPU launch evidence; never execute artifact code."""
import hashlib
import json
from pathlib import Path
import re
from statistics import median
import stat
import struct

if __package__:
    from .k3.k3_trace import encode
else:  # Standalone board installation beside record.py.
    from k3_trace import encode

MAX_EVENTS = 10_000
MAX_GRID = 1024
MAX_BLOCKS = 8192
PMU_EVENTS = {"cycles", "instructions", "cache_references", "cache_misses",
              "stalled_frontend", "stalled_backend"}
PMU_STATES = {"counted", "zero", "denied", "unsupported", "not_running", "unavailable"}
WORKER_COLUMNS = ("status", "cycles", "instructions", "enabled_ns", "running_ns")
WORKER_STATES = ("ok", "denied", "unsupported", "not_running", "multiplexed", "unavailable", "invalid")
MAX_FILES = 512
MAX_FILE_BYTES = 16 << 20
MAX_TOTAL_BYTES = 128 << 20
MAX_MANIFEST_BYTES = 8 << 20
SCOPE = "Current Python thread; launcher intervals only; not user script latency"
_ARTIFACT = re.compile(r"artifacts/([a-f0-9]{64})\.(obj|so|isa|ttir|ttsharedir|llir)")
_SHA = re.compile(r"[a-f0-9]{64}")
IR_STAGES = ("ttir", "ttsharedir", "llir")
# Detect POSIX, file URI, drive and UNC names. Leave ordinary IR comments (//) alone.
_PATH = re.compile(r"(?i)(?:file:[/\\]|[a-z]:[/\\]|\\\\(?=[\w.$-])|"
                   r"(?<![\w./])/(?![/*])(?=[\w.$~+-])|(?<!\w)//(?=\w+[/\\]))")
_QUOTED = re.compile(r"\"[^\"\r\n]*\"|'[^'\r\n]*'")


def _path_match(text):
    # LLVM and MLIR can escape individual path separators as hex bytes.
    normalized = re.sub(r"\\(?:2[fF]|5[cC])", "/", text) if "\\" in text else text
    return _PATH.search(normalized)


def redact(text):
    def quoted(match):
        part = match.group()
        return part[0] + "<local>" + part[-1] if _path_match(part) else part
    # A bare pathname can contain spaces. Drop the trailing annotation, not
    # other lines or a quoted location's line and column numbers.
    text = _QUOTED.sub(quoted, text)
    if not _path_match(text):
        return text
    lines = text.split("\n")
    for index, line in enumerate(lines):
        if match := _path_match(line):
            lines[index] = line[:match.start()] + "<local>"
    return "\n".join(lines)


def _rv64_instruction_overlap(data, match):
    # The last byte of an ld at 0x2f0..0x2ff and the first three bytes of
    # csrr rd, vlenb can spell "/s. " or "/s% ". Only discount this exact
    # instruction pattern inside an executable section of a RISC-V object.
    start = match.start() - 3
    if (len(data) < 64 or data[:7] != b"\x7fELF\x02\x01\x01"
            or data[16:20] != b"\x01\x00\xf3\x00" or start < 64 or start % 2
            or len(match.group()) != 4 or start + 8 > len(data)):
        return False
    load, csr = struct.unpack_from("<II", data, start)
    if load & 0xff00707f != 0x2f003003 or csr & 0xfffff07f != 0xc2202073:
        return False
    table, = struct.unpack_from("<Q", data, 40)
    size, count = struct.unpack_from("<HH", data, 58)
    if size != 64 or table < 64 or not 0 < count <= 4096 or table + size * count > len(data):
        return False
    for offset in range(table, table + size * count, size):
        kind, flags, _, pos, length = struct.unpack_from("<IQQQQ", data, offset + 4)
        if kind == 1 and flags & 4 and pos <= start and start + 8 <= pos + length <= len(data):
            return True
    return False


def _binary_paths(data):
    # ASCII paths can sit next to arbitrary instruction bytes. For paths with
    # non-ASCII names require a complete UTF-8 run, not replacement characters.
    for pattern, encoding in ((rb"[\x20-\x7e]{4,}", "ascii"),
                              (rb"(?:[\x20-\x7e]\x00){4,}", "utf-16-le"),
                              (rb"[^\x00-\x1f\x7f]{4,}", "utf-8")):
        for raw in re.finditer(pattern, data):
            value = raw.group()
            if b"/" not in value and b"\\" not in value:
                continue
            if encoding == "utf-8" and value.isascii():
                continue
            try:
                if _path_match(value.decode(encoding)):
                    if encoding == "ascii" and _rv64_instruction_overlap(data, raw):
                        continue
                    return True
            except UnicodeDecodeError:
                continue
    return bool(re.search(rb"[a-zA-Z]\x00:\x00[/\\]\x00", data))


def check_payload(name, data, *, kind=None):
    if name.endswith((".obj", ".so")):
        # Never alter binary contents: their SHA is the execution identity.
        # Fail closed on embedded path strings, including debug metadata.
        if _binary_paths(data):
            raise ValueError("Binary contains a local path; rebuild without embedded paths")
    elif name != "trace.pftrace":
        text = data.decode("utf-8")
        if not text.strip() or "\0" in text or _path_match(text):
            raise ValueError("Invalid or unredacted text artifact")
        if name.endswith(".isa"):
            header = re.search(r"(?m)^([a-f0-9]{64})\.(obj|so):\s+file format", text)
            if header and (header[1] != Path(name).stem or kind and header[2] != kind):
                raise ValueError("Disassembly source identity mismatch")


def trace_bytes(events):
    annotations, slices = {}, []
    tracks = {1: "Triton CPU · diagnostic launches"}
    for n, row in enumerate(events, 1):
        which = "Triton-RISCV" if row["selected"] == "original" else "RuyiAI K3 Specialized"
        if "execution" in row:
            which = "Triton-RISCV → " + ("original" if row["selected"] == "original" else "panel32")
        name = f"{n:03d}  {which}  ·  {row['reason']}"
        annotations[name] = {k: row[k] for k in ("reason", "executed_sha256", "compiled_object_sha256")}
        for key in ("kernel", "dtype", "compile_id", "kernel_source_sha256"):
            if key in row:
                annotations[name][key] = row[key]
        if "shape_mnk" in row:
            annotations[name]["shape_mnk"] = " × ".join(map(str, row["shape_mnk"]))
        annotations[name]["scope"] = "Synchronous launcher, including selection; diagnostic only"
        slices.append((1, name, row["start_ns"], row["end_ns"]))
        if "launcher_build" in row:
            build = row["launcher_build"]
            annotations[name]["launcher_build"] = "g++" if build else "No matching g++ build observed"
            if build:
                child = f"{n:03d}  Launcher build (g++)"
                annotations[child] = {"scope": "Compile and link launcher; included in parent duration",
                                      "compiled_object_sha256": row["compiled_object_sha256"]}
                slices.append((1, child, build["start_ns"], build["end_ns"]))
        if "execution" in row:
            window = row["execution"]
            child = f"{n:03d}  Synchronous native call · {row['selected']}"
            annotations[child] = {"scope": "Native entry to return, including dispatch and synchronization",
                                  "executed_sha256": row["executed_sha256"]}
            slices.append((1, child, window["start_ns"], window["end_ns"]))
            for i, (thread, a, b) in enumerate(row.get("blocks", ())):
                tracks[thread + 2] = f"Triton grid · thread {thread}"
                child = f"{n:03d}  Grid program {i}"
                annotations[child] = {"program_index": i, "thread_index": thread,
                                      "scope": "Instrumented block, includes loads, computation and stores"}
                if "worker_counters" in row:
                    status, cycles, insns, enabled, running = row["worker_counters"][i]
                    annotations[child].update(worker_counter_status=status, enabled_ns=enabled, running_ns=running)
                    if status == "ok":
                        annotations[child].update(user_cycles=cycles, user_instructions=insns,
                                                  counter_scope="Worker user mode, includes clock probes")
                slices.append((thread + 2, child, window["start_ns"] + a, window["start_ns"] + b))
    return encode(tracks, slices, annotations=annotations,
                  category="RuyiAI CPU launch")


def _sha(value, label):
    if not isinstance(value, str) or not _SHA.fullmatch(value):
        raise ValueError(f"Invalid SHA-256 for {label}")
    return value


def checked_stat(path, *, directory=False):
    info = path.lstat()
    if (stat.S_ISLNK(info.st_mode) or getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT
            or not (stat.S_ISDIR(info.st_mode) if directory else stat.S_ISREG(info.st_mode))
            or not directory and info.st_nlink != 1):
        raise ValueError("Unsafe recording path: link or unexpected file type")
    return info


def read_bounded(path, limit=MAX_FILE_BYTES):
    size = checked_stat(path).st_size
    if not 0 < size <= limit:
        raise ValueError("Empty or oversized recording file")
    with path.open("rb") as stream:
        data = stream.read(size + 1)
    if len(data) != size:
        raise ValueError("Recording file changed during validation")
    return data


def _validate_environment(env):
    allowed = {"machine", "triton", "torch", "python", "board", "driver_sha256",
               "compiler_sha256", "adapter_sha256", "affinity", "omp_num_threads", "pmu_probe"}
    if not isinstance(env, dict) or env.keys() - allowed:
        raise ValueError("Invalid recorded environment")
    if "pmu_probe" in env:
        result = env["pmu_probe"]
        if (not isinstance(result, dict) or result.keys() != PMU_EVENTS
                or any(type(v) is not str or v not in PMU_STATES for v in result.values())):
            raise ValueError("Invalid PMU capability probe")
    for key in ("machine", "triton", "torch", "python", "board"):
        if key in ("board", "python") and key not in env:
            continue
        value = env.get(key)
        if not isinstance(value, str) or not re.fullmatch(r"[\w][\w. +()-]{0,127}", value):
            raise ValueError(f"Missing or invalid {key}")
    _sha(env.get("driver_sha256"), "driver")
    for field in ("compiler_sha256", "adapter_sha256"):
        if field in env:
            _sha(env[field], field)
    if "affinity" in env:
        cpus = env["affinity"]
        if (not isinstance(cpus, list) or not 1 <= len(cpus) <= 4096
                or any(type(cpu) is not int or not 0 <= cpu < 65536 for cpu in cpus)
                or cpus != sorted(set(cpus))):
            raise ValueError("Invalid recorded CPU affinity")
    omp = env.get("omp_num_threads")
    if omp is not None and (not isinstance(omp, str) or not re.fullmatch(r"[1-9][0-9]{0,4}", omp)):
        raise ValueError("Invalid OMP_NUM_THREADS")


def validate_blocks(event, blocks):
    """Rows follow the driver's x/y/z loop order. Times relative to native entry."""
    grid = event["grid"]
    if (event["selected"] != "original" or "execution" not in event
            or not isinstance(blocks, list) or not 1 <= len(blocks) <= MAX_GRID
            or len(blocks) != grid[0] * grid[1] * grid[2]):
        raise ValueError("Incomplete original kernel grid")
    window = event["execution"]
    span = window["end_ns"] - window["start_ns"]
    last = {}
    for block in blocks:
        if (not isinstance(block, list) or len(block) != 3 or
                any(type(v) is not int for v in block)):
            raise ValueError("Invalid grid program fields")
    for thread, a, b in sorted(blocks):
        if (not 0 <= thread < (event["threads"] or 65536)
                or not last.get(thread, 0) <= a < b <= span):
            raise ValueError("Invalid grid program interval")
        last[thread] = b


def validate_worker_counters(event, rows):
    """One group per block in grid order, never scale partial readings."""
    if not isinstance(rows, list) or not event.get("blocks") or len(rows) != len(event["blocks"]):
        raise ValueError("Missing worker counter rows")
    window = event["execution"]
    span = window["end_ns"] - window["start_ns"]
    for row in rows:
        if (not isinstance(row, list) or len(row) != len(WORKER_COLUMNS) or row[0] not in WORKER_STATES
                or any(type(v) is not int or not 0 <= v < 2**53 for v in row[1:])):
            raise ValueError("Invalid worker counter fields")
        state, cycles, instructions, enabled, running = row
        if state == "ok":
            valid = 0 < running == enabled
        else:
            valid = (cycles == instructions == 0 and
                     (0 < running < enabled if state == "multiplexed" else
                      running == 0 if state == "not_running" else running == enabled == 0))
        if not valid or enabled > span:
            raise ValueError("Inconsistent worker counter group")


def worker_summary(rows):
    """Never present partial counts as a launch total or a time breakdown."""
    states = {}
    for state, cycles, instructions, *_ in rows:
        key = "zero" if state == "ok" and not (cycles and instructions) else state
        states[key] = states.get(key, 0) + 1
    result = {"block_status_counts": states}
    if states.get("ok") == len(rows):
        result.update(user_cycles=sum(r[1] for r in rows), user_instructions=sum(r[2] for r in rows))
    return result


def _validate_events(events):
    if not isinstance(events, list) or not 1 <= len(events) <= MAX_EVENTS:
        raise ValueError("Invalid number of CPU launches")
    binaries = {}
    compilations = {}
    previous_end = 0
    remaining = MAX_BLOCKS
    for n, event in enumerate(events, 1):
        optional = {"kernel", "shape_mnk", "dtype", "compile_id", "launcher_build", "execution",
                    "kernel_source_sha256", "blocks", "block_status", "worker_counters"}
        if not isinstance(event, dict) or (event.keys() - optional) != {
            "start_ns", "end_ns", "selected", "reason", "grid", "threads",
            "compiled_object_sha256", "executed_sha256",
        }:
            raise ValueError(f"Invalid launch {n}")
        if "kernel" in event and (type(event["kernel"]) is not str
                or not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]{0,159}", event["kernel"])):
            raise ValueError(f"Invalid kernel name for launch {n}")
        if "kernel_source_sha256" in event:
            _sha(event["kernel_source_sha256"], "kernel source")
            if "kernel" not in event:
                raise ValueError(f"Missing kernel name for launch {n}")
        if "shape_mnk" in event:
            shape = event["shape_mnk"]
            if (event.get("kernel") != "matmul_kernel_aligned" or not isinstance(shape, list)
                    or len(shape) != 3 or any(type(x) is not int or not 0 < x < 2**31 for x in shape)):
                raise ValueError(f"Invalid matrix dimensions for launch {n}")
        if "dtype" in event and ("shape_mnk" not in event
                or event["dtype"] not in ("float16","float32","bfloat16")):
            raise ValueError(f"Invalid data type for launch {n}")
        start, end = event["start_ns"], event["end_ns"]
        if type(start) is not int or type(end) is not int or not previous_end <= start < end < 2**63:
            raise ValueError(f"Invalid or overlapping interval for launch {n}")
        previous_end = end
        grid, threads = event["grid"], event["threads"]
        if (not isinstance(grid, list) or len(grid) != 3
                or any(type(x) is not int or not 1 <= x < 2**31 for x in grid)
                or type(threads) is not int or not 0 <= threads <= 65535):
            raise ValueError(f"Invalid grid or thread count for launch {n}")
        selected, reason = event["selected"], event["reason"]
        build = event.get("launcher_build")
        if build is not None and (selected != "original" or not isinstance(build, dict)
                or build.keys() != {"start_ns", "end_ns"} or any(type(v) is not int for v in build.values())
                or not start < build["start_ns"] < build["end_ns"] < end):
            raise ValueError(f"Invalid launcher build interval for launch {n}")
        if "execution" in event:
            window = event["execution"]
            if (not isinstance(window, dict) or window.keys() != {"start_ns", "end_ns"}
                    or any(type(v) is not int for v in window.values())
                    or not start < window["start_ns"] < window["end_ns"] < end
                    or build and build["end_ns"] > window["start_ns"]):
                raise ValueError(f"Invalid execution interval for launch {n}")
        if "block_status" in event and ("blocks" in event or event["block_status"] not in
                                         ("budget", "invalid", "grid_limit", "unavailable")):
            raise ValueError("Invalid block recording status")
        if "blocks" in event:
            validate_blocks(event, event["blocks"])
            remaining -= len(event["blocks"])
            if remaining < 0:
                raise ValueError("Too many grid programs")
        if "worker_counters" in event:
            validate_worker_counters(event, event["worker_counters"])
        compiled = _sha(event["compiled_object_sha256"], "compiled object")
        if "compile_id" in event:
            key = _sha(event["compile_id"], "Triton compilation")
            identity = (compiled, event.get("kernel"), event.get("kernel_source_sha256"))
            if compilations.setdefault(key, identity) != identity:
                raise ValueError(f"Conflicting compilation identity for launch {n}")
        executed = _sha(event["executed_sha256"], "executed binary")
        if selected not in ("original", "panel32") or (selected == "original") != (compiled == executed):
            raise ValueError(f"Inconsistent execution identity for launch {n}")
        if (not isinstance(reason, str) or not re.fullmatch(r"[a-z][a-z0-9_]{0,63}", reason)
                or (selected == "panel32") != (reason == "eligible")):
            raise ValueError(f"Inconsistent selection reason for launch {n}")
        for key, kind in ((compiled, "obj"), (executed, "obj" if selected == "original" else "so")):
            if binaries.setdefault(key, kind) != kind:
                raise ValueError(f"Conflicting binary identity for launch {n}")
    if compilations.keys() & binaries.keys():
        raise ValueError("Compilation ID conflicts with a binary identity")
    return binaries


def _unique(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("Duplicate key in run.json")
        result[key] = value
    return result


def _verify_files(root, files, binaries, events):
    if not isinstance(files, dict) or "trace.pftrace" not in files or len(files) > MAX_FILES:
        raise ValueError("Invalid file count or missing trace.pftrace")
    ir_keys = {e.get("compile_id", e["compiled_object_sha256"]) for e in events}
    for name, expected in files.items():
        _sha(expected, "file")
        if name == "trace.pftrace":
            continue
        path = _ARTIFACT.fullmatch(name)
        if not path:
            raise ValueError("Unsafe recording path: unsupported name or leaves the recording directory")
        key, ext = path.groups()
        kind = binaries.get(key)
        if ext in IR_STAGES:
            if key not in ir_keys:
                raise ValueError("Unrelated recording artifact")
        elif not kind or ext not in (kind, "isa"):
            raise ValueError("Unrelated recording artifact")
        if ext in ("obj", "so") and key != expected:
            raise ValueError("Binary filename does not match its SHA-256")
    for n, event in enumerate(events, 1):
        key = event["executed_sha256"]
        if f"artifacts/{key}.{binaries[key]}" not in files:
            raise ValueError(f"Missing executed .{binaries[key]} for launch {n}")
        if f"artifacts/{event['compiled_object_sha256']}.obj" not in files:
            raise ValueError(f"Missing compiled .obj for launch {n}")
        if "compile_id" in event and not any(
                f"artifacts/{event['compile_id']}.{ext}" in files for ext in IR_STAGES):
            raise ValueError(f"Missing compiler IR for launch {n}")
    for entry in root.iterdir():
        if entry.name not in {"run.json", "artifacts", "trace.pftrace"}:
            raise ValueError("Unexpected file or directory in recording")
    checked_stat(root / "artifacts", directory=True)
    for entry in (root / "artifacts").iterdir():
        if f"artifacts/{entry.name}" not in files:
            raise ValueError("Unlisted recording artifact")
    remaining = MAX_TOTAL_BYTES
    for name, expected in files.items():
        data = read_bounded(root / name, min(remaining, MAX_FILE_BYTES))
        remaining -= len(data)
        if hashlib.sha256(data).hexdigest() != expected:
            raise ValueError(f"SHA-256 mismatch: {name}")
        check_payload(name, data, kind=binaries.get(Path(name).stem))
    if hashlib.sha256(trace_bytes(events)).hexdigest() != files["trace.pftrace"]:
        raise ValueError("Perfetto frames do not match the recorded launches")


def validated_run(directory):
    """Return the v1 document only after validating its entire diagnostic recording."""
    root = Path(directory).absolute()
    try:
        checked_stat(root, directory=True)
        run = json.loads(read_bounded(root / "run.json", MAX_MANIFEST_BYTES), object_pairs_hook=_unique)
        if not isinstance(run, dict) or run.get("schema") != "ruyi.cpu.launch.v1":
            raise ValueError("Expected a ruyi.cpu.launch.v1 recording")
        if (run.get("mode") != "diagnostic" or run.get("scope", SCOPE) != SCOPE
                or run.keys() - {"schema", "mode", "scope", "script_sha256", "environment", "files", "events",
                                 "binding"}):
            raise ValueError("Invalid recording mode, scope or metadata")
        _sha(run.get("script_sha256"), "script")
        env = run.get("environment")
        _validate_environment(env)
        if "binding" in run:
            binding = run["binding"]
            keys = {"driver_sha256", "compiler_sha256", "adapter_sha256"}
            if (not isinstance(binding, dict) or binding.keys() != keys | {"command_hmac", "runtime_sha256"}
                    or any(binding[k] != env.get(k) for k in keys)):
                raise ValueError("Recording binding does not match the backend")
            for k, value in binding.items():
                _sha(value, k)
        binaries = _validate_events(run.get("events"))
        if "so" in binaries.values() and (env["machine"] != "riscv64"
                or not env.get("board", "SpacemiT K3").startswith("SpacemiT K3")):
            raise ValueError("Specialized launch does not match the recorded platform")
        _verify_files(root, run.get("files"), binaries, run["events"])
        return run
    except (OSError, RecursionError, UnicodeError) as err:
        raise ValueError("Invalid or inaccessible recording files") from err


def _configuration(row, number):
    # One symbol can have several compilations or routes. Missing runtime tensors
    # mean even matching configurations do not establish input equality.
    if not (row.get("kernel") or row.get("compile_id")):
        return (number,)
    return (row.get("kernel"), row.get("compile_id"), row.get("kernel_source_sha256"), row["compiled_object_sha256"],
            row["executed_sha256"], row["selected"], tuple(row["grid"]), row["threads"],
            tuple(row.get("shape_mnk", ())), row.get("dtype"), row["reason"],
            "worker_counters" in row, "blocks" in row, row.get("block_status"))


def launch_diagnosis(events):
    """Analyze validated, non-overlapping host launches. IDs match Perfetto (one-based)."""
    elapsed = [row["end_ns"] - row["start_ns"] for row in events]
    known = all("launcher_build" in row for row in events)
    # Missing monitoring on even one row makes a build-adjusted ranking unfair.
    builds = [b["end_ns"] - b["start_ns"] if known and (b := row.get("launcher_build"))
              else 0 for row in events]
    native = all("execution" in row for row in events)
    costs = ([row["execution"]["end_ns"] - row["execution"]["start_ns"] for row in events]
             if native else [t - b for t, b in zip(elapsed, builds)])
    groups = {}
    for i, row in enumerate(events):
        groups.setdefault(_configuration(row, i), []).append(i)
    ranked = []
    for ids in groups.values():
        first = ids[0]
        row = events[first]
        later = [i for i in ids[1:] if not builds[i]] if known else []
        mid = median(elapsed[i] for i in later) if later else None
        native_mid = median(costs[i] for i in later) if native and later else None
        # A median can lie between observations. Link to a real launch, never
        # a synthetic interval, resolving ties by the original recording order.
        pick = (min(later, key=lambda i: abs(costs[i] - (native_mid if native else mid))) if later else
                max(ids, key=costs.__getitem__))
        ranked.append({
            "config": {k: v for k, v in row.items() if k not in (
                "start_ns", "end_ns", "launcher_build", "execution", "blocks", "block_status", "worker_counters")},
            "launches": [i+1 for i in ids],
            "rank_ns": sum(costs[i] for i in ids),
            "first_ns": elapsed[first], "first_build_ns": builds[first] if known else None,
            "later_build_count": sum(bool(builds[i]) for i in ids[1:]) if known else None,
            "later_no_build_count": len(later) if known else None,
            "later_no_build_median_ns": mid,
            "later_execution_median_ns": native_mid,
            "representative": pick+1, "representative_total_ns": elapsed[pick],
        })
    ranked.sort(key=lambda g: -g["rank_ns"])
    longest = max(range(len(events)), key=elapsed.__getitem__)
    return {
        "schema": "ruyi.cpu.diagnosis.v1", "scope": "diagnostic_host_launches",
        "launch_count": len(events), "total_ns": sum(elapsed),
        "longest": longest+1, "longest_ns": elapsed[longest],
        "build_ns": sum(builds) if known else None,
        "rank_by": "native_execution" if native else "host_minus_observed_build" if known else "host_inclusive",
        "execution_ns": sum(costs) if native else None,
        "groups": ranked,
    }


def _findings(events, result):
    total, longest, cost = result["total_ns"], result["longest_ns"], result["build_ns"]
    lines = [f"Longest launch: {result['longest']:03d} | {longest/1e6:.3f} ms | "
             f"{longest/total:.1%} of summed launch time ({total/1e6:.3f} ms)"]
    if cost is None:
        lines.append("Build timing unavailable." + ("" if result["execution_ns"] is not None else " Ranking includes any build time."))
    elif not cost:
        lines.append("No g++ launcher build observed.")
    else:
        built = [(i, b["end_ns"]-b["start_ns"]) for i, row in enumerate(events)
                 if (b := row["launcher_build"])]
        lines.append(f"Launcher build (g++): {cost/1e6:.3f} ms in {len(built)} {'launch' if len(built)==1 else 'launches'} "
                     f"({cost/total:.1%} of summed launch time, already included).")
        rest = [row["end_ns"] - row["start_ns"] for row in events]
        for i, duration in built:
            rest[i] -= duration
        for i, duration in sorted(built, key=lambda item: -item[1])[:3]:
            lines.append(f"  {i+1:03d}   {(rest[i]+duration)/1e6:.3f} ms = {duration/1e6:.3f} ms build + {rest[i]/1e6:.3f} ms other")
        largest = max(range(len(events)), key=rest.__getitem__)
        lines.append(f"Largest remainder: {largest+1:03d} | {rest[largest]/1e6:.3f} ms, including any loading and dispatch.")
    groups = result["groups"]
    basis = "including possible builds" if cost is None else "excluding observed builds"
    if result["execution_ns"] is not None:
        lines.append(f"Cumulative synchronous native calls by configuration (top {min(3,len(groups))} of {len(groups)})")
    else:
        lines.append(f"Cumulative host time by configuration ({basis}; top {min(3,len(groups))} of {len(groups)})")
    for g in groups[:3]:
        row = g["config"]
        shape = "x".join(map(str, row.get("shape_mnk", [])))
        name = " ".join(filter(None, (row.get("kernel", "unknown"), shape, row.get("dtype"), row["selected"])))
        mid = g["later_no_build_median_ns"]
        later = "unknown" if cost is None else "none"
        if mid is not None:
            later = f"{mid/1e6:.3f} ms median (n={g['later_no_build_count']})"
        build = f" incl. {g['first_build_ns']/1e6:.3f} ms build" if g["first_build_ns"] else ""
        lines.append(f"  {g['rank_ns']/1e6:.3f} ms | {len(g['launches'])}x {name} | inspect {g['representative']:03d}")
        lines.append(f"    First {g['launches'][0]:03d}: {g['first_ns']/1e6:.3f} ms{build} | later without observed build: {later}")
        if g["later_execution_median_ns"] is not None:
            lines.append(f"    Later native execution: {g['later_execution_median_ns']/1e6:.3f} ms median")
    top = groups[0]
    if cost is None:
        action = "Record again with build monitoring and repeated inputs in one process."
    elif top["later_build_count"]:
        action = f"Check {top['later_build_count']} later build(s) in this configuration before comparing execution."
    elif not top["later_no_build_count"]:
        action = "Repeat the same input in one process and check the outputs before comparing."
    elif top["config"]["reason"] == "shape":
        action = ("Shape mismatch: Triton ran the original kernel. Test a candidate at the same dimensions "
                  "and precision, verify outputs, then time both paths without tracing.")
    else:
        action = (f"Compare launches {top['launches'][0]:03d} and {top['representative']:03d} in Perfetto. "
                  "Verify inputs and outputs; time internal stages separately to explain the difference.")
    lines.extend(["Host time includes dispatch, not gaps. Matching configurations do not prove identical inputs.",
                  "Next: " + action])
    return lines


def review(directory, *, summary=False, as_json=False):
    """Validate the recording as a unit before displaying any launch timings."""
    run = validated_run(directory)
    root = Path(directory).resolve()
    env, events, files, mode = run["environment"], run["events"], run["files"], run["mode"]
    result = launch_diagnosis(events)
    if "pmu_probe" in env:
        result["pmu_probe"] = env["pmu_probe"]
    if any("blocks" in row or "block_status" in row for row in events):
        result["grid"] = [{"launch": n, "blocks": len(row.get("blocks", ())),
                           "threads": len({b[0] for b in row.get("blocks", ())}),
                           "longest_block_ns": max((b-a for _, a, b in row.get("blocks", ())), default=None),
                           "status": row.get("block_status", "recorded"),
                           **({"worker_counters": worker_summary(row["worker_counters"])}
                              if "worker_counters" in row else {})}
                          for n, row in enumerate(events, 1) if "blocks" in row or "block_status" in row]
    if as_json:
        return json.dumps(result, indent=2)
    lines = [
        *_findings(events, result),
        f"Perfetto > Open trace file: {root / 'trace.pftrace'}",
    ]
    routed = sum(e["selected"] == "panel32" for e in events)
    if "pmu_probe" in env:
        lines.append("PMU probe (post-run, calling thread only): "
                     + ", ".join(f"{k}={v}" for k, v in sorted(env["pmu_probe"].items())))
    title = f"CPU program | {mode} | {len(events) - routed} original | {routed} panel32"
    if summary:
        return "\n".join([title, *lines])
    lines.extend([
        "",
        f"Machine: {env['machine']} | Triton {env['triton']} | PyTorch {env['torch']}",
        f"Script SHA-256: {run['script_sha256']}",
        f"Driver SHA-256: {env['driver_sha256']}",
        "Diagnostic host intervals include dispatch. Do not use them as benchmark samples.",
        "", "Launch   Host time    Executed   Grid          Threads   Selection reason",
    ])
    binaries = {}
    for number, event in enumerate(events, 1):
        start, end = event["start_ns"], event["end_ns"]
        grid, threads = event["grid"], event["threads"]
        selected = event["selected"]
        compiled, executed = event["compiled_object_sha256"], event["executed_sha256"]
        suffix = "obj" if selected == "original" else "so"
        binaries[compiled] = "obj"
        binaries[executed] = suffix
        elapsed = (end - start) / 1_000_000
        dimensions = "x".join(map(str, grid))
        lines.append(f"{number:>6}   {elapsed:>8.3f} ms  {selected:<10} {dimensions:<13} {threads or 'auto':>7}   {event['reason']}")
        if "kernel" in event:
            spec = " x ".join(map(str, event.get("shape_mnk", [])))
            desc = f" | M x N x K: {spec} {event.get('dtype','')}" if spec else ""
            lines.append(f"         {event['kernel']}{desc}")
        lines.append(f"         Executed {executed[:12]} | Compiled {compiled[:12]} | {end-start:,} ns")
        if window := event.get("execution"):
            lines.append(f"         Synchronous native call: {(window['end_ns']-window['start_ns'])/1e6:.3f} ms")
        if blocks := event.get("blocks"):
            lines.append(f"         {len(blocks)} instrumented grid programs on {len({b[0] for b in blocks})} "
                         "thread indices. Load and compute not separately timed.")
            if "worker_counters" in event:
                stats = worker_summary(event["worker_counters"])
                lines.append(f"         Worker group status by block: {stats['block_status_counts']}")
                if "user_cycles" in stats:
                    lines.append(f"         User counts across workers including probes: "
                                 f"{stats['user_cycles']:,} cycles, {stats['user_instructions']:,} instructions")
        elif "block_status" in event:
            lines.append(f"         Grid programs not recorded: {event['block_status']}")
        if "compile_id" in event:
            lines.append(f"         IR: artifacts/{event['compile_id']}")

    lines.extend(("", f"Artifacts | {len(files)} files verified against run.json"))
    for identity, suffix in binaries.items():
        stem = f"artifacts/{identity}"
        kinds = (suffix, "isa")
        if any("compile_id" not in e and e["compiled_object_sha256"] == identity for e in events):
            kinds = ("obj", *IR_STAGES, "isa")
        found = [kind for kind in kinds if f"{stem}.{kind}" in files]
        missing = [kind for kind in kinds if kind not in found]
        lines.append(f"  {stem} | {', '.join(found) or 'no files'}"
                     + (f" | not captured: {', '.join(missing)}" if missing else ""))
    for key in dict.fromkeys(e["compile_id"] for e in events if "compile_id" in e):
        found = [kind for kind in IR_STAGES if f"artifacts/{key}.{kind}" in files]
        lines.append(f"  artifacts/{key} | {', '.join(found)}")
    return "\n".join([title, *lines])
