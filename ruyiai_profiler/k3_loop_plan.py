"""Static eligibility for a fresh loop experiment. Never run recorded binaries."""

from functools import lru_cache
from hashlib import sha256
from pathlib import Path
from typing import Optional

from .k3_loop_ir import instrument
from .k3_loop_native import identity, _geometry
from .k3_loop_report import phase_count
from .k3_review import read_bounded, validated_run


def _verified(root, files, name):
    """Recheck the bytes before use, even if the recording changed after validation."""
    try:
        data = read_bounded(root / name)
    except OSError as exc:
        raise ValueError(f"Cannot read recording artifact: {name}") from exc
    if sha256(data).hexdigest() != files[name]:
        raise ValueError(f"SHA-256 mismatch: {name}")
    return data


def plan(directory: Path, launch: Optional[int] = None) -> dict:
    """Describe eligible sites for each 1-based launch in a diagnostic directory.

    Eligibility binds the declared artifacts to a recorded launch. It cannot
    establish the original tensor contents or whether recompilation reproduces
    the same object. Neither times nor transformed LLVM are returned.
    """
    root = Path(directory).absolute()
    run = validated_run(root)
    return _from_verified(root, run, launch)


def _from_verified(root, run, launch=None):
    """For ProgramReplay, which already validated the manifest and the trace."""
    events, files, env = run["events"], run["files"], run["environment"]
    if launch is not None and (type(launch) is not int or not 1 <= launch <= len(events)):
        raise ValueError(f"调用编号须在 1 到 {len(events)} 之间")

    @lru_cache(maxsize=None)
    def inspect(llir, obj):
        # Keep only the small geometry or rejection reason for repeated launches.
        _verified(root, files, obj)
        data = _verified(root, files, llir)
        try:
            _, geometry = instrument(data.decode("utf-8"))
        except ValueError:
            return None, "LLVM IR 不符合已核对的 float16 矩乘结构。"
        return geometry, None

    def describe(n, event):
        obj = event["compiled_object_sha256"]
        key = event.get("compile_id", obj)
        llir = f"artifacts/{key}.llir"
        row = dict(launch=n, measured=False, eligible=False, kernel=event.get("kernel"),
                   dtype=event.get("dtype"), shape_mnk=event.get("shape_mnk"), grid=event["grid"],
                   threads=event["threads"], selected=event["selected"], compile_id=event.get("compile_id"),
                   compiled_object_sha256=obj, executed_sha256=event["executed_sha256"],
                   llir_sha256=files.get(llir), tile_mnk=None, k_steps=None, sites={})

        def reject(reason, detail):
            return dict(row, reason=reason, detail=detail)

        if event["selected"] != "original" or event["executed_sha256"] != obj:
            return reject("not_original", "本次执行的是替代实现，原始 LLVM IR 不能代表所执行的代码。")
        if env["machine"] != "riscv64" or ("board" in env and not env["board"].startswith("SpacemiT K3")):
            return reject("platform", "记录的平台与 K3 RISC-V 复测环境不符。")
        if event.get("kernel") != "matmul_kernel_aligned" or event.get("dtype") != "float16":
            return reject("kernel_or_dtype", "仅支持明确标注 float16 的 matmul_kernel_aligned。")
        if not event.get("shape_mnk"):
            return reject("missing_shape", "缺少矩阵尺寸，无法核对分块。")
        if llir not in files:
            return reject("missing_llir", "本次编译未归档 LLVM IR。")
        geometry, error = inspect(llir, f"artifacts/{obj}.obj")
        if error:
            return reject("unsupported_ir", error)
        if row["shape_mnk"] != geometry["shape_mnk"]:
            return reject("shape_mismatch", f"记录的 M、N、K 与 LLVM IR 推导的 {geometry['shape_mnk']} 不符。")
        m, ncols, _ = geometry["shape_mnk"]
        bm, bn, _ = geometry["tile_mnk"]
        expected_grid = [(m // bm) * (ncols // bn), 1, 1]
        if row["grid"] != expected_grid:
            return reject("grid_mismatch", f"记录的启动网格与 LLVM IR 推导的 {expected_grid} 不符。")
        if not 1 <= event["threads"] <= 64:
            return reject("threads", "需要明确记录 1 至 64 个线程。")
        try:
            _geometry(geometry, event["threads"], 1, 2)
        except ValueError:
            return reject("size_limit", "矩阵范围或采集区间数超出复测上限。")
        budget = 100_000 // (expected_grid[0] * phase_count(geometry["k_steps"], len(geometry["sites"]) == 4))
        row["rounds"] = min(48, (budget - 1) // 2 * 2)
        row["warmups"] = min(4, budget - row["rounds"])
        if "script_sha256" in run:
            row["expect"] = identity(n, run["script_sha256"], event["threads"], files[llir], obj)
        row.update(geometry, eligible=True, reason="eligible",
                   detail="原始 LLVM IR 的分块、尺寸和网格已核对，可另行复测。")
        return row

    rows = [describe(n, e) for n, e in enumerate(events, 1) if launch is None or launch == n]
    return dict(schema="ruyi.cpu.loop_plan.v1", measured=False, trace_sha256=files["trace.pftrace"],
                compiler_sha256=env.get("compiler_sha256"),
                script_sha256=run.get("script_sha256"),
                launch_count=len(rows), eligible_count=sum(r["eligible"] for r in rows), launches=rows)
