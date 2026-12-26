"""One local CPU input, two synchronous callables. Replay needs only Python."""

from hashlib import sha256
import json
import math
import os
import platform
import re
from statistics import median
import sys
from time import perf_counter_ns


SCHEMA = "ruyiai.retest.v1"
_FLOAT = {"float16", "bfloat16", "float32", "float64", "complex64", "complex128"}
_DTYPES = _FLOAT | {"bool", "uint8", "int8", "int16", "int32", "int64"}
_THREAD_ENV = ("triton_riscv_openmp_threads", "omp_num_threads")
_HEADER = {"schema", "device", "clock", "system", "machine", "torch", "threads", "interop_threads", *_THREAD_ENV,
           "inputs", "reference", "names", "warmups", "rounds", "rtol", "atol"}
_CALL = {"round", "arm", "start_ns", "end_ns", "checked", "mismatches", "output_sha256",
         "context_sha256"}


def _require(ok, message):
    if not ok:
        raise ValueError(message)


def _integer(x, lo=0, hi=2**63 - 1):
    return type(x) is int and lo <= x <= hi


def _label(text):
    return isinstance(text, str) and 0 < len(text) <= 96 and text == text.strip() and text.isprintable()


def _options(names, rounds, warmups, rtol, atol):
    _require(isinstance(names, list) and len(names) == 2 and all(map(_label, names))
             and names[0] != names[1], "请提供两个不同的版本标识")
    _require(_integer(rounds, 2, 4096) and rounds % 2 == 0, "计时轮数须为 2–4096 的偶数")
    _require(_integer(warmups, 1, 256), "每版预热次数须为 1–256")
    for value in (rtol, atol):
        _require(type(value) in (float, int) and 0 <= value <= sys.float_info.max,
                 "容差须为有限的非负数")


def _digest(text):
    return isinstance(text, str) and re.fullmatch("[0-9a-f]{64}", text)


def _descriptor(meta):
    _require(isinstance(meta, dict) and meta.keys() == {"dtype", "shape", "stride", "offset", "sha256"},
             "张量描述不完整")
    shape, stride = meta["shape"], meta["stride"]
    _require(isinstance(meta["dtype"], str) and meta["dtype"] in _DTYPES and _digest(meta["sha256"]),
             "张量精度或摘要无效")
    _require(isinstance(shape, list) and isinstance(stride, list) and len(shape) == len(stride) <= 64
             and all(_integer(d, 1) for d in shape) and all(_integer(s) for s in stride)
             and _integer(meta["offset"]) and _integer(math.prod(shape), 1)
             and _integer(meta["offset"] + sum((d-1)*s for d, s in zip(shape, stride))),
             "张量尺寸或步长无效")
    return math.prod(shape)


def _context(sample):
    """Bind each call to this file's input, reference, versions and settings."""
    header = {k: sample[k] for k in _HEADER}
    return sha256(json.dumps(header, sort_keys=True, allow_nan=False).encode()).hexdigest()


def _thread_env():
    _require(not any(os.getenv("RUYI_CAPTURE_" + k) == "1"
                     for k in ("BLOCKS", "COUNTERS", "EXECUTION", "BUILDS")),
             "请在关闭 RUYI_CAPTURE 诊断采集的独立进程中复测")
    return {key: os.getenv(key.upper()) for key in _THREAD_ENV}


def _check_env(env):
    for key in _THREAD_ENV:
        value = env[key]
        _require(value is None or (key == "triton_riscv_openmp_threads" and value == "0")
                 or (isinstance(value, str) and re.fullmatch(r"[1-9][0-9]{0,4}", value)
                     and int(value) <= 65535), f"{key.upper()} 线程设置无效")


def thread_settings(sample):
    triton = sample["triton_riscv_openmp_threads"]
    triton = "0（运行时默认）" if triton == "0" else triton or "未设置"
    return (f'PyTorch 算子内 {sample["threads"]}，算子间 {sample["interop_threads"]}　·　'
            f'Triton 线程 {triton}　·　OMP_NUM_THREADS {sample["omp_num_threads"] or "未设置"}')


def _validate_header(sample):
    _require(isinstance(sample, dict) and sample.keys() == _HEADER | {"warmup", "timed"}
             and sample["schema"] == SCHEMA and sample["clock"] == "perf_counter_ns"
             and sample["device"] == "cpu", "复测文件格式无效")
    _options(sample["names"], sample["rounds"], sample["warmups"], sample["rtol"], sample["atol"])
    _check_env(sample)
    _require(all(_label(sample[k]) for k in ("system", "machine", "torch"))
             and all(_integer(sample[k], 1, 65535) for k in ("threads", "interop_threads")),
             "运行环境或线程配置无效")
    _require(isinstance(sample["inputs"], list) and 1 <= len(sample["inputs"]) <= 128,
             "请提供 1–128 个输入张量")
    for meta in sample["inputs"]:
        _descriptor(meta)
    checked = _descriptor(sample["reference"])
    _require(sample["reference"]["dtype"] in _FLOAT or not (sample["rtol"] or sample["atol"]),
             "整数和布尔输出必须精确比较")
    return checked


def _order(i):
    return "AB" if i % 2 == 0 else "BA"


def summary(sample):
    """Recompute from the raw calls. Never load a callable or trust a saved gain."""
    checked = _validate_header(sample)
    context = _context(sample)
    previous = 0
    pairs = []
    for group, count in (("warmup", sample["warmups"]), ("timed", sample["rounds"])):
        rows = sample[group]
        _require(isinstance(rows, list) and len(rows) == 2*count, "复测记录缺失或重复")
        for i in range(count):
            times = {}
            for pos, arm in enumerate(_order(i)):
                row = rows[2*i + pos]
                _require(isinstance(row, dict) and row.keys() == _CALL
                         and _integer(row["round"], i+1, i+1) and row["arm"] == arm
                         and row["context_sha256"] == context, "轮次、AB/BA 顺序或输入配置不一致")
                start, end = row["start_ns"], row["end_ns"]
                _require(_integer(start) and _integer(end) and previous <= start < end,
                         "调用计时无效或重叠")
                previous = end
                _require(_integer(row["checked"], checked, checked) and _integer(row["mismatches"], 0, 0)
                         and _digest(row["output_sha256"]), "缺少全量输出校验或结果不符")
                if not (sample["rtol"] or sample["atol"]):
                    _require(row["output_sha256"] == sample["reference"]["sha256"], "输出摘要不符")
                times[arm] = end - start
            if group == "timed":
                pairs.append((times["A"], times["B"]))
    changes = [100*(b-a)/a for a, b in pairs]
    return dict(rounds=len(pairs), names=tuple(sample["names"]), checked=checked,
                medians=tuple(map(median, zip(*pairs))), change_pct=median(changes),
                wins=sum(b < a for a, b in pairs), ties=sum(a == b for a, b in pairs),
                by_order={order: median(changes[i::2]) for i, order in enumerate(("AB", "BA"))},
                pairs=pairs)


def report(sample):
    data = summary(sample)
    a, b = data["names"]
    ma, mb = data["medians"]
    return (f"CPU 同输入复测 · {data['rounds']} 轮 · 每次校验 {data['checked']:,} 个输出\n"
            f"{thread_settings(sample)}\n"
            f"完整调用中位耗时 A {a} {ma/1e3:.3f} μs，B {b} {mb/1e3:.3f} μs\n"
            f"同轮 B/A − 1 中位数 {data['change_pct']:+.2f}%，B 更快 {data['wins']}/{data['rounds']} 轮，"
            f"平局 {data['ties']} 轮\n"
            f"先 A 后 B {data['by_order']['AB']:+.2f}%，先 B 后 A {data['by_order']['BA']:+.2f}%\n"
            "预热和校验不计入统计。版本为调用方标识，未验证机器代码或内部阶段耗时。")


def _tensor(torch, t):
    _require(isinstance(t, torch.Tensor) and t.device.type == "cpu" and t.layout == torch.strided
             and not t.is_nested and t.numel() > 0 and str(t.dtype).removeprefix("torch.") in _DTYPES,
             "需要受支持的非空 CPU 张量")
    # Even a contiguous one-element slice can have a final stride greater than one.
    flat = t.detach().resolve_conj().resolve_neg().contiguous().reshape(-1)
    value = flat.unsqueeze(-1).view(torch.uint8)
    try:
        data = value.numpy()
    except (ImportError, RuntimeError):  # torch can be installed without NumPy
        data = bytes(value.reshape(-1).tolist())
    return dict(dtype=str(t.dtype).removeprefix("torch."), shape=list(t.shape),
                stride=list(t.stride()), offset=t.storage_offset(), sha256=sha256(data).hexdigest())


def _memory(t):
    store = t.untyped_storage()
    start = store.data_ptr()
    return start, start + store.nbytes()


def compare(baseline, candidate, inputs, *, reference, names, rounds=12, warmups=2,
            rtol=0.0, atol=0.0):
    """Measure trusted, synchronous f(*inputs) callables returning fresh CPU tensors.

    Pass two version labels in names. Exact comparison includes the output bytes.
    Float tolerances are optional. Callbacks run under torch.no_grad() and must
    finish all work before returning.
    """
    import torch
    from torch.multiprocessing.reductions import StorageWeakRef

    _require(isinstance(names, (tuple, list)), "需要两个版本标识")
    names = list(names)
    _options(names, rounds, warmups, rtol, atol)
    _require(all(callable(f) for f in (baseline, candidate, reference)) and baseline is not candidate,
             "需要两个不同的可调用版本和一个参考函数")
    _require(isinstance(inputs, (tuple, list)) and 1 <= len(inputs) <= 128, "需要非空 CPU 张量序列")
    inputs = tuple(inputs)
    env = _thread_env()
    _check_env(env)
    descriptors = [_tensor(torch, t) for t in inputs]
    threads = torch.get_num_threads(), torch.get_num_interop_threads()
    regions = [_memory(t) for t in inputs]
    versions = [None if t.is_inference() else t._version for t in inputs]
    previous = {}

    def check_inputs():
        _require(threads == (torch.get_num_threads(), torch.get_num_interop_threads())
                 and env == _thread_env(), "复测过程中线程配置发生变化")
        _require(not torch.autograd._profiler_enabled(), "请关闭 PyTorch profiler 后再复测")
        for t, meta, region, version in zip(inputs, descriptors, regions, versions):
            _require((version is None or t._version == version) and _memory(t) == region
                     and _tensor(torch, t) == meta, "输入内容、存储或布局已变化")

    def fresh_output(t):
        meta = _tensor(torch, t)
        start, end = _memory(t)
        _require(not any(start < b and a < end for a, b in regions), "输出与输入共享存储")
        for ref in list(previous):
            if ref.expired():
                del previous[ref]
            else:
                a, b = previous[ref]
                _require(end <= a or b <= start, "检测到重复使用的输出或缓存")
        previous[StorageWeakRef(t.untyped_storage())] = (start, end)
        _require(bool(torch.isfinite(t).all()), "输出含非有限值")
        return meta

    with torch.no_grad():
        check_inputs()
        ref = reference(*inputs)
        check_inputs()
        expected = fresh_output(ref)
        target = ref.detach().clone()
        sample = dict(schema=SCHEMA, device="cpu", clock="perf_counter_ns", system=platform.system(),
                      machine=platform.machine(), torch=str(torch.__version__), threads=threads[0],
                      interop_threads=threads[1], inputs=descriptors, reference=expected, names=names,
                      warmups=warmups, rounds=rounds, rtol=rtol, atol=atol, warmup=[], timed=[], **env)
        checked = _validate_header(sample)
        context = _context(sample)
        for group, count in (("warmup", warmups), ("timed", rounds)):
            for i in range(count):
                for arm in _order(i):
                    fn = baseline if arm == "A" else candidate
                    check_inputs()
                    start = perf_counter_ns()
                    out = fn(*inputs)
                    end = perf_counter_ns()
                    check_inputs()
                    meta = fresh_output(out)
                    _require(out.shape == target.shape and out.dtype == target.dtype, "输出形状或精度不符")
                    if rtol or atol:
                        dtype = torch.complex128 if target.is_complex() else torch.float64
                        valid = torch.allclose(out.to(dtype), target.to(dtype), rtol=rtol, atol=atol)
                    else:
                        valid = meta["sha256"] == expected["sha256"] and torch.equal(out, target)
                    _require(valid, f"{group} 第 {i+1} 轮 {arm} 与参考输出不符")
                    sample[group].append(dict(round=i+1, arm=arm, start_ns=start, end_ns=end,
                                              checked=checked, mismatches=0, output_sha256=meta["sha256"],
                                              context_sha256=context))
                    del out
    summary(sample)
    return sample
