# 用自己的程序验证 Triton 编译器改动

**0.5.0rc20** · [生成命令](https://franklinnexus.github.io/ruyiai-profiler-demo/guide/) · [查看 K3 历史 Attention](https://franklinnexus.github.io/ruyiai-profiler-demo/attention/)

仓库根目录运行 `python run.py` 打开离线工作台，点击「编译器对照」可生成 Bash 命令。网页不执行命令，也不上传文件。新对照流程已在本机验证 PyTorch CPU 和模拟 Triton 启动，真实 K3 编译器改动仍待验证。

## 选择运行环境

在运行程序的机器上[获取仓库](../README.md)。已有克隆请在仓库根目录执行 `git pull --ff-only`。在这里可以直接运行模块。若要切回原项目目录运行，请用已安装 setuptools 77+ 和 wheel 的 Python 3.10+ 环境，在 Profiler 仓库根目录安装。每次拉取新版后重新安装。

```bash
python -m pip install --no-deps --no-build-isolation .
python -m ruyiai_profiler --version
```

看到 `0.5.0rc20` 再继续。下文约定 `$A` 和 `$B` 分别是改动前后的 Python 可执行文件，两个环境都能独立跑原程序。使用同一机器、同一 Python 和 PyTorch 版本、同一源码及输入。不要在两个解释器上用同一份 PYTHONPATH 强行覆盖 Triton。原有「录制」页使用固定 K3 环境。

## 原脚本实际启动了什么

在原项目工作目录运行。将 `--` 后面换为原命令中 Python 后面的脚本和参数。支持可信的单个 .py 文件，脚本本身会运行一次。

```bash
python -m ruyiai_profiler compiler record --python "$A" --output diag-a --save-artifacts -- "$SCRIPT"
```

打开 `diag-a/report.html`。先核对后端和内核名，再查源码文件、起始行和网格。编译接口和启动器返回各有时间区间，前者可能命中缓存，后者可能含构建和调度。缺测不补零。仅观察主线程经过 CompiledKernel.run 的调用，包含实际发起的预热和调优，异步后端无法由此得出设备时长。`diagnostic.pftrace` 可在 Perfetto 打开。

默认记录摘要、源码文件名和行号，以及启动器可见的 PyTorch 张量形状、类型和步长。张量参数可能含输出和临时缓冲区。没有可见参数时会明确提示。

`--save-artifacts` 会把提交的脚本和可用的编译产物写到结果目录。报告末尾「带行号的代码」可以打开脚本、跳到核对过的内核行号，查看 4 MiB、4 万行以内的文本产物。ttir、ttsharedir、llir 是不同阶段的中间代码，obj 是目标文件。后端自带 llvm-objdump 且能反汇编核对过的 obj 时会生成 isa。导入的其他源码文件只记来源。原始文件可能含路径、代码和常量，转发前请检查。

## 对照同一个同步 CPU 算子

使用同一个源码文件定义 `scaled_dot_product_attention(q, k, v)`，函数返回一个张量。可以用 `--entry` 换函数名。文件载入时不要执行训练或额外测试。两侧均需安装 NumPy、PyTorch CPU 和对应的 Triton CPU 后端。

```bash
python -m ruyiai_profiler compiler compare --before "$A" --after "$B" \
  --source "$SOURCE" --qkv "$QKV" --threads "$THREADS" --output ab --save-artifacts
```

- `$QKV` 是含 q、k、v 三个浮点数组的 .npz 文件。拷贝为连续 CPU 张量。Q 为 [批次,头数,查询长度,头维度]，K、V 的第三维为键长度。限定同头数、无掩码、无因果、无 dropout、默认缩放。FP64 分块参考计算，对照所有输出元素。
- 可以将 `--qkv "$QKV"` 换为 `--shape B H M N D --seed S`，明确给出五个整数和种子。生成输入与原输入须分开表述。默认 FP16，支持 `--dtype float32` 等。
- 其他算子用 `--case` 替换 `--qkv "$QKV"`，同一个文件提供 `make_case()`，返回 `(fn, inputs, reference)`。inputs 为非空浮点 CPU 张量元组。fn 和独立的 reference 分别接收 `*inputs` 并同步返回单个 CPU 张量。参考实现的可靠性和其他全局状态由开发者核对。非连续布局和自定掩码可用此方式保留。
- 使用 `--cpu-only` 只能做 CPU 调用对照，不核验 Triton。普通模式无法取得另录的启动、源码和匹配的 obj 时会停止。仅配置了两套 Python 路径，并不能证明编译器发生了改变。
- 两进程分开缓存。默认每侧预热 3 次，交错测 12 对，每轮切换先后。可设 `--warmups`、`--rounds`、`--timeout`。线程选项设置 PyTorch、OpenMP 和 Triton-RISCV 请求线程数，实际工作线程数、亲和性和机器负载仍需核对。每次都按 `abs(out-ref) <= atol + rtol * abs(ref)` 校验，默认两项均为 0.001。按任务精度要求事前约定，勿为了通过在事后调宽。

## 如何读结果

1. 打开 `ab/report.html`。核对输入、源码、调用、组件摘要及实际变化的目标文件。编译器指纹覆盖已列出的组件，未证明所有动态库或外部工具都被调用。
2. 看两侧热调用中位数、每对变化和更快的轮数。计时从同步函数入口到返回，含调度、内部分配，以及函数自身触发的重新编译。预热、参考计算和结果检查均在计时外。另录的诊断只能证明那次启动器收到了对应的目标文件。
3. 离线工作台点「分析」→「导入阶段计时或对照」，选择 `ab/comparison.json`，再点「Perfetto」。`calls.pftrace` 只画有起止时间的热调用，间隔包括检查与进程通信。JSON 可交给本机 CI 复核。退出码 0 表示完成采集和校验，不代表有收益。

出现错误时先看终端指出的解释器、输入、参考结果或内核问题。每次换一个新结果目录。试验仅面向可信脚本与本机环境，临时缓存不能隔离用户脚本的其他副作用。不要把参数改动、函数总时间、编译接口或指令数量解释为某条 Load、乘加的耗时。
