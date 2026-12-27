# RuyiAI Profiler

[分析自己的 Triton 程序](https://franklinnexus.github.io/ruyiai-profiler-demo/guide/) · [Attention 源码与实测](https://franklinnexus.github.io/ruyiai-profiler-demo/attention/) · [离线分析](#在电脑上分析自己的文件) · [K3 录制](docs/K3_RECORDER.md)

**0.5.0rc20** 支持用自己的 Python 环境检查 Triton 脚本启动了哪个内核，对照同一算子在两套 CPU 环境中的执行时间。网页只生成命令和回放历史数据，程序在你自己的机器上运行。

## 改了编译器，怎么验证 FlashAttention

1. 在[命令生成页](https://franklinnexus.github.io/ruyiai-profiler-demo/guide/)选「查看实际调用」，填写自己的 Python 和原始脚本。运行生成的命令，打开结果目录里的 `report.html`，核对内核、网格和源码行号。要看中间代码或汇编，请勾选「另存脚本和编译产物」。
2. 选「对比编译器改动」，保持算子源码不变，填写改动前后的 Python 和相同输入。默认每侧预热 3 次，交替测 12 对同步 CPU 调用，每次校验结果。查看两边的耗时、组件指纹和另录的目标文件。
3. 在离线工作台导入 `comparison.json`，用 Perfetto 核对逐轮调用。编译接口和启动器的诊断时间单独展示。完整命令、安装和输入要求见[编译器对照指南](docs/COMPILER.md)。

本轮在本机验证了 PyTorch CPU 对照和模拟 Triton 启动接口。真实 K3 编译器改动的收益仍待验证。[单行 Attention 案例](https://franklinnexus.github.io/ruyiai-profiler-demo/attention/)是此前 K3 上改变内核分块的实验。

## 在浏览器里看两组实测

[矩阵 B 打包](https://franklinnexus.github.io/ruyiai-profiler-demo/#A)和[向量读取](https://franklinnexus.github.io/ruyiai-profiler-demo/#B)都直接调用 K3 上的 panel32 矩乘库，未运行 Triton 内核，所以源码显示 C++ 和汇编。输入为 FP16 的 A[512,2048]、B[2048,256]。打开链接即可逐轮核对耗时、点选线程或用 Perfetto 放大区间。

| 记录 | 改了什么 | 可复查的材料 |
| --- | --- | --- |
| [A.json](records/A.json) | 每线程打包一份 B 与 8 线程分工打包一份 B | [共享版到私有版的源码差异](records/ownership.diff) |
| [B.json](records/B.json) | 原排布 6 条读取、连续排布 6 条、连续排布 2 条 | [寄存器排布](records/consecutive.diff) · [成组加载](records/grouped.diff) |

同一尺寸 M=512、N=256、K=2048，FP16，8 线程。每版预热 4 次，按轮换顺序测 48 轮完整同步调用，校验在计时区间外。每个版本另录 1 次线程诊断。各版中位耗时与逐轮百分比的中位数是两种统计量。

- A 可以查看打包、同步和计算与状态检查。各线程并行执行，不能把时长相加计算总收益。
- B 只有线程起止。比较连续排布下的两种实现时，地址计算和向量配置也发生了变化。
- 两组均为专项实现内部对照。未测出单条 Load 或乘加指令的耗时，不能据此推断相对其他实现的收益。这里没有用新版采集器重新上板。

## 在电脑上分析自己的文件

需要 Git 和 Python 3.10 或更新版本。已有克隆在仓库根目录执行 `git pull --ff-only`，然后重新运行 `python run.py`。首次使用请执行下面三行命令。

~~~bash
git clone https://github.com/FranklinNexus/ruyiai-profiler.git
cd ruyiai-profiler
python run.py
~~~

使用 python3 命令的系统可用 `python3 run.py`。保留终端窗口，结束时按 Ctrl+C。浏览器没有自动打开时，复制终端打印的本机地址。也可用 `python run.py --no-browser`。

1. 点击 **导入阶段计时或对照**，选择 `records/A.json` 或自己的受支持 JSON。完整的录制目录用 **导入已有录制**。
2. 切换文件时再次点击导入。用 **导出报告** 保存离线 HTML，或点 **Perfetto** 查看真实起止区间。
3. 命令行可直接复核统计。导出报告请使用新的文件名。

~~~bash
python -m ruyiai_profiler pairs records/A.json
python -m ruyiai_profiler pairs records/B.json --html report.html
python -m unittest -v test_offline
python -m unittest discover -s tests -p "test_compiler*.py"
~~~

## 在 K3 上录制

需要已获授权、[完成配置](docs/K3_BOARD_SETUP.md)的个人环境和 OpenSSH。把 MY_K3 改为自己的 SSH 别名。

~~~bash
python -m ruyiai_profiler open --host MY_K3 --collect
~~~

在录制页填入板端 Python 命令，核对路径和参数，再开始录制。请仅运行可信脚本。默认使用 Triton-RISCV 原内核。启用专项后，匹配条件的调用可在 Triton-RISCV 启动时改用 panel32。根据实际调用记录确认执行路径。

[分析指南](docs/K3_RECORDER.md)说明了构建与同步执行的区别、源码关联、同输入复测和循环阶段采集的适用条件。一般录制无法补算缺失的阶段。循环插桩仍需在兼容的 K3 环境实测。

## 数据与许可

公开记录去除了进程号和采集日期，每个文件的时钟统一平移到首次调用开始于 1 ns，保留间隔、执行顺序和实现摘要。记录不含输入张量。代码差异用于复查变动，仓库未附这几次试验的二进制库。

离线服务仅监听本机回环地址，录制与检查接口关闭。自行录制的文件及报告可能包含命令参数、源码位置或编译产物，分享前请复核内容。

项目采用 [Apache-2.0](LICENSE)。[第三方组件](THIRD_PARTY.md)遵循各自许可。
