# RuyiAI Profiler

[打开在线分析](https://franklinnexus.github.io/ruyiai-profiler-demo/) · [录制自己的程序](docs/K3_RECORDER.md) · [配置 K3](docs/K3_BOARD_SETUP.md) · [网站源码](https://github.com/FranklinNexus/ruyiai-profiler-demo)

在 K3 上分析 Triton 算子。用同输入对照判断改动能否缩短执行时间，沿线程时间线查找可能的原因，再回到代码验证。**0.5.0rc19** 为独立维护的候选版。

## 在浏览器里看两组实测

[矩阵 B 打包](https://franklinnexus.github.io/ruyiai-profiler-demo/#A)和[向量读取](https://franklinnexus.github.io/ruyiai-profiler-demo/#B)都来自 K3 上的 panel32 矩乘。打开链接即可切换实验，逐轮核对耗时，点选线程，或在电脑上用 Perfetto 放大区间。网页回放已有数据，无需登录或接入开发板。

| 记录 | 改了什么 | 可复查的材料 |
| --- | --- | --- |
| [A.json](records/A.json) | 每线程打包一份 B 与 8 线程分工打包一份 B | [共享版到私有版的源码差异](records/ownership.diff) |
| [B.json](records/B.json) | 原排布 6 条读取、连续排布 6 条、连续排布 2 条 | [寄存器排布](records/consecutive.diff) · [成组加载](records/grouped.diff) |

同一尺寸 M=512、N=256、K=2048，FP16，8 线程。每版预热 4 次，按轮换顺序测 48 轮完整同步调用，校验在计时区间外。每个版本另录 1 次线程诊断。各版中位耗时与逐轮百分比的中位数是两种统计量。

- A 可以查看打包、同步和计算与状态检查。各线程并行执行，不能把时长相加计算总收益。
- B 只有线程起止。比较连续排布下的两种实现时，地址计算和向量配置也发生了变化。
- 两组均为专项实现内部对照。未测出单条 Load 或乘加指令的耗时，不能据此推断相对其他实现的收益。这里没有用新版采集器重新上板。

## 在电脑上分析自己的文件

需要 Git 和 Python 3.10 或更新版本。离线分析只用 Python 标准库，仓库内含 Perfetto。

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
