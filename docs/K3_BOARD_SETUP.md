# 为自己的 K3 账号准备录制环境

已有可用录制环境时直接[打开录制页](K3_RECORDER.md)。打开应用、查看历史及离线导入都不需要执行安装。同步执行区间、原内核分块计时和工作线程计数分别需要 rc16、rc17、rc18 或更新的配套工作站和个人 K3 录制器。旧录制器可继续做普通录制，旧记录无法补算。升级个人录制器时，确认有权限且没有任务正在执行，再进行第 2 步。先保留原版本用于回退，旧工作站不能打开含新增字段的录制。

工作线程计数依赖 Linux perf 接口和硬件事件支持。如果系统不允许计数，保留分块计时即可，无需修改系统权限。个人录制器同时提供独立模块 `k3_retest.py`。仅在自行编写的复测脚本中导入，用 `retest` 模式执行，详见[复测方法](K3_RECORDER.md#验证一次改动)。

工作站需要 Python 3.10 以上和 OpenSSH。K3 需 Bianbu 4.0.1 / riscv64，Python 3.11 以上、curl、apt、dpkg-deb、tar、unzip 和支持 K3 指令的 gcc/g++。个人主目录建议预留 7 GiB。安装过程会下载并校验[依赖](../deploy/k3_setup_assets/packages.json)，编译运行库并执行安装自检。自检不会作为用户录制出现在分析页。

在工作站的仓库根目录运行以下命令。用自己的 SSH 别名替换 MY_K3。安装会在板端个人目录写入文件，只在已获授权的环境执行。

```bash
python -m ruyiai_profiler setup --host MY_K3
python -m ruyiai_profiler cpu setup --host MY_K3
python -m ruyiai_profiler open --host MY_K3 --collect
```

1. 先确认自己的 SSH 别名可免交互登录目标机器。执行 `setup` 安装基础环境，保留默认目录 ~/ruyi-k3-profiler。看到 READY panel32 后继续。
2. 执行 `cpu setup` 安装 Triton CPU 后端。看到 Ready 和启动器路径后即可使用。
3. 执行 `open`，核对页面的目标机器后填写自己的脚本。已配置过的环境可先运行 `check` 核对基础运行库指纹。
