# Source from the prepared board workspace.
export PYTHONHOME="$PWD/py/usr"
export PATH="$PYTHONHOME/bin:$PATH"
export LD_LIBRARY_PATH="$PWD/own/lib:$PWD/libs/usr/lib/riscv64-linux-gnu:$PYTHONHOME/lib/riscv64-linux-gnu"
export LIBRARY_PATH="$PYTHONHOME/lib/riscv64-linux-gnu:$PWD/libs/usr/lib/riscv64-linux-gnu"
export PYTHONPATH="$PWD/site:$PWD/FlagGems-b547a41ee162a3d83ac22c8459596c4f9acba5b6/src"
export CPLUS_INCLUDE_PATH="$PYTHONHOME/include:$PYTHONHOME/include/riscv64-linux-gnu:$PYTHONHOME/include/python3.13"
export C_INCLUDE_PATH="$CPLUS_INCLUDE_PATH"
export TRITON_CACHE_DIR="$PWD/triton-cache"
export GEMS_VENDOR=spacemit
export OMP_NUM_THREADS=1
export PYTHONNOUSERSITE=1
