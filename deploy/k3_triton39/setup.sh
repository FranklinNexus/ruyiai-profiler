set -eu
umask 077
target="$HOME/ruyi-profiler-triton39-11b5b8d"
if mkdir "$target" 2>/dev/null; then
  touch "$target/.ruyi-rc2-1214"
fi
test -f "$target/.ruyi-rc2-1214"
cd "$target"
wheel='triton-3.9.0+git5d79c0bf.riscv11b5b8d-cp312-abi3-manylinux_2_39_riscv64.whl'
digest='7aadc568452f9aa564fcb4b2508afbe6977deca2768c8c419f0b3a6149662d8e'
exec 9>.install.lock
flock -n 9 || exit 3
test "$(uname -m)" = riscv64
if test ! -f "$wheel"; then
  curl -fsSL --proto '=https' --proto-redir '=https' --connect-timeout 12 --max-time 420 --speed-limit 8192 --speed-time 35 -C - -o "$wheel.part" 'https://github.com/RuyiAI-Stack/triton-riscv/releases/download/release/20261213-11b5b8d/triton-3.9.0%2Bgit5d79c0bf.riscv11b5b8d-cp312-abi3-manylinux_2_39_riscv64.whl'
  printf '%s  %s\n' "$digest" "$wheel.part" | sha256sum -c -
  mv -n "$wheel.part" "$wheel"
fi
printf '%s  %s\n' "$digest" "$wheel" | sha256sum -c -
pipwhl="pip-25.3-py3-none-any.whl"
if test ! -f "$pipwhl"; then
  curl -fsSL --proto '=https' --proto-redir '=https' --connect-timeout 12 --max-time 90 -o "$pipwhl.part" 'https://files.pythonhosted.org/packages/44/3c/d717024885424591d5376220b5e836c2d5293ce2011523c9de23ff7bf068/pip-25.3-py3-none-any.whl'
  printf '%s  %s\n' '9655943313a94722b7774661c21049070f6bbb0a1516bf02f7c8d5d9201514cd' "$pipwhl.part" | sha256sum -c -
  mv -n "$pipwhl.part" "$pipwhl"
fi
printf '%s  %s\n' '9655943313a94722b7774661c21049070f6bbb0a1516bf02f7c8d5d9201514cd' "$pipwhl" | sha256sum -c -
cd "$HOME/ruyi-k3-profiler"
. ./env.sh
cd "$target"
unset GEMS_VENDOR
export TRITON_CACHE_DIR="$target/cache" TRITON_HOME="$target" PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$target/$pipwhl:$PYTHONPATH"
if test ! -e ./runtime; then
  stage=$(mktemp -d "$target/.runtime-XXXXXXXX")
  python3.13 -m pip install --no-index --no-cache-dir --no-deps --no-compile --target "$stage" "$wheel"
  mv -T "$stage" runtime
fi
export PYTHONPATH="$target/runtime:$PYTHONPATH"
python3.13 - <<'PY'
import triton, torch, sys, os, hashlib, json, platform
from pathlib import Path
from triton.backends.triton_shared.driver import CPUDriver
from triton.backends.triton_shared import driver
if not Path(triton.__file__).resolve().is_relative_to(Path.cwd()/'runtime'):
    raise RuntimeError("Unexpected Triton location")
cpu = triton.runtime.driver.active.get_current_target()
if cpu.backend != "cpu" or triton.__version__ != "3.9.0":
    raise RuntimeError("Expected Triton 3.9 CPU")
blobs = {'driver.py': 'e8f367134c3623f7e88d4acbcd51cd7a73b06ba0',
         'compiler.py': '981ef2f53386d9cb9da616b700b0451313e9cd18'}
for name, expected in blobs.items():
    buf=Path(driver.__file__).with_name(name).read_bytes()
    if hashlib.sha1(b'blob '+str(len(buf)).encode()+b'\0'+buf).hexdigest() != expected:
        raise RuntimeError(f"Unexpected upstream {name}")
result = dict(git_blobs=blobs, python=platform.python_version(), machine=platform.machine(),
              backend=cpu.backend, torch=str(torch.__version__), triton=triton.__version__,
              module=str(Path(triton.__file__).resolve().relative_to(Path.cwd())),
              wheel_sha256="7aadc568452f9aa564fcb4b2508afbe6977deca2768c8c419f0b3a6149662d8e")
Path("probe.json.tmp").write_text(json.dumps(result, indent=2)+"\n")
os.replace("probe.json.tmp","probe.json")
print(json.dumps(result))
PY
