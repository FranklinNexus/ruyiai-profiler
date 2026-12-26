#!/usr/bin/env bash
# Side-by-side addition to a prepared K3 workspace. Compiler flags reproduce
# the held-out ELF; a different toolchain must not silently inherit its claim.
set -eu
umask 077
assets=$(cd -- "$(dirname -- "$0")" && pwd)
cd -- "$HOME/$1"
test -f .ruyi-k3-setup-v1 && test -f our_v2/lib-wide64.so || {
  echo 'Prepare the standard board environment first with k3_board_setup.py.' >&2; exit 2;
}
exec 8< .ruyi-k3-setup-v1
flock -n 8 || { echo 'Board setup is already running.' >&2; exit 3; }
exec 9> .ruyi-profiler-capture.lock
flock -n 9 || { echo 'This board environment already has a capture in progress.' >&2; exit 3; }
expected=dec967de624b617c323256c64443b11ce85b1b7c2c700742eb54c0c647243abb
target=our_v2/lib-panel32.so
if [ -f "$target" ] && [ "$(sha256sum "$target" | cut -d' ' -f1)" = "$expected" ]; then
  echo "READY panel32: $expected (already installed)"; exit 0
fi
if [ -e "$target" ] || [ -L "$target" ]; then
  echo "Unexpected existing $target; leaving it untouched." >&2; exit 4
fi
. ./env.sh
scratch=$(mktemp -d our_v2/.panel32.XXXXXXXX)
trap 'rm -f -- "$scratch/worker.cpp" "$scratch/pack.S" "$scratch/micro.S" "$scratch/pack.o" "$scratch/micro.o" "$scratch/lib-panel32.so"; rmdir "$scratch"' EXIT
cp "$assets/panel32-worker.cpp" "$scratch/worker.cpp"
cp "$assets/panel32-pack.S" "$scratch/pack.S"
cp "$assets/panel32-micro.S" "$scratch/micro.S"
bk=site/triton/backends/spine_triton
for file in pack micro; do
  gcc -fPIC -march=rv64gcv_zfh_zvfh_xsmtvdotii -c "$scratch/$file.S" -o "$scratch/$file.o"
done
g++ -O3 -std=c++17 -fPIC -DOUR_WIDE -march=rv64gcv_zfh_zvfh -I"$bk/include/SpineRuntime" \
  -shared "$scratch/worker.cpp" "$scratch/pack.o" "$scratch/micro.o" -L"$bk/lib" \
  -Wl,-z,defs -l:libspert.so.0.6.3 -pthread -o "$scratch/lib-panel32.so"
actual=$(sha256sum "$scratch/lib-panel32.so" | cut -d' ' -f1)
if [ "$actual" != "$expected" ]; then
  echo "Built panel32 SHA256 $actual differs from expected $expected; nothing installed." >&2; exit 4
fi
mv -- "$scratch/lib-panel32.so" "$target"
echo "READY panel32: $actual"
