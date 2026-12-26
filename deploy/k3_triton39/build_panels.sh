#!/bin/bash
# Build next to the isolated backend only. Leave the original K3 library intact.
set -eu
umask 077
src=$(cd "$(dirname "$0")" && pwd)
if test -f "$src/lib-panels.so"; then
  printf '%s  %s\n' '813ab2fab9972b2420b8ea6398fff026a38b2972de6c6dcd20ce1c907ef5bc84' "$src/lib-panels.so" | sha256sum -c -
  exit 0
fi
scratch=$(mktemp -d "$src/.family-XXXXXXXX")
cd "$HOME/ruyi-k3-profiler"
. ./env.sh
bk=site/triton/backends/spine_triton
cp "$src/panel32-worker.cpp" "$scratch/worker.cpp"
for file in pack micro; do
  gcc -fPIC -march=rv64gcv_zfh_zvfh_xsmtvdotii -c "$src/panel32-$file.S" -o "$scratch/$file.o"
done
g++ -O3 -std=c++17 -fPIC -DOUR_WIDE -DRUYI_PANEL_FAMILY -march=rv64gcv_zfh_zvfh \
  -I"$bk/include/SpineRuntime" -shared "$scratch/worker.cpp" "$scratch/pack.o" "$scratch/micro.o" \
  -L"$bk/lib" -Wl,-z,defs -l:libspert.so.0.6.3 -pthread -o "$scratch/lib-panels.so"
digest=$(sha256sum "$scratch/lib-panels.so" | cut -d' ' -f1)
echo "K3 family SHA256: $digest"
if test "$digest" = '813ab2fab9972b2420b8ea6398fff026a38b2972de6c6dcd20ce1c907ef5bc84'; then
  mv -T "$scratch/lib-panels.so" "$src/lib-panels.so"
else
  echo "Unexpected K3 family build. Kept previous version." >&2
  exit 4
fi
rm -f -- "$scratch/worker.cpp" "$scratch/pack.o" "$scratch/micro.o"
rmdir "$scratch"
