#!/bin/bash
# Use in this process only. No changes to login scripts, stock Triton or system Python.
set -eu
umask 077
ulimit -c 0
start=$PWD
root="$HOME/ruyi-profiler-triton39-11b5b8d"
test -f "$root/.ruyi-rc2-1214" || { echo "Run the private Triton 3.9 setup first." >&2; exit 2; }
cd "$HOME/ruyi-k3-profiler"
exec 9>.ruyi-profiler-capture.lock
flock -n 9 || { echo "Board busy. Retry after the other recording finishes." >&2; exit 3; }
. ./env.sh
cd "$start"
unset GEMS_VENDOR
export TRITON_HOME="$root" PYTHONDONTWRITEBYTECODE=1
case "${TRITON_RISCV_OPENMP_THREADS:-0}" in
  0) export TRITON_CACHE_DIR="$root/cache" ;;
  8) export TRITON_CACHE_DIR="$root/cache8" ;;
  *) export TRITON_CACHE_DIR="$root/other-cache" ;;
esac
if [ "${TRITON_RISCV_USE_IME:-0}" = 1 ]; then
  export TRITON_CACHE_DIR="${TRITON_CACHE_DIR}-ime"
fi
mode=${1:-help}
if [ "$mode" = stock ]; then
  export PYTHONPATH="$root/runtime:$PYTHONPATH"
else
  test -f "$root/active/triton/backends/triton_shared/auto_cpu.py" || { echo "Install the private CPU overlay first." >&2; exit 2; }
  export PYTHONPATH="$(readlink -f "$root/active"):$PYTHONPATH"
fi
case "$mode" in
  run|stock) shift; exec python3.13 "$@" ;;
  retest) shift; export PYTHONPATH="$PYTHONPATH:$root"; exec python3.13 "$@" ;;
  loops) shift; exec python3.13 "$root/k3_loop_capture.py" "$@" ;;
  record) shift; exec python3.13 "$root/record.py" "$@" ;;
  *) echo "Usage: bash ruyi-cpu.sh run|stock|retest script.py [args...]  OR  record NEW_DIR script.py [args...]  OR  loops --help" >&2; exit 2 ;;
esac
