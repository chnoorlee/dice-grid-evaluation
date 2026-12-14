#!/usr/bin/env bash
set -euo pipefail
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
: "${CUDA_VISIBLE_DEVICES:?Set a device for this queue}"
: "${PYTHON:=python}"
mkdir -p logs
for key in "$@"; do
  test ! -e "jobs/$key"
  echo "Starting $key"
  "$PYTHON" -u geometry/fit.py "${key%-*}" "${key##*-}" > "logs/$key.log" 2>&1
  test -s "jobs/$key/complete.json"
  echo "Complete $key"
done
