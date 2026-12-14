#!/usr/bin/env bash
# Run from the CT experiment directory with the original inference environment activated.
set -eu
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
mkdir -p results
python -u run.py prepare --archive "$1" > results/prepare.log 2>&1
predict() {
    local card="$1" model="$2" begin="$3" stop="$4"
    local uuid
    uuid=$(nvidia-smi -i "$card" --query-gpu=uuid --format=csv,noheader)
    test -n "$uuid"
    CUDA_VISIBLE_DEVICES="$uuid" python -u run.py "$model" --start "$begin" --stop "$stop"
}
predict "$2" totalseg 0 25 > results/total_01.log 2>&1 &
first=$!
predict "$3" swin 0 50 > results/swin.log 2>&1 &
second=$!
predict "$4" totalseg 25 50 > results/total_02.log 2>&1 &
third=$!
success=1
for pid in "$first" "$second" "$third"
do
    wait "$pid" || success=0
done
test "$success" -eq 1
python -u score.py > results/score.log 2>&1
python -u summarize.py flare > results/flare_external.log 2>&1
