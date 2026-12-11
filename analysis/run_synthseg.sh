#!/usr/bin/env bash
set -euo pipefail
analysis_dir=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
cd "${1:?usage: run_synthseg.sh WORK_DIR}"
export LD_LIBRARY_PATH="/usr/local/cuda/lib64:/usr/lib/x86_64-linux-gnu:${LD_LIBRARY_PATH:-}"
dylibs=$(find "$PWD"/venv/lib/python3.12/site-packages/nvidia -type d -name lib | paste -sd :)
export LD_LIBRARY_PATH="$dylibs:$LD_LIBRARY_PATH"
export XLA_FLAGS="--xla_gpu_cuda_data_dir=$PWD/venv/lib/python3.12/site-packages/nvidia/cuda_nvcc"
export TF_CPP_MIN_LOG_LEVEL=0 HDF5_USE_FILE_LOCKING=FALSE CUDA_VISIBLE_DEVICES=0
export PYTHONPATH="$PWD/compat-numpy${PYTHONPATH:+:$PYTHONPATH}"
python_cmd="$PWD/venv/bin/python"

sha256sum -c <<'CHECKPOINTS'
7d2e32d298fe38dc51ea38e6a8e8fc5c665d56b63cddb409e8b199535f8b5298  source/models/synthseg_1.0.h5
7bc30bf5c3d204f20c4a6cb5a283aedbcab6af1de927cda783f59b67d19cb01c  source/models/synthseg_robust_2.0.h5
CHECKPOINTS
mkdir -p logs predictions/synthseg-v1 predictions/synthseg-v2-robust

"$python_cmd" - "$analysis_dir/../data/ultracortex_inputs.csv" <<'PY'
import csv
from hashlib import file_digest
from pathlib import Path
import sys

work = Path.cwd()
with Path(sys.argv[1]).open(newline="", encoding="utf-8") as stream:
    rows = [r for r in csv.DictReader(stream) if r["role"] == "image"]
if len(rows) != 12:
    raise ValueError("Expected the 12 pinned UltraCortex T1 inputs.")
inputs = []
for row in rows:
    path = work / "inputs" / row["relative_path"]
    with path.open("rb") as stream:
        digest = file_digest(stream, "sha256").hexdigest()
    if digest != row["sha256"]:
        raise ValueError(f"Unexpected input checksum for {path}")
    inputs.append(path)

Path("images.txt").write_text("".join(f"{path}\n" for path in inputs), encoding="utf-8")
for mode in ("synthseg-v1", "synthseg-v2-robust"):
    paths = [
        work / "predictions" / mode / (path.name.removesuffix("_T1w.nii") + ".nii.gz")
        for path in inputs
    ]
    if any(path.exists() for path in paths):
        raise FileExistsError(f"Use a fresh prediction directory for {mode}.")
    Path(f"{mode}.txt").write_text("".join(f"{path}\n" for path in paths), encoding="utf-8")
PY

"$python_cmd" - <<'PY'
import tensorflow as tf

devices = tf.config.list_physical_devices("GPU")
if not devices:
    raise RuntimeError("No GPU is visible to TensorFlow.")
tf.config.experimental.set_memory_growth(devices[0], True)
with tf.device("/GPU:0"):
    result = tf.nn.conv3d(
        tf.ones((1, 16, 16, 16, 4)), tf.ones((3, 3, 3, 4, 8)),
        strides=[1, 1, 1, 1, 1], padding="VALID",
    )
    if "/device:GPU:" not in result.device or result[0, 0, 0, 0, 0].numpy() != 108:
        raise RuntimeError("The GPU convolution did not return the expected value.")
    print(tf.__version__, result.device, flush=True)
PY

for entry in synthseg-v1:v1 synthseg-v2-robust:robust; do
    mode="${entry%:*}"
    switch="${entry#*:}"
    time "$python_cmd" -u "$analysis_dir/synthseg_compat.py" \
        source/scripts/commands/SynthSeg_predict.py --i images.txt --o "$mode.txt" \
        "--$switch" --threads 6 >"logs/$mode.log" 2>&1
    [ "$(find "predictions/$mode" -maxdepth 1 -type f -name '*.nii.gz' -size +0c | wc -l)" -eq 12 ]
done
find predictions -type f -name '*.nii.gz' -print0 | sort -z | xargs -0 sha256sum >logs/predictions.sha256
