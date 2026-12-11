"""Run the archived SynthSeg CLI with legacy Keras on a current TensorFlow build."""
import importlib
import os
from pathlib import Path
import runpy
import sys

import numpy as np

os.environ["TF_USE_LEGACY_KERAS"] = "1"
os.environ.setdefault("TF_FORCE_GPU_ALLOW_GROWTH", "true")

# The archived code uses the former names of the Python scalar types.
for name, scalar in (("int", int), ("float", float), ("bool", bool)):
    if name not in vars(np):
        setattr(np, name, scalar)
if "product" not in vars(np):
    np.product = np.prod

# Resolve the archived standalone Keras imports to the Keras 2 facade.
for suffix in ("", ".backend", ".layers", ".models", ".utils", ".initializers", ".regularizers"):
    sys.modules[f"keras{suffix}"] = importlib.import_module(f"tf_keras{suffix}")

entrypoint = Path(sys.argv[1]).resolve()
sys.argv = [str(entrypoint), *sys.argv[2:]]
runpy.run_path(str(entrypoint), run_name="__main__")

