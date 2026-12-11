"""Apply TotalSegmentator's released 3 mm CNN to the fixed AMOS22 CT cohort."""

import argparse
from importlib.metadata import version
import json
import os
from pathlib import Path
import re
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import nibabel as nib
import numpy as np
import torch

from run_amos_swin import SPLIT_SIZES, sha256, source_images, valid_receipt, write_receipt


PACKAGE_VERSION = "2.15.0"
CHECKPOINT_BYTES = 135_386_075
DATASET = "Dataset297_TotalSegmentator_total_3mm_1559subj"
TRAINER = "nnUNetTrainer_4000epochs_NoMirroring__nnUNetPlans__3d_fullres"


def prepare_weights(archive, directory):
    model_dir = Path(DATASET, TRAINER)
    required = {model_dir / path for path in ("dataset.json", "plans.json", "fold_0/checkpoint_final.pth")}
    with ZipFile(archive) as bundle:
        names = {Path(member) for member in bundle.namelist()}
        if not required.issubset(names):
            raise ValueError("The official Dataset297 checkpoint archive is missing the expected fold or metadata.")
        for path in required:
            bundle.extract(path.as_posix(), directory)


def validate_native_mask(path):
    mask = nib.load(path)
    if not np.isfinite(mask.affine).all() or len(mask.shape) != 3 or mask.get_data_dtype() != np.uint8:
        raise ValueError(f"Invalid native hard-mask dimensions, affine, or label type at {path}.")
    if not np.allclose(nib.affines.voxel_sizes(mask.affine), (3.0, 3.0, 3.0), rtol=0, atol=5e-3):
        raise ValueError(f"TotalSegmentator did not preserve its 3 mm lattice at {path}.")


def predict_cases(cases, args, lock_hash, config_dir):
    os.environ["TOTALSEG_HOME_DIR"] = str(config_dir)
    os.environ["TOTALSEG_WEIGHTS_PATH"] = str(config_dir / "nnunet/results")
    (config_dir / "config.json").write_text(
        json.dumps({"totalseg_id": "amos22_research", "send_usage_stats": False,
                    "statistics_disclaimer_shown": True, "prediction_counter": 0}),
        encoding="utf-8",
    )
    prepare_weights(args.weights, Path(os.environ["TOTALSEG_WEIGHTS_PATH"]))

    from totalsegmentator.python_api import totalsegmentator

    for row in cases:
        image_path = args.data_root / row["path"]
        if image_path.stat().st_size != row["bytes"] or sha256(image_path) != row["sha256"]:
            raise ValueError(f"Image bytes differ from the frozen manifest: {image_path}.")
        case = row["case"]
        output = args.output / f"{case}.nii.gz"
        receipt = args.output / f"{case}.json"
        provenance = {"case": case, "input_sha256": row["sha256"], "lock_sha256": lock_hash}
        if output.exists() or receipt.exists():
            if args.resume and valid_receipt(output, receipt, provenance):
                print(f"{case} verified", flush=True)
                continue
            if not args.resume:
                raise FileExistsError(f"An output already exists for {case}. Use --resume to validate it.")
        with TemporaryDirectory(dir=args.output, prefix=f".{case}.") as temporary:
            staged = Path(temporary) / output.name
            totalsegmentator(image_path, staged, task="total", fast=True, save_lowres=True, ml=True,
                             device=args.device, quiet=True)
            validate_native_mask(staged)
            staged.replace(output)
        write_receipt(receipt, output, provenance)
        print(f"{case} completed", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--weights", type=Path, required=True, help="Official Dataset297 ZIP archive.")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--lock", type=Path, required=True, help="Frozen protocol and provenance JSON.")
    parser.add_argument("--device", default="gpu:0", help="`gpu:N` in CUDA's visible list or `cpu`.")
    parser.add_argument("--start", type=int, default=0, help="First sorted case index, inclusive.")
    parser.add_argument("--stop", type=int, default=300, help="Last sorted case index, exclusive.")
    parser.add_argument("--resume", action="store_true", help="Skip only byte-verified results from this lock.")
    args = parser.parse_args()

    if not 0 <= args.start < args.stop <= sum(SPLIT_SIZES.values()):
        parser.error("Case interval must be a nonempty slice within indices 0 through 300.")
    if args.device != "cpu":
        gpu = re.fullmatch(r"gpu:(\d+)", args.device)
        if gpu is None or int(gpu[1]) >= torch.cuda.device_count():
            parser.error("Requested GPU is unavailable.")
    lock = json.loads(args.lock.read_text(encoding="utf-8"))
    locked_files = {
        "input_manifest_sha256": sha256(args.manifest),
        "totalseg_checkpoint_sha256": sha256(args.weights),
        "totalseg_runner_sha256": sha256(Path(__file__)),
        "swin_runner_sha256": sha256(Path(__file__).with_name("run_amos_swin.py")),
    }
    if any(lock.get(name) != checksum for name, checksum in locked_files.items()):
        raise ValueError("The AMOS22 manifest, checkpoint, and runners must match the frozen lock.")
    if args.weights.stat().st_size != CHECKPOINT_BYTES or version("TotalSegmentator") != PACKAGE_VERSION:
        raise ValueError("TotalSegmentator or its checkpoint differs from the fixed release.")

    cases = source_images(args.manifest, args.data_root)[args.start:args.stop]
    args.output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix="amos22-totalseg-") as temporary:
        predict_cases(cases, args, sha256(args.lock), Path(temporary))


if __name__ == "__main__":
    main()
