"""Replay released Dataset297, retaining genuine multiclass logits on its native grid."""

import argparse
import gc
from importlib.metadata import version
import json
import os
from pathlib import Path
import tempfile
import sys

import nibabel as nib
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "analysis"))
from amos22 import STRUCTURES
from run_amos_swin import sha256
from run_amos_totalseg import DATASET, TRAINER, prepare_weights
from stage import TARGETS


def process_case(args, case, predictor, image_row, label_row):
    from totalsegmentator.resampling import change_spacing
    from totalsegmentator.alignment import as_closest_canonical, undo_canonical
    from score_field import score_field

    scan, ref = (args.cache / "raw" / r["path"] for r in (image_row, label_row))
    for path, row in ((scan, image_row), (ref, label_row)):
        if sha256(path) != row["sha256"]:
            raise ValueError(f"Input changed: {path}")
    archive = args.cache / "predictions/totalseg" / f"{case}.nii.gz"
    original = nib.load(scan)
    # Official fast pipeline copies the input as float64, reorients to RAS,
    # applies cubic resizing to 3 mm and casts the resampled intensity to int32.
    with tempfile.TemporaryDirectory(dir=args.cache) as temp:
        temp = Path(temp)
        rsp = change_spacing(
            as_closest_canonical(nib.Nifti1Image(original.get_fdata(), original.affine)),
            [3.0, 3.0, 3.0],
            order=3,
            dtype=np.int32,
            nr_cpus=1,
            use_gpu=False,
        )
        native = undo_canonical(rsp, original)
        archived = nib.load(archive)
        if native.shape != archived.shape or not np.allclose(
            native.affine, archived.affine, atol=1e-4, rtol=0
        ):
            raise ValueError("Reconstructed low-resolution lattice differs from archived output")
        src = temp / "s01_0000.nii.gz"
        nib.save(rsp, src)
        del original, rsp
        reader = predictor.plans_manager.image_reader_writer_class()
        if reader.__class__.__name__ != "NibabelIOWithReorient":
            raise ValueError("Unrecognized released-plan reader")
        data, props = reader.read_images([str(src)])
        conf, plans = predictor.configuration_manager, predictor.plans_manager
        preprocessor = conf.preprocessor_class(verbose=False)
        data, _, props = preprocessor.run_case_npy(data, None, props, plans, conf, predictor.dataset_json)
        print(f"{case} prepared {data.shape}", flush=True)
        if any(
            lo != 0 or hi != n
            for (lo, hi), n in zip(props["bbox_used_for_cropping"], props["shape_before_cropping"])
        ):
            raise ValueError("Network crop excludes native sites; raw logits unavailable outside crop")
        print(f"{case} inferring", flush=True)
        with torch.inference_mode():
            tensor = predictor.predict_logits_from_preprocessed_data(
                torch.from_numpy(np.ascontiguousarray(data))
            ).cpu()
        del data
        torch.cuda.empty_cache()
        # Dataset297 is already on its requested prediction grid here, so its official
        # exporter's spatial score resampling is the identity. Assert this per case.
        if (
            list(plans.transpose_backward) != [0, 1, 2]
            or tuple(tensor.shape) != (118, *props["shape_after_cropping_and_before_resampling"])
            or tuple(tensor.shape[1:]) != tuple(props["shape_before_cropping"])
            or not np.allclose(props["spacing"], conf.spacing, atol=5e-3, rtol=0)
        ):
            raise ValueError("Nonidentity nnU-Net export requires explicit score resampling")
        orient = nib.orientations.ornt_transform(
            nib.orientations.axcodes2ornt("RAS"), nib.orientations.io_orientation(native.affine)
        )
        # Transform only the spatial axes using a channel-last orientation view.
        scores = nib.orientations.apply_orientation(tensor.numpy().transpose(3, 2, 1, 0), orient).transpose(
            3, 0, 1, 2
        )
        if scores.shape != (118, *native.shape):
            raise ValueError("Reoriented continuous field disagrees with low-resolution lattice")
        gc.collect()
        result = score_field(
            scores,
            native.affine,
            archive,
            ref,
            {n: v[1] for n, v in STRUCTURES.items()},
            "totalseg",
            case,
            args.out / f"{case}.json",
        )
        del scores
        print(f"{case} scored; native differences {result['native_argmax_mismatch_voxels']}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("--out", type=Path, default=Path(__file__).resolve().parent / "results/totalseg")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--cases", nargs="+", default=TARGETS)
    args = parser.parse_args()
    if version("TotalSegmentator") != "2.15.0" or version("nnunetv2") != "2.8.1":
        raise RuntimeError("Install the originally locked network packages")
    os.environ.setdefault("nnUNet_compile", "false")
    lock = json.loads((ROOT / "outputs/amos22_run/amos22_lock.json").read_bytes())
    weights = args.cache / "weights" / (DATASET + ".zip")
    if sha256(weights) != lock["totalseg_checkpoint_sha256"]:
        raise ValueError("Incorrect Dataset297 release")
    weight_root = Path(os.environ.get("AMOS_TOTAL_WEIGHTS", str(args.cache / "total-weights")))
    prepare_weights(weights, weight_root)
    os.environ["nnUNet_results"] = str(weight_root)
    from nnunetv2.inference.predict_from_raw_data import nnUNetPredictor

    predictor = nnUNetPredictor(
        tile_step_size=0.5,
        use_gaussian=True,
        use_mirroring=False,
        perform_everything_on_device=True,
        device=torch.device(args.device),
        verbose=False,
        verbose_preprocessing=False,
        allow_tqdm=False,
    )
    predictor.initialize_from_trained_model_folder(
        str(weight_root / DATASET / TRAINER), (0,), checkpoint_name="checkpoint_final.pth"
    )
    records = json.loads((ROOT / "outputs/amos22_run/amos22_inputs.json").read_bytes())
    inputs = {(r["case"], r["role"]): r for r in records}
    for case in args.cases:
        process_case(args, case, predictor, inputs[case, "image"], inputs[case, "label"])


if __name__ == "__main__":
    main()
