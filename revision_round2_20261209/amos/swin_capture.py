"""Replay the locked BTCV Swin UNETR and score its native multiclass field."""

import argparse
from importlib.metadata import version
import json
from pathlib import Path
import sys

import nibabel as nib
import numpy as np
import torch


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace", type=Path, default=Path.cwd())
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--cases", nargs="+", required=True)
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--capture-one", type=Path,
                        help="Stage one native float32 field and affine for subsequent scoring.")
    args = parser.parse_args()
    if args.capture_one and len(args.cases) != 1:
        parser.error("--capture-one expects a single case.")

    root = args.workspace.resolve()
    sys.path.insert(0, str(root / "analysis"))
    from amos22 import STRUCTURES
    from run_amos_swin import CLASSES, PATCH_SHAPE, build_model, image_transform, sha256
    from monai.inferers import sliding_window_inference

    records = root / "outputs" / "amos22_run"
    lock = json.loads((records / "amos22_lock.json").read_bytes())
    weights = args.cache / "weights/swin_unetr.small_5000ep_f24_lr2e-4_pretrained.pt"
    if (sha256(weights) != lock["swin_checkpoint_sha256"]
            or sha256(root / "analysis/run_amos_swin.py") != lock["swin_runner_sha256"]):
        raise ValueError("Frozen Swin checkpoint or predictor digest differs.")
    if version("monai") != "1.5.1":
        raise ValueError("The original Swin preprocessing and inferer require MONAI 1.5.1.")
    inputs = {(r["case"], r["role"]): r for r in json.loads((records / "amos22_inputs.json").read_bytes())}
    masks = {r["case"]: r for r in json.loads((records / "amos22_predictions.json").read_bytes())
             if r["model"] == "swin"}
    args.out.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)
    model = build_model(weights, device)
    transform = image_transform()
    organ_codes = {name: codes[2] for name, codes in STRUCTURES.items()}
    for case in args.cases:
        image_row, ref_row = (inputs[case, role] for role in ("image", "label"))
        scan = args.cache / "raw" / image_row["path"]
        reference = args.cache / "raw" / ref_row["path"]
        mask = args.cache / "predictions" / masks[case]["path"]
        for path, record in ((scan, image_row), (reference, ref_row), (mask, masks[case])):
            if sha256(path) != record["sha256"]:
                raise ValueError(f"Frozen input mismatch: {path}")
        image = transform(str(scan))
        affine = image.affine.cpu().numpy()
        archived = nib.load(mask)
        if (tuple(image.shape) != (1, *archived.shape)
                or not np.allclose(affine, archived.affine, rtol=0, atol=1e-4)):
            raise ValueError(f"Swin model grid differs from the archived grid for {case}.")
        print(f"{case}: {archived.shape}, batch {args.batch}, float32, Gaussian windows", flush=True)
        with torch.inference_mode():
            # Keep the full source and accumulation buffers on host memory for an 8 GB GPU.
            # MONAI transfers each patch batch to the inference device before calling the model.
            scores = sliding_window_inference(
                image.as_tensor().unsqueeze(0), PATCH_SHAPE, args.batch, model,
                overlap=0.5, mode="gaussian", sw_device=device, device="cpu",
            )[0].numpy()
        if scores.shape != (CLASSES, *archived.shape) or scores.dtype != np.float32:
            raise ValueError(f"Invalid native Swin scores for {case}.")
        torch.cuda.empty_cache()
        if args.capture_one:
            args.capture_one.mkdir(parents=True, exist_ok=True)
            np.save(args.capture_one / f"{case}_affine.npy", affine)
            staged = args.capture_one / f"{case}_logits.partial.npy"
            mapped = np.lib.format.open_memmap(staged, mode="w+", dtype=scores.dtype, shape=scores.shape)
            for channel, field in enumerate(scores):
                mapped[channel] = field
            mapped.flush()
            del mapped
            staged.replace(args.capture_one / f"{case}_logits.npy")
        else:
            from score_field import score_field
            score_field(scores, affine, mask, reference, organ_codes, "swin", case, args.out / f"{case}.json")
        del scores
        print(f"{case}: completed", flush=True)


if __name__ == "__main__":
    main()
