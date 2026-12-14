"""Apply the fixed BTCV Swin UNETR Small and export AMOS hard masks on its model grid."""

import argparse
from collections import Counter
from hashlib import file_digest
import json
from pathlib import Path, PurePosixPath
import re
from tempfile import NamedTemporaryFile

import nibabel as nib
import numpy as np
import torch


CASE_ID = re.compile(r"amos_\d{4}\Z")
CHECKPOINT_BYTES = 70_413_126
SPACING_MM = (1.5, 1.5, 2.0)
PATCH_SHAPE = (96, 96, 96)
CLASSES = 14
IMAGE_SPLITS = {"training": "imagesTr", "validation": "imagesVa"}
LABEL_SPLITS = {"training": "labelsTr", "validation": "labelsVa"}
SPLIT_SIZES = {"training": 200, "validation": 100}


def sha256(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def source_images(manifest, data_root):
    by_role = {"image": {}, "label": {}}
    for row in json.loads(manifest.read_text(encoding="utf-8")):
        role = row["role"]
        case = row["case"]
        split = row["split"]
        role_rows = by_role[role]
        split_dir = (IMAGE_SPLITS if role == "image" else LABEL_SPLITS)[split]
        expected_path = PurePosixPath("amos22", split_dir, f"{case}.nii.gz")
        if not CASE_ID.fullmatch(case) or case in role_rows or PurePosixPath(row["path"]) != expected_path:
            raise ValueError(f"Invalid or duplicate AMOS22 {role} manifest row for {case}.")
        if not isinstance(row["bytes"], int) or row["bytes"] <= 0 or not re.fullmatch(r"[0-9a-f]{64}", row["sha256"]):
            raise ValueError(f"Invalid byte count or SHA-256 for AMOS22 {role} {case}.")
        path = data_root / expected_path
        if not path.is_file() or path.stat().st_size != row["bytes"]:
            raise ValueError(f"The frozen AMOS22 cohort is incomplete or its byte counts have changed: {path}.")
        role_rows[case] = row
    images = by_role["image"]
    labels = by_role["label"]
    if {case: row["split"] for case, row in images.items()} != {case: row["split"] for case, row in labels.items()}:
        raise ValueError("The frozen AMOS22 manifest must match each image with its label and source split.")
    if Counter(row["split"] for row in images.values()) != SPLIT_SIZES:
        raise ValueError("The frozen manifest must list 200 training and 100 validation CT images.")
    return sorted(images.values(), key=lambda row: row["case"])


def build_model(weights, device):
    from monai.networks.nets import SwinUNETR

    model = SwinUNETR(in_channels=1, out_channels=CLASSES, feature_size=24, use_checkpoint=False)
    # The published checkpoint includes a NumPy scalar in its training metadata.
    approved = [(np._core.multiarray.scalar, "numpy.core.multiarray.scalar"), np.dtype, np.dtypes.Float32DType]
    with torch.serialization.safe_globals(approved):
        checkpoint = torch.load(weights, map_location="cpu", weights_only=True)
    model.load_state_dict(checkpoint["state_dict"], strict=True)
    return model.eval().to(device)


def image_transform():
    from monai.transforms import Compose, LoadImage, Orientation, ScaleIntensityRange, Spacing

    # Use the pinned training and validation axis convention before the test transform.
    return Compose([
        LoadImage(reader="NibabelReader", image_only=True, ensure_channel_first=True),
        Orientation(axcodes="RAS", labels=None),
        Spacing(pixdim=SPACING_MM, mode="bilinear"),
        ScaleIntensityRange(a_min=-175.0, a_max=250.0, b_min=0.0, b_max=1.0, clip=True),
    ])


@torch.inference_mode()
def predict(model, transform, image_path, device):
    from monai.inferers import sliding_window_inference

    image = transform(str(image_path))
    affine = image.affine.cpu().numpy()
    if image.ndim != 4 or image.shape[0] != 1 or not torch.isfinite(image).all():
        raise ValueError(f"Expected one finite three-dimensional CT channel in {image_path}.")
    if (not np.isfinite(affine).all() or nib.aff2axcodes(affine) != ("R", "A", "S")
            or not np.allclose(nib.affines.voxel_sizes(affine), SPACING_MM, atol=1e-5, rtol=0)):
        raise ValueError(f"Transform produced an invalid model lattice for {image_path}.")
    batch = image.as_tensor().unsqueeze(0).to(device)
    logits = sliding_window_inference(batch, PATCH_SHAPE, 4, model, overlap=0.5, mode="gaussian")
    if logits.shape != (1, CLASSES, *image.shape[1:]) or not torch.isfinite(logits).all():
        raise ValueError(f"Model returned invalid logits for {image_path}.")
    labels = logits.argmax(dim=1)[0].to(torch.uint8).cpu().numpy()
    return labels, affine


def save_native(path, labels, affine):
    with NamedTemporaryFile(dir=path.parent, prefix=f".{path.name}.", suffix=".nii.gz", delete=False) as handle:
        staged = Path(handle.name)
    try:
        result = nib.Nifti1Image(labels, affine)
        result.header.set_xyzt_units("mm")
        nib.save(result, staged)
        saved = nib.load(staged)
        if saved.shape != labels.shape or not np.allclose(saved.affine, affine, rtol=0, atol=1e-4):
            raise ValueError(f"Written hard mask lost its model geometry: {path}.")
        staged.replace(path)
    finally:
        staged.unlink(missing_ok=True)


def valid_receipt(path, receipt, provenance):
    if not path.is_file() or not receipt.is_file():
        return False
    previous = json.loads(receipt.read_text(encoding="utf-8"))
    return all(previous.get(field) == value for field, value in provenance.items()) and previous.get("mask_sha256") == sha256(path)


def write_receipt(receipt, output, provenance):
    staged = receipt.with_suffix(".json.tmp")
    staged.write_text(json.dumps({**provenance, "mask_sha256": sha256(output)}) + "\n", encoding="utf-8")
    staged.replace(receipt)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--lock", type=Path, required=True, help="Frozen protocol and provenance JSON.")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--start", type=int, default=0, help="First sorted case index, inclusive.")
    parser.add_argument("--stop", type=int, default=300, help="Last sorted case index, exclusive.")
    parser.add_argument("--resume", action="store_true", help="Skip only byte-verified results from this lock.")
    args = parser.parse_args()

    if not 0 <= args.start < args.stop <= sum(SPLIT_SIZES.values()):
        parser.error("Case interval must be a nonempty slice within indices 0 through 300.")
    lock = json.loads(args.lock.read_text(encoding="utf-8"))
    locked_files = {
        "input_manifest_sha256": sha256(args.manifest),
        "swin_checkpoint_sha256": sha256(args.weights),
        "swin_runner_sha256": sha256(Path(__file__)),
    }
    if any(lock.get(name) != checksum for name, checksum in locked_files.items()):
        raise ValueError("The AMOS22 manifest, checkpoint, and runner must match the frozen lock.")
    if args.weights.stat().st_size != CHECKPOINT_BYTES:
        raise ValueError("The checkpoint size does not match the official BTCV Small release asset.")

    cases = source_images(args.manifest, args.data_root)[args.start:args.stop]
    lock_hash = sha256(args.lock)
    device = torch.device(args.device)
    model = build_model(args.weights, device)
    transform = image_transform()
    args.output.mkdir(parents=True, exist_ok=True)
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
        labels, affine = predict(model, transform, image_path, device)
        save_native(output, labels, affine)
        write_receipt(receipt, output, provenance)
        print(f"{case} completed", flush=True)


if __name__ == "__main__":
    main()
