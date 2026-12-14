"""Evaluate the fixed SynthSeg v1/robust pair on all 12 UltraCortex annotations."""

import argparse
import csv
from hashlib import file_digest
from itertools import product
import json
from pathlib import Path
from time import perf_counter

import nibabel as nib
import numpy as np

from evaluate import FAMILY_3D, compare, crop, native_spacing


COHORT_SIZE = 12
LABELS = {3: "left cortex", 42: "right cortex"}
MODELS = ("synthseg-v1", "synthseg-v2-robust")
MAX_AFFINE_RESIDUAL_MM = 0.005
DATASET_COMMIT = "c56285db15d8a814fdebaa68e66421d25eba6458"
MANIFEST = Path(__file__).resolve().parents[1] / "data" / "ultracortex_inputs.csv"


def reference_frame(image):
    """Return a shared orthogonal basis and the world origin of the reference grid."""
    spacing = native_spacing(image)
    linear = image.affine[:3, :3]
    u, _, vt = np.linalg.svd(linear / spacing)
    basis = u @ vt
    edge = image.affine[:3, 3] - basis @ (spacing / 2)
    return basis, edge


def align_lattice(image, basis, edge):
    """Express native voxels in the common basis by permuting and flipping array axes."""
    native_spacing(image)
    if len(image.shape) != 3 or not np.isfinite(image.affine).all():
        raise ValueError("Expected a 3-D labelled image with a finite affine.")
    directions = basis.T @ image.affine[:3, :3]
    permutation = np.abs(directions).argmax(axis=1)
    if len(set(permutation)) != 3:
        raise ValueError("The mask axes do not correspond to distinct reference axes.")
    aligned = directions[:, permutation]
    signed_steps = np.diag(aligned)
    spacing = np.abs(signed_steps)
    extent = np.asarray(image.shape)[permutation] - 0.5
    corners = np.array(list(product(*zip(np.full(3, -0.5), extent, strict=True))))
    residual = float(np.linalg.norm(corners @ (aligned - np.diag(signed_steps)).T, axis=1).max())
    if residual > MAX_AFFINE_RESIDUAL_MM:
        raise ValueError(f"Relative affine is outside the common-axis tolerance ({residual:.4g} mm).")
    arr = np.asanyarray(image.dataobj).transpose(permutation)
    translation = basis.T @ (image.affine[:3, 3] - edge)
    for axis in np.flatnonzero(signed_steps < 0):
        translation[axis] += signed_steps[axis] * (arr.shape[axis] - 1)
        arr = np.flip(arr, axis=axis)
    anchor = translation - spacing / 2
    return arr, anchor, spacing, residual


def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def verify_inputs(inputs):
    """Bind cohort membership and input bytes to the pinned OpenNeuro release."""
    grouped = {"image": {}, "expert": {}}
    suffixes = {"image": "_T1w.nii", "expert": "_seg.nii"}
    with MANIFEST.open(newline="", encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            role = row["role"]
            relative = Path(row["relative_path"])
            path = inputs.joinpath(*relative.parts[1:])
            case = path.name.removesuffix(suffixes[role])
            if row["openneuro_commit"] != DATASET_COMMIT or case in grouped[role]:
                raise ValueError(f"Unexpected provenance or duplicate manifest entry for {path}.")
            if path.stat().st_size != int(row["size_bytes"]) or digest(path) != row["sha256"]:
                raise ValueError(f"Input size or hash mismatch: {path}.")
            grouped[role][case] = (path, row["sha256"])
    if set(grouped["expert"]) != set(grouped["image"]) or len(grouped["expert"]) != COHORT_SIZE:
        raise ValueError(f"Expected matching identifiers for all {COHORT_SIZE} image-reference pairs.")
    return grouped


def evaluate_cohort(inputs, predictions, output):
    source = verify_inputs(inputs)
    output.mkdir(parents=True, exist_ok=True)
    rows, geometries = [], []
    for case, (ref_path, ref_digest) in sorted(source["expert"].items()):
        start = perf_counter()
        paths = [ref_path, *(predictions / model / f"{case}.nii.gz" for model in MODELS)]
        imgs = [nib.load(path) for path in paths]
        raw = nib.load(source["image"][case][0])
        if raw.shape != imgs[0].shape or not np.array_equal(raw.affine, imgs[0].affine):
            raise ValueError(f"T1 and reference geometries disagree for {case}.")
        basis, edge = reference_frame(imgs[0])
        lattices = [align_lattice(img, basis, edge) for img in imgs]
        r_values, r_origin, r_spacing, _ = lattices[0]
        if not np.allclose(r_origin, 0, atol=1e-10, rtol=0):
            raise ValueError(f"Reference lattice is not anchored at zero for {case}.")
        lattices[0] = (r_values, np.zeros(3), r_spacing, lattices[0][3])
        for role, path, img, (values, origin, spacing, residual) in zip(
            ("reference", *MODELS), paths, imgs, lattices, strict=True
        ):
            declared = img.header.get_xyzt_units()[0]
            if declared not in ("mm", "unknown"):
                raise ValueError(f"Unexpected length units ({declared}) for {case}, {role}.")
            if not np.issubdtype(values.dtype, np.integer):
                if not np.isfinite(values).all() or np.any(values != np.rint(values)):
                    raise ValueError(f"Non-integer or nonfinite hard labels in {case}, {role}.")
            if role != "reference" and np.allclose(spacing, r_spacing, atol=1e-3, rtol=0):
                raise ValueError(f"Prediction must have a different native spacing for {case}, {role}.")
            geometries.append(dict(case=case, role=role, file=path.name,
                                   sha256=ref_digest if role == "reference" else digest(path),
                                   t1_sha256=source["image"][case][1],
                                   original_shape=img.shape, aligned_shape=values.shape,
                                   native_affine_mm=img.affine.tolist(), aligned_origin_mm=origin.tolist(),
                                   aligned_spacing_mm=spacing.tolist(), affine_residual_mm=residual,
                                   header_spatial_unit=declared))
        for value, label in LABELS.items():
            ref, a, b = [crop(values == value, spacing, origin)
                         for values, origin, spacing, _ in lattices]
            if not ref.mask.any():
                raise ValueError(f"Missing manual label {label} for {case}.")
            rows.extend(compare(ref, a, b, "ultracortex", case, label, r_spacing, FAMILY_3D))
        print(f"UltraCortex {case} {perf_counter() - start:.1f}s", flush=True)
    if len(rows) != COHORT_SIZE * len(LABELS) * len(FAMILY_3D) * 4:
        raise RuntimeError("Missing reference/model/grid combinations in the external analysis.")
    score_file = output / "ultracortex_scores.csv"
    staged = score_file.with_suffix(".csv.tmp")
    with staged.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    staged.replace(score_file)
    (output / "ultracortex_geometry.json").write_text(json.dumps(geometries, indent=2) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", required=True, type=Path)
    parser.add_argument("--predictions", required=True, type=Path)
    parser.add_argument("--outputs", default=Path("outputs"), type=Path)
    args = parser.parse_args()
    evaluate_cohort(args.inputs, args.predictions, args.outputs)


if __name__ == "__main__":
    main()
