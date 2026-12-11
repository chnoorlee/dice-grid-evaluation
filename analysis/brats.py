"""Evaluate the fixed HD-GLIO / nnU-Net pair on MSD Task01 brain tumours."""

import argparse
import csv
from hashlib import file_digest
import json
from pathlib import Path
from time import perf_counter

import nibabel as nib
import numpy as np

from evaluate import FAMILY_3D, compare, crop
from ultracortex import align_lattice, reference_frame


COHORT_SIZE = 97
LABELS = {
    "whole tumor": (1, 2, 3),
    "enhancing tumor": (3,),
}
CANDIDATE_CODES = {
    "whole tumor": {"hdglio": (2, 4), "nnunet": (1, 2, 4)},
    "enhancing tumor": {"hdglio": (4,), "nnunet": (4,)},
}
MODELS = ("hdglio", "nnunet")
MAX_AFFINE_RESIDUAL_MM = 0.005
MANIFEST = Path(__file__).resolve().parents[1] / "data" / "brats_inputs.csv"


def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def verify_inputs(inputs):
    """Bind cohort membership and input bytes to the pinned MSD snapshot."""
    grouped = {"image": {}, "label": {}}
    with MANIFEST.open(newline="", encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            role = row["role"]
            if role not in grouped:
                raise ValueError(f"Unexpected role {role} in the input manifest.")
            path = inputs.joinpath(*Path(row["relative_path"]).parts)
            subject = row["subject"]
            if subject in grouped[role]:
                raise ValueError(f"Duplicate manifest entry for {subject}, {role}.")
            if path.stat().st_size != int(row["size_bytes"]) or digest(path) != row["sha256"]:
                raise ValueError(f"Input size or hash mismatch: {path}.")
            grouped[role][subject] = (path, row["sha256"])
    if set(grouped["image"]) != set(grouped["label"]) or len(grouped["image"]) != COHORT_SIZE:
        raise ValueError(f"Expected matching identifiers for all {COHORT_SIZE} image-label pairs.")
    return grouped


def evaluate_cohort(inputs, predictions, output):
    source = verify_inputs(inputs)
    output.mkdir(parents=True, exist_ok=True)
    rows, geometries = [], []
    for subject, (ref_path, ref_digest) in sorted(source["label"].items()):
        start = perf_counter()
        paths = [ref_path, *(predictions / model / f"{subject}.nii.gz" for model in MODELS)]
        imgs = [nib.load(path) for path in paths]
        raw = nib.load(source["image"][subject][0])
        if raw.shape[:3] != imgs[0].shape or not np.allclose(raw.affine, imgs[0].affine, atol=1e-4, rtol=0):
            raise ValueError(f"Image and reference geometries disagree for {subject}.")
        basis, edge = reference_frame(imgs[0])
        lattices = [align_lattice(img, basis, edge) for img in imgs]
        r_values, r_origin, r_spacing, _ = lattices[0]
        if not np.allclose(r_origin, 0, atol=1e-10, rtol=0):
            raise ValueError(f"Reference lattice is not anchored at zero for {subject}.")
        lattices[0] = (r_values, np.zeros(3), r_spacing, lattices[0][3])
        for role, path, img, (values, origin, spacing, residual) in zip(
            ("reference", *MODELS), paths, imgs, lattices, strict=True
        ):
            declared = img.header.get_xyzt_units()[0]
            if declared not in ("mm", "unknown"):
                raise ValueError(f"Unexpected length units ({declared}) for {subject}, {role}.")
            if not np.issubdtype(values.dtype, np.integer):
                if not np.isfinite(values).all() or np.any(values != np.rint(values)):
                    raise ValueError(f"Non-integer or nonfinite hard labels in {subject}, {role}.")
            geometries.append(dict(case=subject, role=role, file=path.name,
                                   sha256=ref_digest if role == "reference" else digest(path),
                                   image_sha256=source["image"][subject][1],
                                   original_shape=img.shape, aligned_shape=values.shape,
                                   native_affine_mm=img.affine.tolist(), aligned_origin_mm=origin.tolist(),
                                   aligned_spacing_mm=spacing.tolist(), affine_residual_mm=residual,
                                   header_spatial_unit=declared))
        for label, ref_codes in LABELS.items():
            ref = crop(np.isin(lattices[0][0], ref_codes), lattices[0][2])
            a = crop(np.isin(lattices[1][0], CANDIDATE_CODES[label][MODELS[0]]),
                     lattices[1][2], lattices[1][1])
            b = crop(np.isin(lattices[2][0], CANDIDATE_CODES[label][MODELS[1]]),
                     lattices[2][2], lattices[2][1])
            rows.extend(compare(ref, a, b, "brats", subject, label, r_spacing, FAMILY_3D))
        print(f"BraTS {subject} {perf_counter() - start:.1f}s", flush=True)
    if len(rows) != COHORT_SIZE * len(LABELS) * len(FAMILY_3D) * 4:
        raise RuntimeError("Missing reference/model/grid combinations in the external analysis.")
    score_file = output / "brats_scores.csv"
    staged = score_file.with_suffix(".csv.tmp")
    with staged.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    staged.replace(score_file)
    (output / "brats_geometry.json").write_text(json.dumps(geometries, indent=2) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", required=True, type=Path)
    parser.add_argument("--predictions", required=True, type=Path)
    parser.add_argument("--outputs", default=Path("outputs"), type=Path)
    args = parser.parse_args()
    evaluate_cohort(args.inputs, args.predictions, args.outputs)


if __name__ == "__main__":
    main()
