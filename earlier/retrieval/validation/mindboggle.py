"""Evaluate the fixed SynthSeg v1 / FastSurferVINN pair on all Mindboggle-101 scans."""

import argparse
import csv
from hashlib import file_digest
import json
from pathlib import Path
from time import perf_counter

import nibabel as nib
import numpy as np

from evaluate import FAMILY_3D, compare, crop, native_spacing
from ultracortex import align_lattice, reference_frame


COHORT_SIZE = 101
EXCLUDED_CASES = ("Afterthought-1", "Twins-2-1", "Twins-2-2")
PAIRED_SIZE = COHORT_SIZE - len(EXCLUDED_CASES)
LEFT_CODES = (1002, 1003, 1005, 1006, 1007, 1008, 1009, 1010, 1011, 1012, 1013, 1014,
              1015, 1016, 1017, 1018, 1019, 1020, 1021, 1022, 1023, 1024, 1025, 1026,
              1027, 1028, 1029, 1030, 1031, 1034, 1035)
RIGHT_CODES = (2002, 2003, 2005, 2006, 2007, 2008, 2009, 2010, 2011, 2012, 2013, 2014,
               2015, 2016, 2017, 2018, 2019, 2020, 2021, 2022, 2023, 2024, 2025, 2026,
               2027, 2028, 2029, 2030, 2031, 2034, 2035)
LABELS = {"left cortex": LEFT_CODES, "right cortex": RIGHT_CODES}
CANDIDATE_LABELS = {"left cortex": 3, "right cortex": 42}
MODELS = ("synthseg-v1", "fastsurfer-vinn")
MAX_AFFINE_RESIDUAL_MM = 0.005
MANIFEST = Path(__file__).resolve().parents[1] / "data" / "mindboggle_inputs.csv"


def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def verify_inputs(inputs):
    """Bind cohort membership and input bytes to the pinned Mindboggle release."""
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
            if path.name != ("t1weighted.nii.gz" if role == "image" else "labels.DKT31.manual.nii.gz"):
                raise ValueError(f"Unexpected filename for {subject}, {role}: {path.name}.")
            grouped[role][subject] = (path, row["sha256"])
    if set(grouped["image"]) != set(grouped["label"]) or len(grouped["image"]) != COHORT_SIZE:
        raise ValueError(f"Expected matching identifiers for all {COHORT_SIZE} image-label pairs.")
    return grouped


def evaluate_cohort(inputs, predictions, output):
    source = verify_inputs(inputs)
    output.mkdir(parents=True, exist_ok=True)
    rows, geometries = [], []
    for subject, (ref_path, ref_digest) in sorted(source["label"].items()):
        if subject in EXCLUDED_CASES:
            print(f"Mindboggle {subject} excluded: rotated native frame", flush=True)
            continue
        start = perf_counter()
        paths = [ref_path, *(predictions / model / f"{subject}.nii.gz" for model in MODELS)]
        imgs = [nib.load(path) for path in paths]
        raw = nib.load(source["image"][subject][0])
        if raw.shape != imgs[0].shape or not np.allclose(raw.affine, imgs[0].affine, atol=1e-4, rtol=0):
            raise ValueError(f"T1 and reference geometries disagree for {subject}.")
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
                                   t1_sha256=source["image"][subject][1],
                                   original_shape=img.shape, aligned_shape=values.shape,
                                   native_affine_mm=img.affine.tolist(), aligned_origin_mm=origin.tolist(),
                                   aligned_spacing_mm=spacing.tolist(), affine_residual_mm=residual,
                                   header_spatial_unit=declared))
        for label, codes in LABELS.items():
            ref = crop(np.isin(lattices[0][0], codes), lattices[0][2])
            candidate = CANDIDATE_LABELS[label]
            a = crop(np.isin(lattices[1][0], candidate), lattices[1][2], lattices[1][1])
            b = crop(np.isin(lattices[2][0], candidate), lattices[2][2], lattices[2][1])
            if not ref.mask.any():
                raise ValueError(f"Missing manual label {label} for {subject}.")
            rows.extend(compare(ref, a, b, "mindboggle", subject, label, r_spacing, FAMILY_3D))
        print(f"Mindboggle {subject} {perf_counter() - start:.1f}s", flush=True)
    if len(rows) != PAIRED_SIZE * len(LABELS) * len(FAMILY_3D) * 4:
        raise RuntimeError("Missing reference/model/grid combinations in the external analysis.")
    score_file = output / "mindboggle_scores.csv"
    staged = score_file.with_suffix(".csv.tmp")
    with staged.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    staged.replace(score_file)
    (output / "mindboggle_geometry.json").write_text(json.dumps(geometries, indent=2) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", required=True, type=Path)
    parser.add_argument("--predictions", required=True, type=Path)
    parser.add_argument("--outputs", default=Path("outputs"), type=Path)
    args = parser.parse_args()
    evaluate_cohort(args.inputs, args.predictions, args.outputs)


if __name__ == "__main__":
    main()
