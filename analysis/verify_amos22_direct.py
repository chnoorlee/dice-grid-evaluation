"""Check two AMOS22 cases with direct physical intersections and center indexing."""

import argparse
import csv
from itertools import permutations, product
import json
from pathlib import Path
import re
from tempfile import NamedTemporaryFile

import nibabel as nib
import numpy as np

from verify_mindboggle_direct import Lattice, box_dice, center_dice, sha256


SPLITS = {"training": (200, "labelsTr"), "validation": (100, "labelsVa")}
ROLES = ("label", "totalseg", "swin")
LABELS = {
    "spleen": (1, 1, 1),
    "right kidney": (2, 2, 2),
    "left kidney": (3, 3, 3),
    "gallbladder": (4, 4, 4),
    "esophagus": (5, 15, 5),
    "liver": (6, 5, 6),
    "stomach": (7, 6, 7),
    "aorta": (8, 52, 8),
    "inferior vena cava": (9, 63, 9),
    "pancreas": (10, 7, 11),
    "right adrenal gland": (11, 8, 12),
    "left adrenal gland": (12, 9, 13),
}
PAIR_FIELDS = ("exact_a", "exact_b", "native_a", "native_b")
FAMILY_PHASES = set(product(("2x", "2x-2x-4x"), (0.125, 0.375, 0.625, 0.875)))
GEOMETRY_ATOL_MM = 0.005
SAMPLE_EDGE_ATOL_MM = 1e-10
DICE_ATOL = 1e-12


def study_inputs(lock_path, output_dir):
    """Require the frozen verifier and a successful merge of the same study."""
    source = Path(__file__)
    lock = json.loads(lock_path.read_bytes())
    for field, path in {
        "direct_verifier_sha256": source,
        "direct_helpers_sha256": source.with_name("verify_mindboggle_direct.py"),
        "protocol_sha256": source.with_name("external_protocol_amos22.md"),
    }.items():
        if lock.get(field) != sha256(path):
            raise ValueError(f"The study lock does not match the local {path.name}.")

    lock_hash = sha256(lock_path)
    receipt_path = output_dir / "amos22_merge_receipt.json"
    flow_path = output_dir / "amos22_flow.json"
    scores_path = output_dir / "amos22_scores.csv"
    receipt = json.loads(receipt_path.read_bytes())
    if receipt["identity"]["lock_sha256"] != lock_hash:
        raise ValueError("The merged cohort belongs to a different study lock.")
    output_hashes = {path.name: sha256(path) for path in (flow_path, scores_path)}
    if output_hashes != receipt["outputs_sha256"]:
        raise ValueError("The merged flow or scores differ from the merge receipt.")
    return json.loads(flow_path.read_bytes()), scores_path, {
        "lock_sha256": lock_hash,
        "merge_receipt_sha256": sha256(receipt_path),
        "merged_outputs_sha256": output_hashes,
    }


def select_cases(flow):
    """Choose cases and organs from qualification/presence before reading any scores."""
    cases = {item["case"]: item for item in flow}
    if len(cases) != len(flow) or any(item["split"] not in SPLITS for item in flow):
        raise ValueError("Merged flow has duplicate case IDs or an unexpected split.")
    selected = []
    for split, (count, _) in SPLITS.items():
        split_cases = sorted(case for case, item in cases.items() if item["split"] == split)
        if len(split_cases) != count:
            raise ValueError(f"Merged flow must contain all {count} {split} cases.")
        for case in split_cases:
            item = cases[case]
            if item["status"] != "geometry_qualified":
                continue
            organs = item["organs"]
            positive = sorted(name for name in LABELS if organs[name]["present"]["label"] is True)
            if positive:
                organ = positive[0]
                if organs[organ]["scored"] is not True:
                    raise ValueError(f"The first positive organ for {case} was not scored.")
                selected.append((item, organ))
                break
        else:
            raise ValueError(f"No geometry-qualified reference-positive case for {split}.")
    return selected


def reference_axes(image):
    """Recover the nearest orthogonal basis by the polar factor of its directions."""
    jacobian = image.affine[:3, :3]
    lengths = np.linalg.norm(jacobian, axis=0)
    if not (lengths > 0).all():
        raise ValueError("The reference affine has a collapsed direction.")
    directions = jacobian / lengths
    gram = directions.T @ directions
    if not np.allclose(gram, np.eye(3), rtol=0, atol=1e-5):
        raise ValueError("The reference affine is outside the orthogonality tolerance.")
    eigenvalues, eigenvectors = np.linalg.eigh(gram)
    return directions @ ((eigenvectors / np.sqrt(eigenvalues)) @ eigenvectors.T)


def model_grid(image, code, basis, world_center):
    """Project stored voxel boxes onto the common axes and orient their masks."""
    projected = basis.T @ image.affine[:3, :3]
    axes = range(3)
    order = max(permutations(axes), key=lambda p: np.abs(projected[axes, p]).sum())
    directed = projected[:, order]
    steps = np.diag(directed)
    spacing = np.abs(steps)
    if not (spacing > 0).all():
        raise ValueError("An aligned mask has a collapsed direction.")
    shape = np.asarray(image.shape)[list(order)]
    corners = np.asarray(list(product(*zip(np.full(3, -0.5), shape - 0.5, strict=True))))
    residual = float(np.linalg.norm(corners @ (directed - np.diag(steps)).T, axis=1).max())
    if residual > GEOMETRY_ATOL_MM:
        raise ValueError(f"A mask exceeds the shared-axis tolerance ({residual:.6g} mm).")

    mask = np.transpose(np.asanyarray(image.dataobj) == code, order)
    flip = steps < 0
    mask = np.flip(mask, tuple(np.flatnonzero(flip)))
    first_center = basis.T @ (image.affine[:3, 3] - world_center)
    first_center += np.where(flip, (shape - 1) * steps, 0)
    return Lattice(mask, first_center - spacing / 2, spacing), residual


def load_masks(item, organ, inputs, predictions):
    case = item["case"]
    if not re.fullmatch(r"amos_[0-9]{4}", case):
        raise ValueError(f"Invalid selected case ID {case!r}.")
    folder = SPLITS[item["split"]][1]
    relative_paths = [f"amos22/{folder}/{case}.nii.gz", *(f"{role}/{case}.nii.gz" for role in ROLES[1:])]
    images, hashes = [], {}
    for role, relative in zip(ROLES, relative_paths, strict=True):
        path = (inputs if role == "label" else predictions) / relative
        saved = item["files"][role]
        checksum = sha256(path)
        if saved["status"] != "valid" or saved["path"] != relative or saved["sha256"] != checksum:
            raise ValueError(f"{case} {role} does not match the valid mask in the merged flow.")
        image = nib.load(path)
        if (len(image.shape) != 3 or min(image.shape) <= 0 or not np.isfinite(image.affine).all()
                or image.header.get_xyzt_units()[0] not in ("unknown", "mm")):
            raise ValueError(f"The selected mask does not define a valid 3-D millimetre lattice: {path}.")
        images.append(image)
        hashes[role] = checksum

    basis = reference_axes(images[0])
    world_center = images[0].affine[:3, 3]
    grids, residuals = zip(*(model_grid(image, code, basis, world_center)
                            for image, code in zip(images, LABELS[organ], strict=True)), strict=True)
    if not grids[0].values.any():
        raise ValueError(f"The chosen reference organ is empty in {case}: {organ}.")
    if np.max(np.abs(grids[1].spacing - grids[2].spacing)) <= GEOMETRY_ATOL_MM:
        raise ValueError(f"The selected predictions for {case} fail the heterogrid criterion.")
    return list(grids), hashes, dict(zip(ROLES, residuals, strict=True))


def check_scores(scores_path, item, organ, grids):
    reference, *predictions = grids
    observed = [box_dice(reference, pred) for pred in predictions]
    observed.extend(center_dice(grids, (1, 1, 1), 0.0, edge_tolerance_mm=SAMPLE_EDGE_ATOL_MM))
    max_error = np.zeros(len(PAIR_FIELDS))
    checks = set()
    with scores_path.open(newline="", encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            if row["case"] != item["case"] or row["label"] != organ:
                continue
            key = (row["family"], float(row["phase"]))
            if row["dataset"] != "amos22" or row["split"] != item["split"] or key in checks:
                raise ValueError(f"Unexpected or repeated score row for {item['case']}, {organ}, {key}.")
            checks.add(key)
            differences = np.abs(np.asarray(observed) - [float(row[field]) for field in PAIR_FIELDS])
            if not np.all(differences <= DICE_ATOL):
                raise ValueError(f"Direct Dice disagrees for {item['case']}, {organ}, {key}: "
                                 f"{dict(zip(PAIR_FIELDS, differences, strict=True))}.")
            max_error = np.maximum(max_error, differences)
    if checks != FAMILY_PHASES:
        raise ValueError(f"The selected pair lacks the locked grid rows for {item['case']}, {organ}.")
    return (dict(zip(PAIR_FIELDS, observed, strict=True)),
            dict(zip(PAIR_FIELDS, max_error.tolist(), strict=True)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("lock", "inputs", "predictions", "outputs"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    flow, scores_path, identity = study_inputs(args.lock, args.outputs)
    samples = []
    for item, organ in select_cases(flow):
        grids, hashes, residuals = load_masks(item, organ, args.inputs, args.predictions)
        direct, error = check_scores(scores_path, item, organ, grids)
        samples.append({
            "case": item["case"], "split": item["split"], "organ": organ,
            "mask_sha256": hashes, "aligned_affine_residual_mm": residuals,
            "aligned_spacing_mm": {role: grid.spacing.tolist() for role, grid in zip(ROLES, grids, strict=True)},
            "direct_dice": direct, "max_absolute_error": error,
        })
    result = {
        "status": "pass", "identity": identity,
        "selection_rule": "First geometry-qualified case with a positive reference organ per split, "
                          "then the first positive reference organ, both in alphabetical order",
        "verification": "Direct physical voxel-box intersections and direct center indexing",
        "absolute_tolerance": DICE_ATOL, "sample_edge_tolerance_mm": SAMPLE_EDGE_ATOL_MM,
        "scores_per_sample": len(PAIR_FIELDS), "samples": samples,
    }
    output = args.outputs / "amos22_direct_check.json"
    stream = NamedTemporaryFile("w", encoding="utf-8", dir=args.outputs, delete=False)
    staged = Path(stream.name)
    try:
        with stream:
            json.dump(result, stream, allow_nan=False, indent=2)
            stream.write("\n")
        staged.replace(output)
    finally:
        staged.unlink(missing_ok=True)
    print(f"Checked {len(samples)} AMOS22 cases and wrote {output}.")


if __name__ == "__main__":
    main()
