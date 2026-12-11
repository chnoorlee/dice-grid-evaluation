"""Cross-check interpolation and reproduce both historical hard scores for each selected CT."""

import argparse
import csv
import json
from pathlib import Path

import nibabel as nib
import numpy as np
from scipy.ndimage import map_coordinates
from score_field import (
    PROJECT,
    STRUCTURES,
    align_lattice,
    annotation_geometry,
    crop,
    digest,
    exact_dice,
    interpolate_counts,
    normalized_argmax,
    reference_frame,
)
from evaluate import enclosing_grid
from geometry import center_dice, sample
from stage import TARGETS


def interpolation_check():
    random = np.random.default_rng(20261209)
    records = []
    for dtype in (np.float16, np.float32):
        fields = random.normal(size=(6, 5, 4, 3)).astype(dtype)
        # Include exact ties and cases in which every corner has the same winner.
        fields[:, 0:2] = np.asarray([3.0, 3.0, 1.0, 1.0, 0.0, 0.0], dtype=dtype)[:, None, None, None]
        coords = tuple(np.linspace(0.0, n - 1.0, 9) for n in fields.shape[1:])
        near = tuple(np.floor(x + 0.5).astype(int) for x in coords)
        valid = tuple(np.ones(x.size, bool) for x in coords)
        mesh = np.stack(np.meshgrid(*coords, indexing="ij"))
        w, d = normalized_argmax(fields)
        ref = random.integers(0, 6, size=mesh.shape[1:], dtype=np.uint8)
        args = (w, d, coords, near, valid, ref, np.arange(6))
        if dtype == np.float16:
            lut = np.arange(65536, dtype=np.uint16).view(np.float16).astype(np.float32)
            actual = interpolate_counts(fields.view(np.uint16), *args, lut)
        else:
            actual = interpolate_counts(fields, *args)
        f64 = fields.astype(np.float64)
        # Direct, independent all-channel interpolator without the unanimity shortcut.
        from scipy.special import softmax

        truth = [
            w[np.ix_(*near)],
            *[
                np.stack([map_coordinates(c, mesh, order=1, mode="nearest") for c in arr]).argmax(0)
                for arr in (softmax(f64, axis=0), f64)
            ],
        ]
        for m, labels in enumerate(truth):
            for c in range(6):
                expected = [(labels == c).sum(), ((labels == c) & (ref == c)).sum()]
                if not np.array_equal(expected, actual[m, c]):
                    raise ValueError("Disagreement with SciPy interpolation")
        records.append(
            {"dtype": np.dtype(dtype).name, "target_centers": int(ref.size), "classes": 6, "methods": 3}
        )
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    args = parser.parse_args()
    controls = interpolation_check()
    with (PROJECT / "outputs/amos22_run/amos22_scores.csv").open(newline="") as f:
        rows = {
            (r["case"], r["label"]): r
            for r in csv.DictReader(f)
            if r["family"] == "2x" and r["phase"] == "0.125" and r["case"] in TARGETS
        }
    inputs = {
        r["case"]: r
        for r in json.loads((PROJECT / "outputs/amos22_run/amos22_inputs.json").read_bytes())
        if r["role"] == "label"
    }
    pred = {
        (r["case"], r["model"]): r
        for r in json.loads((PROJECT / "outputs/amos22_run/amos22_predictions.json").read_bytes())
    }
    errors = []
    for case in TARGETS:
        sources = [
            (args.cache / "raw", inputs[case]),
            *((args.cache / "predictions", pred[case, m]) for m in ("totalseg", "swin")),
        ]
        imgs = []
        for root, r in sources:
            p = root / r["path"]
            if digest(p) != r["sha256"]:
                raise ValueError("Archived source mismatch")
            imgs.append(nib.load(p))
        b, e = reference_frame(imgs[0])
        arrays = [align_lattice(im, b, e) for im in imgs]
        largest = 0.0
        largest_annotation = 0.0
        aligned_ref, ref_origin, ref_step, _ = arrays[0]
        mapped_counts = {}
        for model, (archived, origin, step, _) in enumerate(arrays[1:], start=1):
            ref_ext, _, nearest, valid = annotation_geometry(
                aligned_ref, ref_origin, ref_step, origin, step, archived.shape
            )
            # Sample the SHA-verified archived labels using exactly the physical
            # coordinates fed to the replay scorer, separate from the cropped sampler.
            clipped = [np.clip(axis, 0, n - 1) for axis, n in zip(nearest, archived.shape)]
            labels = archived[np.ix_(*clipped)]
            labels[~valid[0], :, :] = 0
            labels[:, ~valid[1], :] = 0
            labels[:, :, ~valid[2]] = 0
            for organ, codes in STRUCTURES.items():
                if (case, organ) in rows:
                    refmask = ref_ext == codes[0]
                    predmask = labels == codes[model]
                    mapped_counts[model, organ] = (
                        2.0 * np.count_nonzero(refmask & predmask) / (refmask.sum() + predmask.sum())
                    )
            del labels, ref_ext
        for organ, codes in STRUCTURES.items():
            if (case, organ) not in rows:
                continue
            row = rows[case, organ]
            grids = [crop(a == code, s, o) for (a, o, s, _), code in zip(arrays, codes)]
            origin, shape = enclosing_grid(grids, grids[0].spacing, 0.0)
            snaps = [sample(g, origin, grids[0].spacing, shape, edge_tolerance_mm=1e-10) for g in grids]
            for i, suffix in enumerate("ab", start=1):
                diffs = [
                    abs(exact_dice(grids[0], grids[i]) - float(row["exact_" + suffix])),
                    abs(center_dice(snaps[0], snaps[i]) - float(row["native_" + suffix])),
                ]
                largest = max(largest, *diffs)
                largest_annotation = max(
                    largest_annotation, abs(mapped_counts[i, organ] - float(row["native_" + suffix]))
                )
        if max(largest, largest_annotation) > 1e-10:
            raise ValueError(f"Original Dice mismatch: {case}")
        errors.append(
            {
                "case": case,
                "largest_archived_dice_error": largest,
                "largest_replay_coordinates_archived_nearest_error": largest_annotation,
            }
        )
    n = len(rows)
    out = {
        "reference_positive_organs": n,
        "archived_scores_checked": 4 * n,
        "replay_coordinates_archived_nearest_scores_checked": 2 * n,
        "archived_case_controls": errors,
        "independent_interpolation_controls": controls,
    }
    (Path(__file__).parent / "results" / "control_checks.json").write_text(
        json.dumps(out, indent=2) + "\n", encoding="utf-8"
    )
    print("Verified", 4 * n, "archived Dice values and all interpolation controls")


if __name__ == "__main__":
    main()
