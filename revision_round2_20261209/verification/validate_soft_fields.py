"""Independent synthetic check of the native AMOS field scorer; no patient inputs."""

import csv
from hashlib import sha256
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from unittest.mock import patch

import nibabel as nib
import numpy as np
import scipy
from scipy.ndimage import map_coordinates
from scipy.special import softmax

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "amos"))
import score_field as scorer


def write_nifti(path, data, affine):
    image = nib.Nifti1Image(data, affine)
    image.header.set_xyzt_units("mm")
    nib.save(image, path)


def intersect_boxes(reference, native, ref_aff, pred_aff):
    """Direct all-pairs axis-aligned intersections in physical RAS coordinates."""
    ref_centers = nib.affines.apply_affine(ref_aff, np.argwhere(reference))
    pred_centers = nib.affines.apply_affine(pred_aff, np.argwhere(native))
    ref_half = np.abs(ref_aff[:3, :3]).sum(axis=1) / 2
    pred_half = np.abs(pred_aff[:3, :3]).sum(axis=1) / 2
    left = np.maximum(ref_centers[:, None] - ref_half, pred_centers - pred_half)
    right = np.minimum(ref_centers[:, None] + ref_half, pred_centers + pred_half)
    intersection = np.maximum(right - left, 0).prod(axis=2).sum()
    mass = len(ref_centers) * np.prod(2 * ref_half) + len(pred_centers) * np.prod(
        2 * pred_half
    )
    return 2 * intersection / mass


def oracle(fields, reference, ref_aff, pred_aff):
    """Evaluate a deliberately oversized target grid with SciPy in physical space."""
    # RAS-increasing model and reference axes here establish the half-open cell convention.
    border = 12
    grid = np.indices(np.array(reference.shape) + 2 * border).reshape(3, -1).T - border
    world = nib.affines.apply_affine(ref_aff, grid)
    # Subtract before division so exact fractional grid boundaries stay representable.
    xyz = (world - pred_aff[:3, 3]) / pred_aff.diagonal()[:3]
    nearest = np.floor(xyz + 0.5).astype(int)
    shape = np.array(fields.shape[1:])
    valid = ((nearest >= 0) & (nearest < shape)).all(axis=1)
    xyz, nearest, grid = xyz[valid], nearest[valid], grid[valid]
    assert (grid.min(axis=0) > -border).all() and (
        grid.max(axis=0) < np.array(reference.shape) + border - 1
    ).all()
    inside = ((grid >= 0) & (grid < reference.shape)).all(axis=1)
    manual = np.zeros(len(grid), dtype=reference.dtype)
    manual[inside] = reference[tuple(grid[inside].T)]
    fields = fields.astype(np.float64)

    def evaluate(channels):
        sampled = [
            map_coordinates(channel, xyz.T, order=1, mode="nearest", prefilter=False)
            for channel in channels
        ]
        return np.argmax(sampled, axis=0)

    nearest_label = np.argmax(fields, axis=0)[tuple(nearest.T)]
    probability = evaluate(softmax(fields, axis=0))
    logit = evaluate(fields)
    return (
        manual,
        (nearest_label, probability, logit),
        {
            "valid_centers": len(manual),
            "valid_beyond_annotation_array": int((~inside).sum()),
            "source_edge_clamping_sites": int(
                ((xyz < 0) | (xyz > shape - 1)).any(axis=1).sum()
            ),
            "nearest_probability_disagreements": int(
                (nearest_label != probability).sum()
            ),
            "probability_logit_disagreements": int((logit != probability).sum()),
        },
    )


def fixture(model):
    rng = np.random.default_rng(12209)
    channels, pos = (14, 2) if model == "swin" else (118, 1)
    codes = {organ: value[pos] for organ, value in scorer.STRUCTURES.items()}
    passive = next(i for i in reversed(range(1, channels)) if i not in codes.values())
    fields = rng.normal(-5, 0.25, size=(channels, 5, 4, 3)).astype(np.float32)
    for c in [0, *codes.values(), passive]:
        fields[c] = rng.normal(0, 1.8, size=fields.shape[1:])
    # Identical neighboring foreground, background and non-target scores force exact ties.
    fields[:, :2, :2, :2] = -6
    fields[[0, 1, passive], :2, :2, :2] = 3
    # The fixed candidate loses at both endpoints but wins interpolated logits at midpoint.
    fields[:, 3:5, :2, :2] = -6
    fields[2, 3:5, :2, :2] = 3
    fields[passive, 3, :2, :2] = 4.25
    fields[1, 4, :2, :2] = 4
    ref = rng.integers(0, 13, size=(7, 7, 5), dtype=np.uint8)
    ref_aff = np.diag([0.5, 0.5, 0.5, 1])
    pred_aff = np.diag([1.0, 2.0, 1.5, 1])
    pred_aff[:3, 3] = [0.5, -1.5, 0.25]
    if model == "totalseg":
        fields = fields.astype(np.float16)
    return fields, ref, ref_aff, pred_aff, codes, passive


def check(model, folder):
    fields, ref, ra, pa, codes, passive = fixture(model)
    manual, sampled, stats = oracle(fields, ref, ra, pa)
    assert all(stats.values())
    winner = np.argmax(fields, axis=0).astype(np.uint8)
    predicted, logden = scorer.normalized_argmax(fields)
    np.testing.assert_array_equal(winner, predicted)
    counts = scorer.counts_on_annotation(
        fields,
        predicted,
        logden,
        ref,
        ra[:3, 3] - ra.diagonal()[:3] / 2,
        ra.diagonal()[:3],
        pa[:3, 3] - pa.diagonal()[:3] / 2,
        pa.diagonal()[:3],
        codes,
    )
    for method, labels in enumerate(sampled):
        np.testing.assert_array_equal(
            counts[method, :, 0], np.bincount(labels, minlength=len(fields))
        )
        for organ, code in codes.items():
            assert counts[method, code, 1] == np.count_nonzero(
                (labels == code) & (manual == scorer.STRUCTURES[organ][0])
            )
        assert np.any(labels == passive) and np.any(labels == 0)
    stats["non_target_channel"] = passive
    stats["source_tie_winner"] = int(predicted[0, 0, 0])
    stats["native_score_dtype"] = str(fields.dtype)
    stats["class_count"] = len(fields)
    expected = {}
    for organ, code in codes.items():
        token = scorer.STRUCTURES[organ][0]
        reference = ref == token
        values = [
            2
            * np.count_nonzero((labels == code) & (manual == token))
            / (reference.sum() + (labels == code).sum())
            for labels in sampled
        ]
        expected[organ] = dict(zip(("nearest", "probability", "logit"), values))
        expected[organ]["native"] = intersect_boxes(reference, winner == code, ra, pa)

    # Encode the same field with a source-axis swap and two flips. The reference stays RAS.
    orientation = np.array([[1, -1], [2, 1], [0, -1]])
    rotated = np.stack(
        [nib.orientations.apply_orientation(c, orientation) for c in fields]
    )
    raw_aff = pa @ nib.orientations.inv_ornt_aff(orientation, winner.shape)
    ref_path, pred_path = folder / "ref.nii", folder / "model.nii"
    write_nifti(ref_path, ref, ra)
    write_nifti(pred_path, rotated.argmax(0).astype(np.uint8), raw_aff)
    store = folder / "outputs" / "amos22_run"
    store.mkdir(parents=True, exist_ok=True)
    for path, ledger, role in (
        (ref_path, "amos22_inputs", {"role": "label"}),
        (pred_path, "amos22_predictions", {"model": model}),
    ):
        (store / (ledger + ".json")).write_text(
            json.dumps(
                [
                    {
                        "case": "toy",
                        **role,
                        "sha256": sha256(path.read_bytes()).hexdigest(),
                    }
                ]
            )
        )
    suffix = "b" if model == "swin" else "a"
    with (store / "amos22_scores.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(
            stream,
            fieldnames=[
                "case",
                "family",
                "phase",
                "label",
                "native_" + suffix,
                "exact_" + suffix,
            ],
        )
        writer.writeheader()
        for organ, row in expected.items():
            writer.writerow(
                {
                    "case": "toy",
                    "family": "2x",
                    "phase": "0.125",
                    "label": organ,
                    "native_" + suffix: row["nearest"],
                    "exact_" + suffix: row["native"],
                }
            )
    with patch.object(scorer, "PROJECT", folder):
        result = scorer.score_field(
            rotated,
            raw_aff,
            pred_path,
            ref_path,
            codes,
            model,
            "toy",
            folder / "result.json",
        )
    assert result["native_argmax_mismatch_voxels"] == 0
    maximum = max(
        abs(result["scores"][organ][name] - value)
        for organ, row in expected.items()
        for name, value in row.items()
    )
    assert maximum < 1e-12
    stats["organ_score_comparisons"] = sum(len(row) for row in expected.values())
    stats["maximum_absolute_score_error"] = maximum
    # Equal endpoint peaks in opposing channels create a mathematical interpolant
    # tie. Different summation orders can place one score a last bit higher.
    fields[passive, 3, :2, :2] = 4
    _, symmetric_labels, _ = oracle(fields, ref, ra, pa)
    symmetric_counts = scorer.counts_on_annotation(
        fields,
        *scorer.normalized_argmax(fields),
        ref,
        ra[:3, 3] - ra.diagonal()[:3] / 2,
        ra.diagonal()[:3],
        pa[:3, 3] - pa.diagonal()[:3] / 2,
        pa.diagonal()[:3],
        codes
    )
    stats["separate_symmetric_endpoint_stress_histogram_half_l1"] = {
        name: int(
            np.abs(
                symmetric_counts[m, :, 0] - np.bincount(labels, minlength=len(fields))
            ).sum()
            // 2
        )
        for m, (name, labels) in enumerate(
            zip(("nearest", "probability", "logit"), symmetric_labels)
        )
    }
    return stats


def main():
    with TemporaryDirectory() as temp:
        result = {model: check(model, Path(temp)) for model in ("swin", "totalseg")}
    receipt = {
        "fixture": "deterministic synthetic multiclass logits; no patient inputs",
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "nibabel": nib.__version__,
        "results": result,
    }
    (HERE / "soft_field_validation.json").write_text(
        json.dumps(receipt, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(receipt, indent=2))


if __name__ == "__main__":
    main()
