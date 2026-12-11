"""Score genuine native network fields on the frozen AMOS reference lattice."""

import csv
import json
from pathlib import Path
import sys

import nibabel as nib
import numpy as np
from numba import njit

PROJECT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT / "analysis"))
from amos22 import STRUCTURES
from evaluate import crop
from geometry import exact_dice
from ultracortex import align_lattice, digest, reference_frame


@njit
def interpolate_counts(fields, winner, logden, coords, nearest, valid, ref, ref_labels, half_lookup=None):
    """A common corner argmax wins both convex interpolants at that position."""
    counts = np.zeros((3, fields.shape[0], 2), np.int64)
    for i in range(coords[0].size):
        for j in range(coords[1].size):
            for k in range(coords[2].size):
                if not (valid[0][i] and valid[1][j] and valid[2][k]):
                    continue
                x, y, z = coords[0][i], coords[1][j], coords[2][k]
                x0, y0, z0 = int(x), int(y), int(z)
                xs = ((x0, 1.0 - (x - x0)), (min(x0 + 1, fields.shape[1] - 1), x - x0))
                ys = ((y0, 1.0 - (y - y0)), (min(y0 + 1, fields.shape[2] - 1), y - y0))
                zs = ((z0, 1.0 - (z - z0)), (min(z0 + 1, fields.shape[3] - 1), z - z0))
                hard = winner[nearest[0][i], nearest[1][j], nearest[2][k]]
                same = True
                for xx, wx in xs:
                    for yy, wy in ys:
                        for zz, wz in zs:
                            if wx * wy * wz and winner[xx, yy, zz] != hard:
                                same = False
                logwinner, probwinner = hard, hard
                if not same:
                    bestlog, bestprob = -np.inf, -np.inf
                    for c in range(fields.shape[0]):
                        li, pi = 0.0, 0.0
                        for xx, wx in xs:
                            for yy, wy in ys:
                                for zz, wz in zs:
                                    w = wx * wy * wz
                                    raw = fields[c, xx, yy, zz]
                                    v = (
                                        np.float64(raw)
                                        if half_lookup is None
                                        else np.float64(half_lookup[int(raw)])
                                    )
                                    li += w * v
                                    pi += w * np.exp(v - logden[xx, yy, zz])
                        if li > bestlog:
                            bestlog, logwinner = li, c
                        if pi > bestprob:
                            bestprob, probwinner = pi, c
                for m, label in enumerate((np.int64(hard), np.int64(probwinner), np.int64(logwinner))):
                    counts[m, label, 0] += 1
                    if ref_labels[label] == ref[i, j, k]:
                        counts[m, label, 1] += 1
    return counts


def normalized_argmax(fields):
    maxima = np.full(fields.shape[1:], -np.inf, fields.dtype)
    winner = np.zeros(maxima.shape, np.uint8)
    for c, channel in enumerate(fields):
        if not np.isfinite(channel).all():
            raise ValueError("Non-finite native logits")
        improve = channel > maxima
        maxima[improve] = channel[improve]
        winner[improve] = c
    logden = np.zeros(maxima.shape, np.float64)
    for channel in fields:
        logden += np.exp(channel.astype(np.float64) - maxima)
    np.log(logden, out=logden)
    logden += maxima
    return winner, logden


def annotation_geometry(ref, ref_origin, ref_step, origin, step, source_shape):
    # Preserve the phase beyond the acquired annotation FOV (background extension).
    start = np.minimum(0, np.floor((origin - ref_origin) / ref_step).astype(int))
    end = np.maximum(
        ref.shape, np.ceil((origin + step * np.asarray(source_shape) - ref_origin) / ref_step).astype(int)
    )
    ref_ext = np.pad(ref, tuple(zip(-start, end - ref.shape)))
    centers = [ref_origin[d] + (np.arange(start[d], end[d]) + 0.5) * ref_step[d] for d in range(3)]
    edges = [(centers[d] - origin[d]) / step[d] for d in range(3)]
    nearest = [
        np.floor(np.where(np.abs(t - np.rint(t)) * step[d] <= 1e-10, np.rint(t), t)).astype(int)
        for d, t in enumerate(edges)
    ]
    valid = [(i >= 0) & (i < source_shape[d]) for d, i in enumerate(nearest)]
    coords = [np.clip(t - 0.5, 0, source_shape[d] - 1) for d, t in enumerate(edges)]
    return ref_ext, tuple(coords), tuple(nearest), tuple(valid)


def counts_on_annotation(fields, winner, logden, ref, ref_origin, ref_step, origin, step, codes):
    ref_ext, coords, nearest, valid = annotation_geometry(
        ref, ref_origin, ref_step, origin, step, winner.shape
    )
    ref_labels = np.full(fields.shape[0], -1, np.int16)
    for organ, code in codes.items():
        ref_labels[code] = STRUCTURES[organ][0]
    # Numba has no native binary16 arrays. This lossless lookup decodes the 65,536
    # binary16 bit patterns without a multi-gigabyte float32 volume copy.
    if fields.dtype == np.float16:
        lookup = np.arange(65536, dtype=np.uint16).view(np.float16).astype(np.float32)
        return interpolate_counts(
            fields.view(np.uint16), winner, logden, coords, nearest, valid, ref_ext, ref_labels, lookup
        )
    return interpolate_counts(fields, winner, logden, coords, nearest, valid, ref_ext, ref_labels)


def score_field(
    logits, affine, original_mask_path, reference_path, organ_codes, model_name, case, output_path
):
    """Verify source identity and compute historical-control and matched-replay scores."""
    output_path = Path(output_path)
    original_mask_path, reference_path = Path(original_mask_path), Path(reference_path)
    original, reference = nib.load(original_mask_path), nib.load(reference_path)
    for path, ledger, key, value in (
        (reference_path, "amos22_inputs.json", "role", "label"),
        (original_mask_path, "amos22_predictions.json", "model", model_name),
    ):
        (rec,) = (
            r
            for r in json.loads((PROJECT / "outputs/amos22_run" / ledger).read_bytes())
            if r["case"] == case and r[key] == value
        )
        if digest(path) != rec["sha256"]:
            raise ValueError(f"Source verification failed for {path}")
    fields = np.asarray(logits)
    if (
        fields.dtype not in (np.float16, np.float32, np.float64)
        or fields.ndim != 4
        or fields.shape[1:] != original.shape
    ):
        raise ValueError("Require floating-point, channel-first native fields of archived shape")
    if fields.shape[0] != {"swin": 14, "totalseg": 118}[model_name]:
        raise ValueError("Unexpected vocabulary")
    if not np.allclose(affine, original.affine, rtol=0, atol=1e-4):
        raise ValueError("Native affine disagrees with archive")
    if organ_codes != {n: codes[{"swin": 2, "totalseg": 1}[model_name]] for n, codes in STRUCTURES.items()}:
        raise ValueError("Unexpected AMOS organ mapping")
    with (PROJECT / "outputs/amos22_run/amos22_scores.csv").open(newline="") as stream:
        prior = {
            r["label"]: r
            for r in csv.DictReader(stream)
            if r["case"] == case and r["family"] == "2x" and r["phase"] == "0.125"
        }
    basis, edge = reference_frame(reference)
    ref, ref_origin, ref_step, _ = align_lattice(reference, basis, edge)
    archived, origin, step, _ = align_lattice(original, basis, edge)
    directions = basis.T @ original.affine[:3, :3]
    perm = np.abs(directions).argmax(axis=1)
    fields = fields.transpose((0, *(perm + 1)))
    for axis in np.flatnonzero(np.diag(directions[:, perm]) < 0):
        fields = np.flip(fields, axis=axis + 1)
    winner, logden = normalized_argmax(fields)
    ndiff = int(np.count_nonzero(archived != winner))
    counts = counts_on_annotation(
        fields, winner, logden, ref, ref_origin, ref_step, origin, step, organ_codes
    )
    results = {}
    suffix = {"totalseg": "a", "swin": "b"}[model_name]
    for organ, row in prior.items():
        p, r = organ_codes[organ], STRUCTURES[organ][0]
        ref_mask = ref == r
        ref_count = int(ref_mask.sum())
        native = exact_dice(crop(ref_mask, ref_step, ref_origin), crop(winner == p, step, origin))
        baseline, old_exact = float(row["native_" + suffix]), float(row["exact_" + suffix])
        values = {
            key: float(2.0 * counts[m, p, 1] / (ref_count + counts[m, p, 0]))
            for m, key in enumerate(("nearest", "probability", "logit"))
        }
        if ndiff == 0 and max(abs(values["nearest"] - baseline), abs(native - old_exact)) > 1e-10:
            raise ValueError(f"Native or center Dice failed archive replay for {case} {organ}")
        results[organ] = {
            "native": native,
            "archived_native": old_exact,
            "archived_nearest": baseline,
            **values,
        }
    result = {
        "case": case,
        "model": model_name,
        "native_argmax_mismatch_voxels": ndiff,
        "native_voxels": int(winner.size),
        "archived_native_mask_sha256": digest(original_mask_path),
        "reference_sha256": digest(reference_path),
        "scores": results,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temp = output_path.with_suffix(".partial")
    temp.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    temp.replace(output_path)
    return result
