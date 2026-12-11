"""Replay the three excluded Mindboggle volumes using the archived hard masks."""

import argparse
import csv
import hashlib
import json
import shutil
import tarfile
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory

import nibabel as nib
import numba
import numpy as np

from oblique_bounds import dice_bounds, rational_map


CASES = ("Afterthought-1", "Twins-2-1", "Twins-2-2")
MODELS = ("synthseg-v1", "fastsurfer-vinn")
LEFT_CODES = (1002, 1003, *range(1005, 1032), 1034, 1035)
HERE = Path(__file__).resolve().parent
STRICT = .005 + 1e-9  # Historical deadband plus numerical decision tolerance.


def read_inputs(project, temp):
    with (project / "data/mindboggle_inputs.csv").open() as stream:
        raw = {r["relative_path"]: r["sha256"] for r in csv.DictReader(stream) if r["subject"] in CASES}
    preds = {}
    for line in (project / "outputs/mindboggle_run/predictions.sha256").read_text().splitlines():
        digest, name = line.split()
        name = name.removeprefix("./")
        if name in {f"{model}/{case}.nii.gz" for model in MODELS for case in CASES}:
            preds[name] = digest
    if len(raw) != 6 or len(preds) != 6:
        raise ValueError("Incomplete project input manifests")
    archives = [(project / "work_v2/mindboggle_raw/Extra-18_volumes.tar.gz", raw),
                (project / "outputs/mindboggle_run/mindboggle_native_predictions.tar.gz", preds)]
    for archive, manifest in archives:
        seen = set()
        with tarfile.open(archive, "r|gz") as tar:
            for member in tar:
                name = member.name.removeprefix("./")
                if member.isfile() and name in manifest:
                    if name in seen:
                        raise ValueError(f"Duplicate input {name}")
                    dest = temp / name
                    dest.parent.mkdir(exist_ok=True, parents=True)
                    with tar.extractfile(member) as src, dest.open("wb") as out:
                        shutil.copyfileobj(src, out)
                    with dest.open("rb") as src:
                        if hashlib.file_digest(src, "sha256").hexdigest() != manifest[name]:
                            raise ValueError(f"Input hash mismatch for {name}")
                    seen.add(name)
        if seen != set(manifest):
            raise ValueError(f"Missing archive members {set(manifest) - seen}")
    return raw | preds


def check_values(image):
    data = np.asanyarray(image.dataobj)
    if data.ndim != 3 or image.header.get_xyzt_units()[0] not in ("mm", "unknown"):
        raise ValueError("Invalid NIfTI shape or spatial units")
    if not np.issubdtype(data.dtype, np.integer):
        if not np.isfinite(data).all() or np.any(data != np.rint(data)):
            raise ValueError("Non-integral labels")
    return data


def gather(mask, idx):
    valid = np.all((idx >= 0) & (idx < mask.shape), axis=1)
    values = np.zeros(len(idx), dtype=bool)
    values[valid] = mask[tuple(idx[valid].T)]
    return values


def sampled_dice(ref, ref_aff, pred, pred_aff):
    # Cover the entire reference foreground and all target foreground cells
    # on the infinite extension of the reference lattice.
    fg = np.argwhere(pred)
    if not len(fg):
        return 0. if ref.any() else 1.
    p2r = np.array(rational_map(pred_aff, ref_aff), dtype=float)[:3]
    r2p = np.array(rational_map(ref_aff, pred_aff), dtype=float)[:3]
    corners = np.array(list(product(*zip(fg.min(0) - .5, fg.max(0) + .5))))
    corners = corners @ p2r[:, :3].T + p2r[:, 3]
    lo = np.floor(corners.min(0)).astype(int) - 1
    hi = np.ceil(corners.max(0)).astype(int) + 1
    # Only centers potentially containing a sampled prediction affect either
    # counter. All reference foreground centers already enter the denominator.
    sz = hi - lo + 1
    yz = np.indices(sz[1:]).reshape((2, -1)).T + lo[1:]
    inter = pred_count = 0
    for x in range(lo[0], hi[0] + 1):
        grid = np.column_stack((np.full(len(yz), x), yz))
        p_idx = np.floor(grid @ r2p[:, :3].T + r2p[:, 3] + .5).astype(int)
        sampled = gather(pred, p_idx)
        pred_count += int(sampled.sum())
        inter += int(gather(ref, grid[sampled]).sum())
    denominator = int(np.count_nonzero(ref)) + pred_count
    return 2 * inter / denominator if denominator else 1.


def summarize_pair(a, b):
    lower = np.nextafter(a["lower"] - b["upper"], -np.inf)
    upper = np.nextafter(a["upper"] - b["lower"], np.inf)
    sampled = a["reference_center_dice"] - b["reference_center_dice"]
    geom = 1 if lower > STRICT else -1 if upper < -STRICT else 0
    center = 1 if sampled > STRICT else -1 if sampled < -STRICT else 0
    if geom and center:
        outcome = "reversal" if geom != center else "same strict direction"
    elif not center or (lower >= -STRICT and upper <= STRICT):
        outcome = "ineligible"
    else:
        outcome = "indeterminate"
    return dict(case=a["case"], hemisphere=a["hemisphere"], geometric_lower=lower,
                geometric_upper=upper, reference_center_margin=sampled, decision=outcome)


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", default=HERE.parents[1], type=Path)
    parser.add_argument("--out", default=HERE, type=Path)
    parser.add_argument("--threads", default=4, type=int)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    numba.set_num_threads(args.threads)
    scores, pairs, headers = [], [], []
    with TemporaryDirectory() as tmp:
        stage = Path(tmp)
        digests = read_inputs(args.project, stage)
        for case in CASES:
            raw = f"Extra-18_volumes/{case}"
            t1 = nib.load(stage / raw / "t1weighted.nii.gz")
            ref_file = f"{raw}/labels.DKT31.manual.nii.gz"
            paths = [ref_file, *(f"{model}/{case}.nii.gz" for model in MODELS)]
            imgs = [nib.load(stage / f) for f in paths]
            if t1.shape != imgs[0].shape or not np.allclose(t1.affine, imgs[0].affine, rtol=0, atol=1e-4):
                raise ValueError("Reference geometry disagrees with the archived T1 header")
            values = [check_values(image) for image in imgs]
            for name, img, path in zip(("reference", *MODELS), imgs, paths):
                headers.append(dict(case=case, role=name, shape=img.shape, affine=img.affine.tolist(),
                                    sha256=digests[path], spatial_unit=img.header.get_xyzt_units()[0]))
            for side, codes, label in (("left", LEFT_CODES, 3), ("right", [i+1000 for i in LEFT_CODES], 42)):
                ref = np.isin(values[0], codes)
                if not ref.any():
                    raise ValueError("Empty reference")
                for model, data, img in zip(MODELS, values[1:], imgs[1:]):
                    pred = data == label
                    lower, upper = dice_bounds(ref, imgs[0].affine, pred, img.affine, depth=4)
                    sampled = sampled_dice(ref, imgs[0].affine, pred, img.affine)
                    scores.append(dict(case=case, hemisphere=side, model=model, lower=lower,
                                       upper=upper, width=upper-lower, reference_center_dice=sampled))
                pairs.append(summarize_pair(*scores[-2:]))
                print(case, side, pairs[-1]["decision"], flush=True)
    if len(scores) != 12 or len(pairs) != 6:
        raise ValueError("Incomplete oblique experiment")
    write_csv(args.out / "native_scores.csv", scores)
    write_csv(args.out / "paired_margins.csv", pairs)
    (args.out / "headers.json").write_text(json.dumps(headers, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
