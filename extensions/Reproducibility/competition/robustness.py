"""Conditional checks fixed after input audit, before inspecting outcome tables."""
from __future__ import annotations

import csv
import hashlib
import json
import zipfile
from collections import defaultdict
from functools import lru_cache
from itertools import combinations
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix

from analyze import GROUP, decisions, winners
from masks import (COUNTS, INPUT, OUT, ROOT, SQUARE, binary, file_hash,
                   lattice_counts, model_paths, reference_names, write_csv)

CLINIC = "CVC-ClinicDB"
COLON = "CVC-ColonDB"
FIXED = ("origin", "ref_grid", *(f"square_{side}" for side in SQUARE))


def case_index(dataset):
    with (OUT / f"{dataset}_inputs.csv").open(newline="", encoding="utf8") as f:
        return {r["id"]: r for r in csv.DictReader(f)}


def digest(b):
    return hashlib.sha256(b).hexdigest()


def check_images(archive):
    records = []
    for dataset in sorted(COUNTS):
        items = case_index(dataset)
        found = {}
        for p in archive.namelist():
            f = Path(p)
            if (f.parts[:-1] != ("TestDataset", dataset, "images")
                    or f.name.startswith(".") or f.suffix.lower() not in (".png", ".jpg", ".jpeg")):
                continue
            key = f.stem.lower()
            if key in found:
                raise ValueError("Duplicate image ID")
            found[key] = digest(archive.read(p))
        if found.keys() != items.keys():
            raise ValueError(f"{dataset} image IDs differ")
        for case, entry in sorted(items.items()):
            records.append(dict(set=dataset, case=case, ref=entry["reference_sha256"],
                                image=found[case]))
        print(dataset, len(found), "images,", len(set(found.values())), "distinct bytes")
    print(len({r['image'] for r in records}), "distinct image files across all sets")
    write_csv("image_hashes.csv", records)


def clinic_scores(archive, cases, methods, original):
    files = model_paths(CLINIC)
    names = reference_names(archive, CLINIC)
    metadata = case_index(CLINIC)
    updated = original.copy()
    for i, case in enumerate(cases):
        data = files["GT"][case].read_bytes()
        if digest(data) != metadata[case]["GT_sha256"]:
            raise ValueError("GT hash differs")
        gt = binary(data)
        delta = np.count_nonzero(gt != binary(archive.read(names[case])))
        if delta != int(metadata[case]["gt_changed_pixels"]):
            raise ValueError("Reference difference changed")
        if delta:
            a = lattice_counts(gt)
            for j, m in enumerate(methods):
                data = files[m][case].read_bytes()
                if digest(data) != metadata[case][f"{m}_sha256"]:
                    raise ValueError("Prediction hash differs")
                pred = binary(data)
                den = a + lattice_counts(pred)
                updated[i, j] = np.divide(2 * lattice_counts(gt & pred), den,
                                          out=np.ones(len(den)), where=den != 0)
    return updated


def by_reference_file(cases, scores):
    metadata = case_index(COLON)
    groups = defaultdict(list)
    for i, case in enumerate(cases):
        groups[metadata[case]["reference_sha256"]].append(i)
    return np.stack([scores[g].mean(axis=0) for g in groups.values()])


def comparison(dataset, methods, baseline, alternative):
    """Compare within-alternative contrasts and contrast the two native rankings."""
    b = baseline.mean(axis=0)[:, 0]
    alt = alternative.mean(axis=0).T
    i, j = np.triu_indices(len(methods), k=1)
    c = alt[:, i] - alt[:, j]
    margin = b[i] - b[j]
    output = []
    for kind, cols in [("primary_vs_alternative_native", [0]), *GROUP.items()]:
        base = b if kind.startswith("primary") else alt[0]
        native = margin if kind.startswith("primary") else c[0]
        tops = np.any(winners(base) != winners(alt[cols]), axis=-1)
        output.append(dict(set=dataset, units=len(alternative), family=kind, grids=len(cols),
                           **decisions(native, c[cols], axis=None), changed_top=tops.sum(),
                           max_margin_error=np.abs(c[cols] - native).max()))
    models = [dict(set=dataset, model=m, primary=b[k], alternative=alt[0, k])
              for k, m in enumerate(methods)]
    return output, models


@lru_cache(maxsize=32)
def overlap(n, m):
    """n reference and m map pixels subdivide a common axis of length nm."""
    x = m * np.arange(n, dtype=np.int64)[:, None]
    y = n * np.arange(m, dtype=np.int64)[None, :]
    lengths = np.maximum(0, np.minimum(x + m, y + n) - np.maximum(x, y))
    if not (np.all(lengths.sum(0) == n) and np.all(lengths.sum(1) == m)):
        raise ValueError("Edge partition")
    return csr_matrix(lengths)


def rectangle_dice(ref, pred):
    if ref.shape == pred.shape:
        return direct_dice(ref, pred)
    rows = overlap(ref.shape[0], pred.shape[0])
    cols = overlap(ref.shape[1], pred.shape[1])
    mapped = (cols @ (rows @ pred.astype(np.int64)).T).T
    den = int(ref.sum()) * pred.size + int(pred.sum()) * ref.size
    inter = int(mapped[ref].sum())
    if int(mapped.sum()) != pred.sum() * ref.size or 2 * inter > den:
        raise ValueError("Rectangle partition")
    return 2 * inter / den if den else 1.


def centers(a, shape):
    if a.shape == shape:
        return a
    ii, jj = [(2 * np.arange(s) + 1) * n // (2 * s)
              for s, n in zip(shape, a.shape, strict=True)]
    return a[np.ix_(ii, jj)]


def direct_dice(ref, pred):
    den = np.count_nonzero(ref) + np.count_nonzero(pred)
    return 2 * np.count_nonzero(ref & pred) / den if den else 1.


def rectangles(archive, cases, valid, original):
    sources = model_paths(COLON)
    methods = sorted(set(sources) - {"GT"})
    metadata = case_index(COLON)
    reference = reference_names(archive, COLON)
    values = np.empty((len(cases), len(methods), len(FIXED)))
    rows = []
    for a, key in enumerate(cases):
        ref = binary(archive.read(reference[key]))
        targets = [ref.shape, *((s, s) for s in SQUARE)]
        ref_targets = [centers(ref, shape) for shape in targets]
        for b, name in enumerate(methods):
            raw = sources[name][key].read_bytes()
            if digest(raw) != metadata[key][f"{name}_sha256"]:
                raise ValueError("Changed map")
            pred = binary(raw)
            v = values[a, b]
            v[0] = rectangle_dice(ref, pred)
            for j, shape in enumerate(targets, 1):
                v[j] = direct_dice(ref_targets[j - 1], centers(pred, shape))
            if ref.shape == pred.shape and v[0] != v[1]:
                raise ValueError("Matched raster scores disagree")
            if name in valid and not np.array_equal(v[[0, 2, 3, 4]], original[a, valid.index(name), :4]):
                raise ValueError("Common-lattice estimates disagree")
            rows.append(dict(case=key, model=name, ref_h=ref.shape[0], ref_w=ref.shape[1],
                             pred_h=pred.shape[0], pred_w=pred.shape[1],
                             **dict(zip(FIXED, v, strict=True))))
    write_csv("rectangle_cases.csv", rows)
    means = values.mean(axis=0)
    write_csv("rectangle_means.csv", [dict(model=m, **dict(zip(FIXED, v, strict=True)))
                                       for m, v in zip(methods, means, strict=True)])
    i, j = np.triu_indices(len(methods), k=1)
    by_case = values[:, i] - values[:, j]
    by_mean = means[i] - means[j]
    top = winners(means[:, 0])
    out = []
    for k, name in enumerate(FIXED):
        frame = decisions(by_case[:, :, 0], by_case[:, :, k], axis=None)
        result = decisions(by_mean[:, 0], by_mean[:, k], axis=None)
        out.append(dict(target=name, **result, **{"frame_"+h: v for h, v in frame.items()},
                        changed_top=int(np.any(top != winners(means[:, k]))),
                        max_frame_margin_delta=np.abs(by_case[:, :, k] - by_case[:, :, 0]).max(),
                        max_mean_margin_delta=np.abs(by_mean[:, k] - by_mean[:, 0]).max()))
    write_csv("rectangle.csv", out)


def validate_rectangles():
    rng = np.random.default_rng(42)
    for shape, other in [((2, 3), (3, 5)), ((1, 3), (5, 1)), ((6, 7), (3, 10)), ((4, 5), (4, 5))]:
        for _ in range(20):
            a, b = (rng.random(s) > 0.6 for s in (shape, other))
            aa = np.repeat(np.repeat(a, other[0], axis=0), other[1], axis=1)
            bb = np.repeat(np.repeat(b, shape[0], axis=0), shape[1], axis=1)
            if rectangle_dice(a, b) != direct_dice(aa, bb):
                raise ValueError("Pixel replication mismatch")


if __name__ == "__main__":
    lock = json.loads((ROOT / "ROBUSTNESS_LOCK.json").read_text(encoding="utf8"))
    if file_hash(ROOT / "ROBUSTNESS.md") != lock["sha256"].lower():
        raise ValueError("Robustness protocol changed")
    inputs = json.loads((ROOT / "SOURCES.json").read_text(encoding="utf8"))
    if any(file_hash(INPUT / f) != source["sha256"] for f, source in inputs.items()):
        raise ValueError("Input changed")
    validate_rectangles()
    summary, by_model = [], []
    with zipfile.ZipFile(INPUT / "TestDataset.zip") as z:
        check_images(z)
        for dataset in (CLINIC, COLON):
            with np.load(OUT / f"{dataset}.npz", allow_pickle=False) as f:
                ids, models, scores = f["cases"], f["methods"].tolist(), f["scores"]
            if dataset == CLINIC:
                alt = clinic_scores(z, ids, models, scores)
            else:
                alt = by_reference_file(ids, scores)
                rectangles(z, ids, models, scores)
            rows, models_out = comparison(dataset, models, scores, alt)
            summary.extend(rows)
            by_model.extend(models_out)
            np.savez_compressed(OUT / f"{dataset}_alternative.npz", scores=alt, methods=models)
    write_csv("robustness.csv", summary)
    write_csv("robustness_means.csv", by_model)

