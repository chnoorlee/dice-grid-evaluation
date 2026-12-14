"""Independent checks of the derived numerical tables. Pass --images for direct raster checks."""
from __future__ import annotations

import argparse
import csv
import io
import json
import zipfile
from collections import Counter
from itertools import combinations

import numpy as np
from PIL import Image

from masks import (COUNTS, GRIDS, INPUT, OUT, ROOT, file_hash, model_paths,
                   reference_names)
from robustness import digest, validate_rectangles


def read(name):
    with (OUT / (name + ".csv")).open(encoding="utf8", newline="") as f:
        return list(csv.DictReader(f))


def require(condition, message):
    if not condition:
        raise ValueError(message)


def close(actual, expected):
    np.testing.assert_allclose(actual, expected, atol=5e-13, rtol=0)


def compare_rows(row, calculated):
    for k, value in calculated.items():
        if int(row[k]) != value:
            raise ValueError(f"{k} differs in {row} with expected {value}")


def check_signed(d):
    # Intervals are closed at the edges of the tie bands.
    a = d[..., 0:1]
    tol = 1e-12
    delta = 0.005000001
    raw = ((a > tol) & (d < -tol)) | ((a < -tol) & (d > tol))
    strict = ((a > delta) & (d < -delta)) | ((a < -delta) & (d > delta))
    eligible = np.abs(a) > delta
    return dict(raw=np.count_nonzero(raw), strict=np.count_nonzero(strict),
                eligible=int(eligible.sum()) * (d.shape[-1] - 1),
                nonzero=int((np.abs(a) > tol).sum()) * (d.shape[-1] - 1),
                pairs=a.size * (d.shape[-1] - 1),
                to_band=np.count_nonzero(eligible & (np.abs(d) <= delta)))


def aggregates(dataset, scores, models, counts):
    n = len(models)
    i, j = np.triu_indices(n, 1)
    by_case = scores[:, i, :] - scores[:, j, :]
    by_mean = by_case.mean(axis=0)
    mu = scores.mean(axis=0)
    top = mu >= mu.max(axis=0) - 1e-12
    third = mu[:, 0] >= np.sort(mu[:, 0])[-3] - 1e-12
    subsets = {"all": np.ones(i.size, bool), "close": np.abs(by_mean[:, 0]) <= .02,
               "top3": third[i] & third[j]}
    rows = [r for r in read("family") if r["set"] == dataset]
    require(len(rows) == 24, "Missing family rows")
    for r in rows:
        keep = subsets[r["subset"]]
        cols = [g for g, (name, _, _) in enumerate(GRIDS) if name == r["family"]]
        g = [0, *cols]
        case = check_signed(by_case[:, keep][:, :, g])
        cohort = check_signed(by_mean[keep][:, g])
        compare_rows(r, dict(**cohort, **{"frame_"+k: v for k, v in case.items()},
                             grids=len(cols), top_change=np.any(top[:, cols] != top[:, :1], 0).sum(),
                             empty_references=(counts[:, cols] == 0).sum()))
    for r in (r for r in read("partition") if r["set"] == dataset):
        cols = [g for g, (name, _, _) in enumerate(GRIDS) if name == r["family"]]
        baseline = scores[:, :, 0]
        estimate = scores[:, :, cols].mean(axis=-1) if r["rule"] == "equal" else baseline
        delta = estimate - baseline
        margin = estimate.mean(axis=0)[i] - estimate.mean(axis=0)[j]
        compare_rows(r, check_signed(np.stack((by_mean[:, 0], margin), axis=1)))
        close(float(r["max_frame"]), np.abs(delta).max())
        close(float(r["max_margin"]), np.abs(margin - by_mean[:, 0]).max())
        close(float(r["max_method"]), np.abs(delta.mean(axis=0)).max())


def resamples(dataset, scores, methods, rng):
    rows = [r for r in read("bootstrap") if r["set"] == dataset]
    n = len(scores)
    indices = rng.integers(0, n, size=(10000, n))
    # Direct resampling, independent of the analysis matrix of frequencies.
    native = np.concatenate([scores[idx, :, 0].mean(axis=1) for idx in np.array_split(indices, 20)])
    for i, m in enumerate(methods):
        row = next(r for r in read("native") if r["set"] == dataset and r["model"] == m)
        close(float(row["native"]), scores[:, i, 0].mean())
        close(float(row["bootstrap_top"]), np.mean(native[:, i] >= native.max(axis=1) - 1e-12))
    for i, j in combinations(range(len(methods)), 2):
        row = next(r for r in rows if r["a"] == methods[i] and r["b"] == methods[j])
        close([float(row["native_"+k]) for k in ("lo", "hi")],
              np.percentile(native[:, i] - native[:, j], (2.5, 97.5)))
        if (i, j) != (0, 1) and (dataset, methods[i], methods[j]) != ("CVC-ClinicDB", "MSEG", "SANet"):
            continue
        diff = scores[:, i] - scores[:, j]
        draws = np.concatenate([diff[idx].mean(axis=1) for idx in np.array_split(indices, 100)])
        changes = draws - draws[:, :1]
        for kind in sorted({grid[0] for grid in GRIDS} - {"native"}):
            cols = [g for g, (k, _, _) in enumerate(GRIDS) if k == kind]
            stride = kind.startswith("stride_")
            sampled = np.abs(changes[:, cols]).max(axis=1) if stride else changes[:, cols[0]]
            name = kind + ("_max_abs_delta_" if stride else "_delta_")
            close([float(row[name+k]) for k in ("lo", "hi")], np.percentile(sampled, (2.5, 97.5)))


def direct_counts(mask):
    values = [np.count_nonzero(mask)]
    for s in (352, 256, 512):
        i, j = [np.floor((np.arange(s) + 0.5) * size / s).astype(int) for size in mask.shape]
        values.append(np.count_nonzero(mask[i[:, None], j[None, :]]))
    for k in (2, 4, 8, 16):
        values.extend(np.count_nonzero(mask[y::k, x::k]) for y in range(k) for x in range(k))
    return np.array(values)


def decode(blob, stats):
    with Image.open(io.BytesIO(blob)) as src:
        data = np.asarray(src.convert("L"))
    if data.max() <= 1:
        stats[(int(data.min()), int(data.max()))] += 1
    if (data.min(), data.max()) == (0, 1):
        return data.astype(bool)
    return data > 127


def direct(dataset, cases, methods, counts, den, joint):
    stats = Counter()
    paths = model_paths(dataset)
    metadata = {r["id"]: r for r in read(dataset + "_inputs")}
    with zipfile.ZipFile(INPUT / "TestDataset.zip") as z:
        references = reference_names(z, dataset)
        for u, name in enumerate(cases):
            raw = z.read(references[name])
            require(digest(raw) == metadata[name]["reference_sha256"], "Reference hash")
            r = decode(raw, stats)
            np.testing.assert_array_equal(direct_counts(r), counts[u])
            for v, method in enumerate(methods):
                raw = paths[method][name].read_bytes()
                require(digest(raw) == metadata[name][method+"_sha256"], "Map hash")
                p = decode(raw, stats)
                np.testing.assert_array_equal(direct_counts(p), den[u, v] - counts[u])
                np.testing.assert_array_equal(direct_counts(r & p), joint[u, v])
    print(dataset, "image audit passed, [min,max] <= 1", stats, flush=True)


def run(images):
    for name in ("PROTOCOL", "FOLLOWUP", "ROBUSTNESS", "INFLUENCE"):
        lock = ("LOCK" if name == "PROTOCOL" else name + "_LOCK") + ".json"
        info = json.loads((ROOT / lock).read_text(encoding="utf8"))
        require(file_hash(ROOT / f"{name}.md") == info["sha256"].lower(), "Protocol hash")
    if images:
        for f, source in json.loads((ROOT / "SOURCES.json").read_text(encoding="utf8")).items():
            require(file_hash(INPUT / f) == source["sha256"], "Archive changed")
    validate_rectangles()
    rng = np.random.default_rng(20261212)
    for dataset, n in sorted(COUNTS.items()):
        with np.load(OUT / f"{dataset}.npz", allow_pickle=False) as f:
            methods, cases = f["methods"].tolist(), f["cases"].tolist()
            s, d, c, a = (f[k] for k in ("scores", "den", "intersections", "counts"))
        require(cases == sorted(set(cases)) and len(cases) == n, "Case ordering")
        require(s.shape == (n, len(methods), 344), "Shape")
        require(np.all(a[:, 0] > 0), "Empty native reference")
        require(np.all(c >= 0) and np.all(c <= a[:, None]) and np.all(c <= d-a[:, None]), "Counts")
        close(s, np.where(d == 0, 1, (2*c) / np.maximum(d, 1)))
        start = 4
        for k in (2, 4, 8, 16):
            end = start + k*k
            for x in (a, c, d):
                np.testing.assert_array_equal(x[..., start:end].sum(-1), x[..., 0])
            close((s[..., start:end] * d[..., start:end]).sum(-1)/d[..., 0], s[..., 0])
            start = end
        aggregates(dataset, s, methods, a)
        resamples(dataset, s, methods, rng)
        print(dataset, "derived records OK", flush=True)
        if images:
            direct(dataset, cases, methods, a, d, c)
    print("Checks passed", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--images", action="store_true", help="Also audit all source masks")
    run(parser.parse_args().images)

