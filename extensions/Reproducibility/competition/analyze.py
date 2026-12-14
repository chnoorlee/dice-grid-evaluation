"""All methods, comparisons, phases and paired frame bootstraps."""
import csv
import gzip
from itertools import combinations

import numpy as np

from masks import COUNTS, GRIDS, OUT, write_csv

TOL = 1e-12
CUT = 0.005 + 1e-9
SAMPLINGS = 10_000
KINDS = np.asarray([grid[0] for grid in GRIDS])
GROUP = {kind: np.flatnonzero(KINDS == kind) for kind in dict.fromkeys(KINDS)}
BASE_IDS = list(GROUP)[:4]
STRESS_IDS = list(GROUP)[4:]


def winners(x):
    return x >= x.max(axis=-1, keepdims=True) - TOL


def decisions(a, b, axis):
    """Pairwise order per frame or per cohort, with both denominators."""
    eligible = np.abs(a) > CUT
    nonzero = np.abs(a) > TOL
    sign_change = np.sign(a) * np.sign(b) < 0
    variables = {
        "pairs": np.ones_like(b, dtype=bool),
        "nonzero": np.broadcast_to(nonzero, b.shape),
        "raw": sign_change & nonzero & (np.abs(b) > TOL),
        "eligible": np.broadcast_to(eligible, b.shape),
        "strict": sign_change & eligible & (np.abs(b) > CUT),
        "to_band": eligible & (np.abs(b) <= CUT),
    }
    return {k: v.sum(axis=axis) for k, v in variables.items()}


def top_names(win, models):
    return "|".join(models[win])


def bootstrap(data, models, scores, ii, jj, rng):
    n, m, g = scores.shape
    # Use a common sequence of paired frame counts for all methods and grids.
    indices = rng.integers(0, n, size=(SAMPLINGS, n))
    frequency = np.stack([np.bincount(row, minlength=n) for row in indices])
    top_count = np.zeros(m, dtype=int)
    samples = np.empty((SAMPLINGS, len(ii), len(GROUP)))
    for start in range(0, SAMPLINGS, 256):
        stop = min(start + 256, SAMPLINGS)
        mu = (frequency[start:stop] @ scores.reshape(n, m * g)).reshape(-1, m, g) / n
        top_count += winners(mu[:, :, 0]).sum(axis=0)
        native = mu[:, ii, 0] - mu[:, jj, 0]
        samples[start:stop, :, 0] = native
        for pos, kind in enumerate(BASE_IDS[1:], 1):
            col = GROUP[kind][0]
            samples[start:stop, :, pos] = mu[:, ii, col] - mu[:, jj, col] - native
        for pos, kind in enumerate(STRESS_IDS, len(BASE_IDS)):
            cols = GROUP[kind]
            subset = mu[:, :, cols[0]:cols[-1] + 1]
            diffs = subset[:, ii, :] - subset[:, jj, :] - native[:, :, None]
            samples[start:stop, :, pos] = np.abs(diffs).max(axis=2)
    bands = np.quantile(samples, [0.025, 0.975], axis=0)
    out = []
    for idx, (i, j) in enumerate(zip(ii, jj, strict=True)):
        row = dict(set=data, a=models[i], b=models[j])
        for pos, kind in enumerate(GROUP):
            label = kind + ("_delta" if kind in BASE_IDS[1:] else
                            "_max_abs_delta" if kind in STRESS_IDS else "")
            row[label + "_lo"] = bands[0, idx, pos]
            row[label + "_hi"] = bands[1, idx, pos]
        out.append(row)
    return out, top_count / SAMPLINGS


def analyze(dataset, rng, margins_writer):
    with np.load(OUT / f"{dataset}.npz", allow_pickle=False) as data:
        models, scores, counts = (data[k] for k in ("methods", "scores", "counts"))
    if (not np.isfinite(scores).all() or scores.shape !=
            (COUNTS[dataset], len(models), len(GRIDS)) or np.any(counts[:, 0] == 0)):
        raise ValueError("Invalid input dimensions or values")
    ii, jj = np.asarray(list(combinations(range(len(models)), 2))).T
    boot, chance = bootstrap(dataset, models, scores, ii, jj, rng)
    # Sum over frames only, keeping the dataset, method and offset distinct.
    means = scores.mean(axis=0).T
    margin = means[:, ii] - means[:, jj]
    win = winners(means)
    third = np.sort(means[0])[-3] if len(models) >= 3 else -np.inf
    best3 = means[0] >= third - TOL
    strata = {"all": np.ones_like(ii, dtype=bool), "close": np.abs(margin[0]) <= 0.02,
              "top3": best3[ii] & best3[jj]}
    case_dec = []
    for i, j in zip(ii, jj, strict=True):
        d = scores[:, i, :] - scores[:, j, :]
        case_dec.append(decisions(d[:, :1], d, axis=0))
    cases = {key: np.stack([v[key] for v in case_dec], axis=1) for key in case_dec[0]}
    by_grid = []
    by_family = []
    by_pair = []
    by_model = []
    for col, (name, y, x) in enumerate(GRIDS):
        margins_writer.writerows((dataset, col, models[i], models[j], margin[0, p], margin[col, p])
                                 for p, (i, j) in enumerate(zip(ii, jj, strict=True)))
        for model, v in zip(models, means[col], strict=True):
            by_model.append(dict(set=dataset, grid=col, family=name, row=y, col=x, model=model, mean=v))
    for subset, keep in strata.items():
        summary = decisions(margin[:1, keep], margin[:, keep], axis=1)
        summary.update({"frame_" + key: values[:, keep].sum(axis=1) for key, values in cases.items()})
        summary["top_change"] = np.any(win != win[0], axis=1)
        summary["empty_references"] = (counts == 0).sum(axis=0)
        for col, (kind, y, x) in enumerate(GRIDS):
            by_grid.append(dict(set=dataset, subset=subset, grid=col, family=kind, row=y, col=x,
                                top=top_names(win[col], models), **{k: v[col] for k, v in summary.items()}))
        for kind, cols in GROUP.items():
            by_family.append(dict(set=dataset, subset=subset, family=kind, grids=len(cols),
                                  **{k: v[cols].sum() for k, v in summary.items()}))
    for p, (i, j) in enumerate(zip(ii, jj, strict=True)):
        for kind, cols in GROUP.items():
            b = margin[cols, p]
            d = b - margin[0, p]
            by_pair.append(dict(set=dataset, a=models[i], b=models[j], family=kind,
                                close=int(strata["close"][p]), top3=int(strata["top3"][p]),
                                native=margin[0, p], minimum=b.min(), maximum=b.max(),
                                mean_delta=d.mean(), max_abs_delta=np.abs(d).max(),
                                extreme_grid=cols[np.argmax(np.abs(d))],
                                **decisions(margin[0, p], b, axis=0)))
    native = [dict(set=dataset, model=m, native=means[0, i], bootstrap_top=chance[i],
                   **{"tops_" + name: win[cols, i].sum() for name, cols in GROUP.items()})
              for i, m in enumerate(models)]
    return boot, native, by_grid, by_family, by_pair, by_model


if __name__ == "__main__":
    tables = {k: [] for k in ("bootstrap", "native", "grid", "family", "pair", "means")}
    random = np.random.default_rng(20261212)
    with gzip.open(OUT / "margins.csv.gz", "wt", encoding="utf8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["set", "grid", "a", "b", "native", "sampled"])
        for name in sorted(COUNTS):
            result = analyze(name, random, writer)
            for rows, additions in zip(tables.values(), result, strict=True):
                rows.extend(additions)
            print(name, "complete", flush=True)
    for title, table in tables.items():
        write_csv(f"{title}.csv", table)
