"""Denominator-weighted phase means, with integer checks of the partition."""
import json
from itertools import combinations

import numpy as np

from analyze import GROUP, STRESS_IDS, decisions, winners
from masks import COUNTS, OUT, ROOT, file_hash, write_csv


def weighted_mean(scores, den):
    mass = den.sum(axis=-1)
    return np.divide((scores * den).sum(axis=-1), mass,
                     out=np.ones(mass.shape), where=mass > 0)


def evaluate():
    lock = json.loads((ROOT / "FOLLOWUP_LOCK.json").read_text(encoding="utf8"))
    if file_hash(ROOT / "FOLLOWUP.md") != lock["sha256"].lower():
        raise ValueError("Follow-up protocol changed")
    rows = []
    for dataset in sorted(COUNTS):
        with np.load(OUT / f"{dataset}.npz", allow_pickle=False) as f:
            scores, den, joint = f["scores"], f["den"], f["intersections"]
        orig = scores[:, :, 0]
        base = orig.mean(axis=0)
        i, j = np.asarray(list(combinations(range(len(base)), 2))).T
        margin = base[i] - base[j]
        for kind in STRESS_IDS:
            cols = GROUP[kind]
            r = scores[:, :, cols]
            for counts in (den, joint):
                if not np.array_equal(counts[:, :, cols].sum(axis=-1), counts[:, :, 0]):
                    raise ValueError("Integer partition failed")
            w = weighted_mean(r, den[:, :, cols])
            if not np.allclose(w, orig, rtol=0, atol=1e-14):
                raise ValueError("Weighted mean failed")
            for label, grid in (("equal", r.mean(axis=2)), ("denominator", w)):
                mean = grid.mean(axis=0)
                comp = mean[i] - mean[j]
                diff = grid - orig
                rows.append(dict(set=dataset, family=kind, rule=label,
                                 max_frame=np.abs(diff).max(), mae_frame=np.abs(diff).mean(),
                                 max_method=np.abs(mean - base).max(),
                                 max_margin=np.abs(comp - margin).max(),
                                 changed_top=int(np.any(winners(mean) != winners(base))),
                                 empty_both=np.count_nonzero(den[:, :, cols] == 0),
                                 **decisions(margin, comp, axis=0)))
    write_csv("partition.csv", rows)


if __name__ == "__main__":
    evaluate()
