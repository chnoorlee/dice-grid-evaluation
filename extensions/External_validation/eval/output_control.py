"""Post hoc output masking of frozen predictions. See OUTPUT_CONTROL.md."""

import argparse
import json

import numpy as np
import pandas as pd
from summarize import RES, describe, table


def measure():
    from scipy.ndimage import affine_transform
    from paired_score import SRC, EXTRA, nearest, unpack, sha, clipped_dice, write

    hashes = json.loads((RES / "paired_hashes.json").read_text())
    audit = json.loads((EXTRA / "input_audit.json").read_text())
    if [m["case"] for m in audit] != list(hashes) or len(audit) != 96:
        raise ValueError("Invalid input order")
    rows = []
    for meta in audit:
        case = meta["case"]
        path = SRC / (case + ".npz")
        if sha(path) != hashes[case]:
            raise ValueError(case)
        with np.load(path) as z:
            r = unpack(z, "ref", meta["Nshape"])
            brain = unpack(z, "brain", meta["Nshape"])
            a = unpack(z, "raw_UW", meta["Wshape"])
            b = unpack(z, "raw_PN", meta["Nshape"])
        n, w = np.asarray(meta["N"]), np.asarray(meta["W"])
        # Map each W output center to a continuous N index.
        transformed = affine_transform(
            brain, np.linalg.solve(n, w), output_shape=a.shape, order=0, mode="grid-constant"
        )
        aw, bn = a & transformed, b & brain
        if not r.any() or not a.any() or not b.any():
            raise ValueError("Undefined fraction in this experiment")
        p, q = clipped_dice(aw, w, r, n), clipped_dice(bn, n, r, n)
        if abs(p - clipped_dice(r, n, aw, w)) > 1e-7:
            raise ArithmeticError("Reverse check")
        rows.append(dict(case=case, reference_count=r.sum(), outside=(r & ~brain).sum(),
                         removed_UW=1 - aw.sum()/a.sum(), removed_PN=1 - bn.sum()/b.sum(),
                         kept_UW=aw.sum(), kept_PN=bn.sum(), UW=p, PN=q,
                         physical=p-q, near=nearest(aw, w, r, n)-q))
        print(len(rows), case, flush=True)
    write(RES / "output.csv", rows)


def summarize():
    d = pd.read_csv(RES / "output.csv", float_precision="round_trip")
    pair = pd.read_csv(RES / "paired.csv", float_precision="round_trip")
    if len(d) != 96 or d.case.duplicated().any() or not np.isfinite(d.drop(columns="case")).all().all():
        raise ValueError("Inconsistent output control")
    if not np.array_equal(d.UW - d.PN, d.physical):
        raise ValueError("Margin mismatch")
    draw = np.random.default_rng(20261213).integers(0, len(d), (10000, len(d)))
    d["shift"] = d.near - d.physical
    cols = ["UW", "PN", "physical", "near", "shift"]
    summary = {
        "output": {c: describe(d[c].to_numpy(), draw) for c in cols},
        "sampling": table(d.physical.to_numpy(), d.near.to_numpy()),
        "outside": dict(cases=(d.outside > 0).sum(), voxels=d.outside.sum(),
                        total=d.reference_count.sum(), max_fraction=(d.outside/d.reference_count).max()),
        "removed_median": d[["removed_UW", "removed_PN"]].median().to_dict(),
        "empty_after": (d[["kept_UW", "kept_PN"]] == 0).sum().to_dict(),
    }
    for arm in ("raw", "brain"):
        g = pair.loc[pair["mode"] == arm].reset_index(drop=True)
        if not d.case.equals(g.case):
            raise ValueError("Unpaired cases")
        g["shift"] = g.near - g.physical
        summary["output_minus_" + arm] = {
            c: describe((d[c] - g[c]).to_numpy(), draw) for c in cols
        }
    (RES / "output_summary.json").write_text(
        json.dumps(summary, indent=2, default=lambda v: v.item(), allow_nan=False)
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--measure", action="store_true", help="Read private predictions first")
    if parser.parse_args().measure:
        measure()
    summarize()
