"""Recompute QA sensitivity and conservative decision summaries. See SECONDARY.md."""

import json
from pathlib import Path
import numpy as np
import pandas as pd
from summarize import RES, BAND, load, describe, table, margins, state

ROOT = RES.parents[1]


def health_check():
    from audit import external, sha

    audit = json.loads((ROOT / "soopdata/input_audit.json").read_text())
    digests = json.loads((RES / "prediction_hashes.json").read_text())
    if len(audit) != len(digests):
        raise ValueError("Counts")
    for r in audit:
        case = r["case"]
        m, path = external(case)
        if r != m or sha(path) != digests[case]:
            raise ValueError(case)
    return len(audit)


def subsets():
    _, cases, s = load("scores.csv")
    h = pd.read_csv(ROOT / "soopdata/headers.csv").set_index("case").loc[cases]
    p = margins(s, "physical")
    n = margins(s, "near")
    ok = h.within_above_005mm == 0
    binary = h.mask_values == "0|1"
    out = {}
    for key, selected in {"forms": ok, "binary": binary, "both": (ok & binary)}.items():
        a, b = p[selected], n[selected]
        draw = np.random.default_rng(20261213).integers(0, len(a), (10000, len(a)))
        out[key] = dict(
            physical=a.mean(), near=b.mean(), shift=describe(b - a, draw), **table(a, b)
        )
    return out


def enclosed(cohort, file):
    _, cases, s = load(file)
    ledger = pd.read_csv(RES / "enclosure.csv", float_precision="round_trip")
    df = ledger.loc[ledger.cohort == cohort].set_index("case")
    x = margins(s, "physical")
    if not np.array_equal(cases, df.index) or not np.allclose(df.physical, x, atol=1e-12, rtol=0):
        raise ValueError("Wrong pair")
    lo, hi = df.low.to_numpy(), df.high.to_numpy()
    fallback = state(lo) != state(hi)
    outcome = np.where(fallback, state(x), state(lo))
    if not (
        np.isfinite([lo, hi]).all()
        and (lo <= hi).all()
        and np.array_equal(fallback, df.fallback)
        and np.array_equal(outcome, df.decision)
        and np.array_equal(fallback, df.clipped_margin.notna())
        and np.allclose(x[fallback], df.clipped_margin[fallback], atol=1e-12, rtol=0)
    ):
        raise ValueError("Inconsistent enclosure decisions")
    for m in ["clip", "bound"]:
        t = df[[m + "_ms" + str(i) for i in range(3)]].to_numpy()
        if not (
            np.isfinite(t).all()
            and (t > 0).all()
            and np.array_equal(np.median(t, axis=1), df[m + "_ms"])
        ):
            raise ValueError("Timing medians")
    return dict(
        n=len(df),
        fallback=fallback.sum(),
        early=(~fallback).sum(),
        disagreement=(outcome != state(x)).sum(),
        outside=((x < lo - 1e-10) | (x > hi + 1e-10)).sum(),
        clip_s=df.clip_ms.sum() / 1000,
        bound_s=df.bound_ms.sum() / 1000,
        ratio=df.clip_ms.sum() / df.bound_ms.sum(),
    )


if __name__ == "__main__":
    import sys

    if "--check-inputs" in sys.argv:
        print("Verified input metadata against all cached predictions", health_check())
    out = {"sensitivity": subsets()}
    for c, f in [("SOOP", "scores.csv"), ("ISLES", "development.csv")]:
        out[c] = enclosed(c, f)
    (RES / "secondary.json").write_text(
        json.dumps(out, indent=2, default=lambda x: x.item(), allow_nan=False)
    )
    print(out)
