"""Reconstruct the paired preprocessing comparison and figure input from numerical records."""

import json
import numpy as np
import pandas as pd
from summarize import RES, load, margins, table, describe, state


def check_arms():
    data = pd.read_csv(RES / "paired.csv", float_precision="round_trip")
    qc = pd.read_csv(RES.parents[1] / "soop_extra/qc.csv")
    ids = qc.loc[qc.eligible == 1, "case"].tolist()
    if (
        len(qc) != 96
        or len(data) != 2 * len(ids)
        or set(ids).intersection(pd.read_csv(RES / "SOOP_margins.csv").case)
    ):
        raise ValueError("Invalid paired cohort")
    cohorts = {}
    arrays = {}
    draw = np.random.default_rng(20261213).integers(0, len(ids), (10000, len(ids)))
    for arm in ("raw", "brain"):
        df = data.loc[data["mode"] == arm].set_index("case")
        if (
            df.index.tolist() != ids
            or not np.isfinite(df.drop(columns="mode").to_numpy(dtype=float)).all()
        ):
            raise ValueError("Case order/values")
        p, s, h = [df[k].to_numpy() for k in ("physical", "near", "hybrid")]
        if not np.array_equal(p, (df.UW - df.PN).to_numpy()) or not np.array_equal(
            s, (df.sampled_UW - df.PN).to_numpy()
        ):
            raise ValueError("Inconsistent scores")
        if not np.allclose(df.UW, df.reverse, atol=1e-7, rtol=0):
            raise ArithmeticError("Reverse clipping")
        lo, hi = df.bound_low.to_numpy(), df.bound_high.to_numpy()
        fb = state(lo) != state(hi)
        if not (
            np.array_equal(fb, df.bound_fallback)
            and np.array_equal(np.where(fb, state(p), state(lo)), df.bound_decision)
        ):
            raise ValueError("Inconsistent bound flags")
        arrays[arm] = dict(
            UW=df.UW.to_numpy(), PN=df.PN.to_numpy(), physical=p, near=s, shift=s - p,
            UW_ml=df.UW_ml.to_numpy(), PN_ml=df.PN_ml.to_numpy(),
        )
        cohorts[arm] = dict(
            n=len(df),
            volumes=df[["ref_ml", "brain_ml", "UW_ml", "PN_ml"]].median().to_dict(),
            empty={k: int((df[k + "_ml"] == 0).sum()) for k in ["UW", "PN"]},
            reverse_err=(df.UW - df.reverse).abs().max(),
            **{k: describe(v, draw) for k, v in arrays[arm].items()},
            sampling=table(p, s),
            hybrid=dict(**table(p, h), fallback=df.fallback.sum()),
            bound=dict(
                fallback=fb.sum(),
                changed=(df.bound_decision != state(p)).sum(),
                outside=((p < lo - 1e-10) | (p > hi + 1e-10)).sum(),
            )
        )
    cohorts["change"] = {
        k: describe(arrays["brain"][k] - v, draw) for k, v in arrays["raw"].items()
    }
    return cohorts, data


def make_figure_data(paired):
    rows = []
    for label, file in [("ISLES", "development.csv"), ("SOOP", "scores.csv")]:
        d, cases, s = load(file)
        frame = d.loc[d.model == "UW"].set_index("case").loc[cases, ["ref_ml", "pred_ml"]].copy()
        frame.columns = ["ref_ml", "UW_ml"]
        frame["physical"] = margins(s, "physical")
        frame["near"] = margins(s, "near")
        frame["UW"] = s["physical"].UW
        frame["PN"] = s["physical"].PN
        frame["PN_ml"] = d[d.model == "PN"].set_index("case").loc[cases, "pred_ml"]
        rows.append(frame.reset_index().assign(mode=label))
    columns = ["mode", "case", "ref_ml", "UW_ml", "PN_ml", "physical", "near", "UW", "PN"]
    pd.concat([*rows, paired], ignore_index=True)[columns].to_csv(RES / "transfer.csv", index=False)


if __name__ == "__main__":
    report, data = check_arms()
    make_figure_data(data)
    (RES / "paired_summary.json").write_text(
        json.dumps(report, indent=2, default=lambda v: v.item(), allow_nan=False)
    )
