"""Rebuild tables and audit statistics from the small public numerical ledgers."""

import itertools
import json
from pathlib import Path
import numpy as np
import pandas as pd

RES = Path(__file__).resolve().parent / "results"
MODELS = ["UW", "PN", "UN", "PW"]
METHODS = ["physical", "near", "prob", "logit", "mid8", "refined"]
BAND = 0.005 + 1e-9


def state(x):
    return (x > BAND).astype(int) - (x < -BAND).astype(int)


def table(a, b):
    u, v = state(a), state(b)
    return dict(
        n=len(u),
        eligible=(u != 0).sum(),
        opposite=(u * v < 0).sum(),
        changed=(u != v).sum(),
        enter=((u != 0) & (v == 0)).sum(),
        exit=((u == 0) & (v != 0)).sum(),
        raw=(a * b < 0).sum(),
        mean_abs=np.abs(b - a).mean(),
        max_abs=np.abs(b - a).max(),
        transitions=np.bincount((u + 1) * 3 + (v + 1), minlength=9).reshape(3, 3).tolist(),
    )


def describe(x, draw):
    a, b = np.quantile(x[draw].mean(axis=1), [0.025, 0.975])
    return [x.mean(), a, b]


def load(file):
    df = pd.read_csv(RES / file, float_precision="round_trip")
    if df.duplicated(["case", "model"]).any() or set(df.model) != set(MODELS):
        raise ValueError(file)
    df["refined"] = df.mid16.fillna(df.mid8)
    cases = df.case.unique()
    scores = {
        k: df.pivot(index="case", columns="model", values=k).loc[cases, MODELS]
        for k in METHODS + ["reverse", "pred_count"]
    }
    for k, v in scores.items():
        if not np.isfinite(v.to_numpy()).all():
            raise ValueError(k)
    for key in ("near", "prob", "logit"):
        if not scores[key][["PN", "UN"]].equals(scores["physical"][["PN", "UN"]]):
            raise ValueError("Native control")
    return df, cases, scores


def margins(scores, method, a="UW", b="PN"):
    return (scores[method][a] - scores[method][b]).to_numpy()


def analyze(cohort, file):
    df, cases, scores = load(file)
    forward = scores["physical"]
    if cohort == "SOOP":
        qc = pd.read_csv(RES.parents[1] / "soopdata/qc.csv")
        if len(qc) != 256 or list(qc.loc[qc.eligible == 1, "case"]) != list(cases):
            raise ValueError("SOOP selection")
    elif len(cases) != 52:
        raise ValueError("ISLES size")
    first = df[df.model == "UW"]
    draw = np.random.default_rng(20261213 if cohort == "SOOP" else 20261212).integers(
        0, len(cases), (10000, len(cases))
    )
    summary = dict(
        n=len(cases),
        angle=np.quantile(first.angle, [0, 0.5, 1]).tolist(),
        volume=np.quantile(first.ref_ml, [0, 0.5, 1]).tolist(),
        empty_ref=(first.ref_count == 0).sum(),
        empty=(scores["pred_count"] == 0).sum().to_dict(),
        means={k: scores[k].mean().to_dict() for k in METHODS[:4]},
        leaders={k: scores[k].mean().idxmax() for k in METHODS[:4]},
        reverse=(scores["reverse"] - forward).abs().to_numpy().max(),
        n_refined=df.mid16.notna().sum(),
        mid8_err=(df.mid8 - df.physical).abs().max(),
        refined_err=(df.refined - df.physical).abs().max(),
    )
    rows = []
    for a, b in itertools.combinations(MODELS, 2):
        phys = margins(scores, "physical", a, b)
        for k in METHODS[1:]:
            comp = margins(scores, k, a, b)
            row = dict(
                cohort=cohort,
                pair=a + "-" + b,
                rule=k,
                physical=phys.mean(),
                sampled=comp.mean(),
                shift=(comp - phys).mean(),
                **table(phys, comp)
            )
            rows.append(row)
            if (a, b) == ("UW", "PN") and k == "near":
                summary["primary"] = dict(
                    physical=describe(phys, draw),
                    near=describe(comp, draw),
                    shift=describe(comp - phys, draw),
                    positive=(comp > phys).sum(),
                    negative=(comp < phys).sum(),
                    **table(phys, comp)
                )
                use = (scores["pred_count"][[a, b]] > 0).all(axis=1).to_numpy()
                if use.any():
                    summary["nonempty"] = dict(
                        physical=phys[use].mean(),
                        near=comp[use].mean(),
                        shift=(comp[use] - phys[use]).mean(),
                        **table(phys[use], comp[use])
                    )
                pd.DataFrame(
                    dict(case=cases, physical=phys, near=comp, nonempty=use.astype(int))
                ).to_csv(RES / (cohort + "_margins.csv"), index=False)
    return summary, rows


def timings(cohort, file):
    _, cases, scores = load(file)
    timing = (
        pd.read_csv(RES / "timing.csv", float_precision="round_trip")
        .query("cohort==@cohort")
        .set_index("case")
    )
    if list(timing.index) != list(cases):
        raise ValueError("Timing sample")
    phys = margins(scores, "physical")
    near = margins(scores, "near")
    approx = timing.mid4.to_numpy()
    calls = np.abs(approx) <= 0.01 + 1e-9
    hybrid = np.where(calls, phys, approx)
    if (
        not np.array_equal(calls, timing.fallback)
        or not np.allclose(phys, timing["clip"], atol=1e-12, rtol=0)
        or not np.allclose(hybrid, timing.hybrid, atol=1e-12, rtol=0)
    ):
        raise ValueError("Timing algorithm failed replay")
    idx = np.lexsort((cases, np.abs(near)))[: calls.sum()]
    matched = near.copy()
    matched[idx] = phys[idx]
    cost = {}
    for method in ["clip", "mid4", "hybrid"]:
        times = timing[[method + "_ms" + str(i) for i in range(3)]].to_numpy()
        if not (
            np.isfinite(times).all()
            and (times > 0).all()
            and np.array_equal(np.median(times, axis=1), timing[method + "_ms"])
        ):
            raise ValueError("Timing mismatch")
        cost[method] = np.median(times, axis=1).sum() / 1000
    res = dict(
        fallback=calls.sum(), cost_s=cost, ratio={k: cost["clip"] / v for k, v in cost.items()}
    )
    baseline = state(phys) * state(near) < 0
    for name, x in [("near", near), ("matched", matched), ("mid4", approx), ("hybrid", hybrid)]:
        strict = state(phys) * state(x) < 0
        res[name] = dict(
            **table(phys, x),
            resolved_opposite=(baseline & ~strict).sum(),
            fully_corrected=(baseline & (state(phys) == state(x))).sum(),
            new_opposite=(~baseline & strict).sum()
        )
    return res


def device():
    checks, idx, local = load("device.csv")
    _, original, ref = load("development.csv")
    if not np.array_equal(idx, original):
        raise ValueError("Device cases")
    result = dict(
        n_masks=len(checks),
        changed=(checks.changed_voxels != 0).sum(),
        total=checks.changed_voxels.sum(),
        maximum=checks.changed_voxels.max(),
    )
    for k in METHODS[:4]:
        result[k] = dict(
            max_dice=(ref[k] - local[k]).abs().to_numpy().max(),
            primary=table(margins(ref, k), margins(local, k)),
            all_pairs_changed=sum(
                table(margins(ref, k, a, b), margins(local, k, a, b))["changed"]
                for a, b in itertools.combinations(MODELS, 2)
            ),
        )
    return result


def run():
    result = {}
    all_rows = []
    for cohort, file in (("ISLES", "development.csv"), ("SOOP", "scores.csv")):
        summary, rows = analyze(cohort, file)
        result[cohort] = summary
        all_rows.extend(rows)
        summary["time"] = timings(cohort, file)
    result["replay"] = device()
    pd.DataFrame(all_rows).to_csv(RES / "pairwise.csv", index=False)
    (RES / "summary.json").write_text(
        json.dumps(result, default=lambda x: x.item(), indent=2, allow_nan=False)
    )
    for c in ["ISLES", "SOOP"]:
        print(c, result[c]["primary"], result[c]["time"]["cost_s"])


if __name__ == "__main__":
    run()
