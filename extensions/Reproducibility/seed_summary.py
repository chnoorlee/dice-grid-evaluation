"""Summarize stroke runs from numerical ledgers. No pooling of seeds or subjects."""
import argparse
import hashlib
from itertools import combinations
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
RULES = ("near", "prob", "logit")
MODELS = ("UW", "PN", "UN", "PW")
LIMIT = .005 + 1e-9


def states(x, limit=LIMIT):
    return (x > limit).astype(int) - (x < -limit).astype(int)


def ensure(test, label):
    if not test:
        raise ValueError(label)


def refine(record, scores, directory, first):
    """Separate post hoc check. Does not change any original estimate."""
    import score
    sub = "" if first == 12 else str(first)
    case, seed = record["case"], record["seed"]
    path = ROOT / "private" / ("testout" + sub) / (case + ".npz")
    hashes = json.loads((directory / "hashes.json").read_bytes())
    ensure(hashlib.sha256(path.read_bytes()).hexdigest() == hashes[case], case)
    rows = json.loads((directory / "input_audit.json").read_bytes())
    meta, = [r for r in rows if r["case"] == case]
    with np.load(path) as data:
        ref = score.unpack(data, "ref", meta["Nshape"])
        for k in (32, 64):
            margin = 0.
            for model, mult in zip(record["pair"].split("-"), (1, -1)):
                value = scores["physical"].at[case, model]
                if model.endswith("W"):
                    pred = score.unpack(data, model + "_" + seed, meta["Wshape"])
                    value = score.midpoint(ref, np.array(meta["N"]), pred, np.array(meta["W"]), k)
                margin += mult * value
            record[f"mid{k}"] = float(margin)


def summarize(data, pairs, models, seed, label, rule):
    sel = (pairs.scope == "all") & (pairs.seed == seed) & (pairs.rule == rule)
    expected = pairs.loc[sel].set_index("pair")
    mm = models.loc[(models.scope == "all") & (models.seed == seed) & (models.rule == rule)]
    ensure(len(expected) == 6 and len(mm) == 4, label)
    leaders = []
    for key, rank in (("physical", "rank_phys"), (rule, "rank_new")):
        means = data[key].mean()
        winners = means[means == means.max()].index.tolist()
        ensure(winners == mm.loc[mm[rank] == 1, "model"].tolist() and len(winners) == 1, label)
        leaders.append(winners[0])
    for a, b in combinations(MODELS, 2):
        pair = a + "-" + b
        row = expected.loc[pair]
        x, y = [data[k][a] - data[k][b] for k in ("physical", rule)]
        counts = (int((states(x) != 0).sum()), int((states(x)*states(y) == -1).sum()))
        ensure(counts == (row.eligible, row.strict), (label, rule, pair))
        means = np.array([x.mean(), y.mean()])
        ensure(np.allclose(means, [row.phys, row.sampled], rtol=0, atol=1e-13), pair)
        ensure(abs((y-x).mean() - row["shift"]) < 1e-13, pair)
        for field, tol in (("mean_raw", 1e-12), ("mean_strict", LIMIT)):
            ensure((states(means, tol).prod() == -1) == row[field], field)
    result = expected.loc["UW-PN"]
    diff = (data[rule]["UW"] - data[rule]["PN"]) - (data["physical"]["UW"] - data["physical"]["PN"])
    draws = np.random.default_rng(20261212).integers(0, len(diff), (10000, len(diff)))
    bounds = np.percentile(diff.to_numpy()[draws].mean(axis=1), [2.5, 97.5])
    ensure(np.allclose(bounds, [result.shift_lo, result.shift_hi], rtol=0, atol=1e-13), label)
    return dict(fit=label, rule=rule, eligible=result.eligible, strict=result.strict,
                rate=result.strict/result.eligible, shift=result["shift"],
                lo=result.shift_lo, hi=result.shift_hi, raw_means=expected.mean_raw.sum(),
                strict_means=expected.mean_strict.sum(),
                physical_leader=leaders[0], sampled_leader=leaders[1])


def batch(first, do_refine, cases):
    parent = ROOT if first == 12 else ROOT / f"repeat{first}"
    directory = parent / "geometry" / "results"

    def read(name):
        return pd.read_csv(directory / (name + ".csv"), dtype={"seed": str}, float_precision="round_trip")

    scores, pairs, models = map(read, ("scores", "pairs", "models"))
    scores["final_mid"] = scores.mid16.fillna(scores.mid8)
    seeds = [f"202612{first}", f"202612{first + 1}", "avg"]
    ensure(len(scores) == 624 and set(scores.seed) == set(seeds), "seed coverage")
    ensure(set(scores.case) == cases and len(cases) == 52, "test split")
    output, residuals = [], []
    flips = 0
    for seed in seeds:
        label = f"{first}/{first+1}" if seed == "avg" else seed[-2:]
        subset = scores.loc[scores.seed == seed]
        data = {k: subset.pivot(index="case", columns="model", values=k).loc[:, list(MODELS)]
                for k in ("physical", "final_mid", "mid8", *RULES)}
        ensure(all(x.shape == (52, 4) and x.notna().all().all() for x in data.values()), label)
        for a, b in combinations(MODELS, 2):
            d = {k: x[a] - x[b] for k, x in data.items()}
            different = states(d["physical"]) != states(d["final_mid"])
            for case in different.index[different]:
                rec = dict(batch=first, seed=seed, case=case, pair=a+"-"+b,
                           **{k: float(d[k].at[case]) for k in ("physical", "mid8", "final_mid")})
                if do_refine:
                    refine(rec, data, directory, first)
                residuals.append(rec)
            for rule in RULES:
                flips += int(((states(d["physical"])*states(d[rule]) == -1) !=
                              (states(d["final_mid"])*states(d[rule]) == -1)).sum())
        output.extend(summarize(data, pairs, models, seed, label, r) for r in RULES)
    diag = json.loads((directory / "accuracy.json").read_bytes())
    ensure(len(residuals) == diag["final_mid_state_mismatch"], "diagnostics")
    ensure(flips == diag["final_mid_event_mismatch"], "diagnostics")
    return output, residuals


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--refine", action="store_true", help="also use matching private held-out masks")
    args = parser.parse_args()
    if args.refine:
        import sys
        sys.path.insert(0, str(ROOT / "geometry"))
    cases = {r["case"] for r in json.loads((ROOT / "geometry/results/input_audit.json").read_bytes())
             if r["center"] == 2}
    data, residuals = [], []
    for first in (12, 14, 16):
        rows, checks = batch(first, args.refine, cases)
        data.extend(rows)
        residuals.extend(checks)
    out = pd.DataFrame(data)
    out.to_csv(ROOT / "seed_summary.csv", index=False)
    print(out.round(5).to_string(index=False))
    if args.refine:
        (ROOT / "midpoint_followup.json").write_text(json.dumps(residuals, indent=2), encoding="utf-8")
    print(residuals)


if __name__ == "__main__":
    main()

