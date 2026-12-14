"""Paired scan bootstrap and the fixed 0.02 triage policy for two CT panels."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

from audit import RESULTS, digest, json_text, require
from score import BAND, STRUCTURES, TOL

DRAW_COUNT = 10_000
SEED = 20261213
AMOS_DIGEST = "5857a6bbfe518f8cda3a6d5d772e3bce367ae1dd61d72c414a57604ddade9e36"
COLUMNS = ["exact_a", "exact_b", "native_a", "native_b"]


def load_table(path, is_amos):
    if is_amos:
        require(digest(path) == AMOS_DIGEST, "Unexpected AMOS22 score table")
    else:
        receipt = json.loads((RESULTS / "score_receipt.json").read_text())
        require(digest(path) == receipt["csv_sha256"], "Changed FLARE22 score table")
    with path.open(newline="") as f:
        rows = list(csv.DictReader(f))
    n = 300 if is_amos else 50
    names = sorted({r["case"] for r in rows})
    require(len(names) == n, "Missing scans")
    organ = list(STRUCTURES)
    keys = COLUMNS if is_amos else COLUMNS + ["fov_a", "fov_b"]
    cube = np.full((n, len(organ), len(keys)), np.nan)
    labels = {}
    counts = np.zeros(cube.shape[:2], dtype=int)
    for r in rows:
        case, name = r["case"], r["label"]
        split = r.get("split", "all")
        require(labels.setdefault(case, split) == split, "Inconsistent split")
        i, j = names.index(case), organ.index(name)
        counts[i, j] += 1
        if not is_amos and r["scored"] != "True":
            require(int(r["reference_count"]) == 0, "Unexpected unscored organ")
            continue
        values = np.array([float(r[k]) for k in keys])
        require(np.all((values >= 0) & (values <= 1)), "Out of range Dice")
        if counts[i, j] > 1:
            require(np.array_equal(cube[i, j], values), "Repeated phase scores disagree")
        cube[i, j] = values
    if is_amos:
        require(np.all((counts == 0) | (counts == 8)) and np.count_nonzero(counts) == 3572,
                "AMOS22 phase set incomplete")
    else:
        require(np.all(counts == 1), "FLARE22 rows incomplete")
    return cube, np.array([labels[k] for k in names]), rows


def bootstrap(splits):
    rng = np.random.default_rng(SEED)
    w = np.ones((DRAW_COUNT + 1, len(splits)))
    for label in sorted(set(splits)):
        idx = np.flatnonzero(splits == label)
        n = len(idx)
        w[1:, idx] = rng.multinomial(n, np.full(n, 1 / n), size=DRAW_COUNT)
    return w


def divide(num, den):
    return np.divide(num, den, out=np.full_like(num, np.nan, dtype=float), where=den != 0)


def interval(values):
    samples = values[1:]
    valid = samples[np.isfinite(samples)]
    bounds = np.percentile(valid, [2.5, 97.5]).tolist() if valid.size else [None, None]
    return dict(estimate=float(values[0]) if np.isfinite(values[0]) else None,
                ci95=bounds, undefined_draws=int(len(samples) - valid.size))


def state(x, delta=BAND):
    return np.asarray(x > delta, int) - np.asarray(x < -delta, int)


def audit_rule(p, c, w):
    eligible = np.isfinite(p)
    reverse = state(p) * state(c) < 0
    disagreement = (state(p) != state(c)) & eligible
    comparison_counts = w @ eligible.sum(1)
    reversal_counts = w @ reverse.sum(1)
    conflict_counts = w @ disagreement.sum(1)
    rules = {}
    for key, use in (("never", np.zeros_like(eligible)), ("triage", np.abs(c) <= .02), ("always", eligible)):
        scans = np.any(use, axis=1)
        missed = reverse & ~use
        residual = disagreement & ~use
        hybrid = np.where(use, p, c)
        require(np.array_equal(residual, state(p) != state(hybrid)), "Policy state mismatch")
        rules[key] = dict(recomputed=int(use.sum()), scans_touched=int(scans.sum()),
                          captured_reversals=int((reverse & use).sum()), missed_reversals=int(missed.sum()),
                          residual_disagreements=int(residual.sum()), residual_scans=int(residual.any(1).sum()),
                          recomputed_fraction=interval(divide(w @ use.sum(1), comparison_counts)),
                          scan_fraction=interval((w @ scans) / w.shape[1]),
                          reversal_capture=interval(divide(w @ (reverse & use).sum(1), reversal_counts)),
                          disagreement_capture=interval(divide(w @ (disagreement & use).sum(1), conflict_counts)),
                          residual_fraction=interval(divide(w @ residual.sum(1), comparison_counts)))
    return rules


def panel(cube, w, sampled):
    p = cube[:, :, 0] - cube[:, :, 1]
    c = cube[:, :, sampled] - cube[:, :, sampled + 1]
    valid = np.isfinite(p)
    require(np.array_equal(valid, np.isfinite(c)), "Inconsistent missingness")
    physical, center = state(p), state(c)
    strict = physical != 0
    flip = physical * center < 0
    close = strict & (np.abs(p) <= .02 + TOL)
    masks = dict(positive_reference=valid, physical_strict=strict, strict_reversals=flip,
                 entered_band=strict & (center == 0), exited_band=(physical == 0) & (center != 0),
                 disagreements=physical != center, raw_sign_flips=state(p, TOL) * state(c, TOL) < 0,
                 close_strict=close, close_reversals=close & flip)
    counts = {k: w @ v for k, v in masks.items()}
    arrays = dict(physical=p, center=c, center_minus_physical=c-p, absolute_shift=np.abs(c-p),
                  physical_a=cube[:, :, 0], physical_b=cube[:, :, 1],
                  center_a=cube[:, :, sampled], center_b=cube[:, :, sampled + 1])
    sums = {k: w @ np.nan_to_num(x) for k, x in arrays.items()}
    ratios = {"strict_rate": ("strict_reversals", "physical_strict"),
              "close_rate": ("close_reversals", "close_strict"),
              "disagreement_rate": ("disagreements", "positive_reference")}
    for k in sums:
        ratios[k] = (k, "positive_reference")
    all_values = {**counts, **sums}
    org = {k: divide(all_values[num], counts[den]) for k, (num, den) in ratios.items()}

    def pooled(slc):
        totals = {k: a[:, slc].sum(1) for k, a in all_values.items()}
        d = {k: int(totals[k][0]) for k in counts}
        d.update({k: interval(divide(totals[num], totals[den])) for k, (num, den) in ratios.items()})
        return d

    lines = {}
    for j, name in enumerate(STRUCTURES):
        row = {k: int(a[0, j]) for k, a in counts.items()}
        row.update({k: interval(a[:, j]) for k, a in org.items()})
        row["mean_reversal"] = bool(state(org["physical"][0, j]) * state(org["center"][0, j]) < 0)
        row["mean_state_changed"] = bool(state(org["physical"][0, j]) != state(org["center"][0, j]))
        lines[name] = row
    macro = {k: interval(divide(np.nansum(a, axis=1), np.isfinite(a).sum(1))) for k, a in org.items()}
    macro["defined_organs"] = {k: int(np.isfinite(a[0]).sum()) for k, a in org.items()}
    return dict(pooled=pooled(slice(None)), adrenal_pooled=pooled(slice(-2, None)), equal_organ=macro,
                organs=lines, reversed_organ_means=[k for k, row in lines.items() if row["mean_reversal"]],
                changed_organ_states=[k for k, row in lines.items() if row["mean_state_changed"]],
                decisions=audit_rule(p, c, w))


def summarize(is_amos, source):
    cube, splits, rows = load_table(source, is_amos)
    weights = bootstrap(splits)
    output = dict(source_sha256=digest(source), analysis_sha256=digest(Path(__file__)),
                  scans=len(cube), split_sizes={s: int(np.sum(splits == s)) for s in sorted(set(splits))},
                  bootstrap_draws=DRAW_COUNT, seed=SEED, delta=BAND, policy_cutoff=.02,
                  absent_references=int(np.isnan(cube[:, :, 0]).sum()), native=panel(cube, weights, 2))
    if not is_amos:
        output["fov"] = panel(cube, weights, 4)
        output["clipped_score_changes"] = int(np.sum(np.abs(cube[:, :, 2:4]-cube[:, :, 4:6]) > TOL))
        scored = [r for r in rows if r["scored"] == "True"]
        output["verification"] = dict(max_physical_error=max(float(r["verify_physical_error"]) for r in scored),
                                      centers_checked=sum(r["verify_centers"] == "True" for r in scored),
                                      empty_totalseg=sum(int(r["totalseg_count"]) == 0 for r in scored),
                                      empty_swin=sum(int(r["swin_count"]) == 0 for r in scored))
    filename = "amos_development" if is_amos else "flare_external"
    (RESULTS / (filename + ".json")).write_text(json_text(output))
    main = output["native"]
    print(filename, "scans", len(cube), "absent references", output["absent_references"])
    for key in ("positive_reference", "physical_strict", "strict_reversals", "disagreements", "entered_band",
                "exited_band", "raw_sign_flips", "close_strict", "close_reversals", "strict_rate",
                "center_minus_physical", "absolute_shift"):
        print(key, main["pooled"][key])
    print("equal-organ", main["equal_organ"]["strict_rate"], main["equal_organ"]["center_minus_physical"])
    print("reversed means", main["reversed_organ_means"], "changed states", main["changed_organ_states"])
    print("triage", main["decisions"]["triage"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=["amos", "flare", "both"], default="both", nargs="?")
    parser.add_argument("--amos", type=Path, default=Path("../../outputs/amos22_run/amos22_scores.csv"))
    args = parser.parse_args()
    if args.dataset in ("amos", "both"):
        summarize(True, args.amos)
    if args.dataset in ("flare", "both"):
        summarize(False, RESULTS / "scores.csv")
