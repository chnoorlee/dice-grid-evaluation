"""Check the published tables independently of rank_reanalysis.py's aggregations.

Recompute every cohort point estimate and CT event count, then replay selected
intervals and winner frequencies. Also test ties, threshold boundaries and
undefined denominators with deliberately constructed inputs.
"""

import argparse
import csv
import gzip
import hashlib
import json
from collections import defaultdict
from itertools import combinations
from math import fsum
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
N = 10_000
THRESHOLD = .005000001
RAW = 1e-12
MODELS = ("plain", "residual", "dense", "gated", "dilated", "se")
CT_PATH = "outputs/amos22_run/amos22_scores.csv"
MRI_PATH = "revision_20261209/probability/results/scores.csv.gz"


def require(condition, *args):
    if not condition:
        raise AssertionError(args)


def close(value, expected):
    np.testing.assert_allclose(float(value), expected, atol=1e-12, rtol=0)


def read(path):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def reverse(n, s, limit=THRESHOLD):
    return min(abs(n), abs(s)) > limit and n * s < 0


def validate_gap(row, n, s):
    close(row["native"], n)
    close(row["sampled"], s)
    close(row["displacement"], s - n)
    require(int(row["strict_reversal"]) == reverse(n, s), row)
    require(int(row["raw_reversal"]) == reverse(n, s, RAW), row)
    for col, value in (("native", n), ("sampled", s)):
        require(int(row[col + "_sign"]) == np.sign(value) * (abs(value) > THRESHOLD), row)
        require(int(row[col + "_tie"]) == (abs(value) <= RAW), row)


def validate_interval(row, field, draws):
    require(int(row[field + "_undefined"]) == np.isnan(draws).sum(), row)
    lo, hi = np.nanquantile(draws, [.025, .975])
    close(row[field + "_lo"], lo)
    close(row[field + "_hi"], hi)


def validate_mri(release, output):
    data = defaultdict(list)
    for row in read(release / MRI_PATH):
        data[row["family"], row["phase"]].append(row)
    require(len(data) == 128)
    gaps = {(r["family"], r["method"], r["phase"], r["a"], r["b"]): r
            for r in read(output / "mri_gaps.csv")}
    leaders = {(r["family"], r["method"], r["phase"]): r
               for r in read(output / "mri_leaders.csv")}
    require(len(gaps) == 5760 and len(leaders) == 384)
    # Independent index resampling instead of multiplicity-weighted matrix products.
    idx = np.random.default_rng(20261212).choice(100, size=(N, 100), replace=True)
    for (family, phase), batch in data.items():
        require(len(batch) == 200)
        batch.sort(key=lambda r: (r["case"], r["label"]))

        def scores(method):
            return np.array([[float(r[f"{method}_{m}"]) for m in MODELS] for r in batch])

        baseline = scores("native")
        for method in ("nearest", "probability", "logit"):
            key = family, method, phase
            sampled = scores(method)
            left, right = baseline.mean(axis=0), sampled.mean(axis=0)
            for i, j in combinations(range(6), 2):
                row = gaps[(*key, MODELS[i], MODELS[j])]
                validate_gap(row, fsum(baseline[:, i] - baseline[:, j]) / 200,
                             fsum(sampled[:, i] - sampled[:, j]) / 200)
            winner = leaders[key]
            a, b = left.argmax(), right.argmax()
            require(winner["native_leader"] == MODELS[a] and
                    winner["sampled_leader"] == MODELS[b] and
                    int(winner["leader_changed"]) == (a != b) and
                    int(winner["strict_leader_changed"]) == reverse(left[a] - left[b],
                                                                   right[a] - right[b]), key)
            if (family, phase) != ("2x2x4", "337"):
                continue
            boot = []
            for name, values in (("native", baseline), ("sampled", sampled)):
                draws = ((values[0::2] + values[1::2]) / 2)[idx].mean(axis=1)
                first = draws.argmax(axis=1)
                ties = np.sort(draws, axis=1)[:, -1] - np.sort(draws, axis=1)[:, -2] <= RAW
                first[ties] = 6
                for i, label in enumerate((*MODELS, "tie")):
                    require(int(winner[f"draw_{name}_{label}"]) == np.sum(first == i), key)
                boot.append((draws[:, 2] - draws[:, 4], first))
            paired_change = ((boot[0][1] != boot[1][1]) &
                             (boot[0][1] < 6) & (boot[1][1] < 6))
            require(int(winner["draw_leader_changed"]) == paired_change.sum(), key)
            main = gaps[(*key, "dense", "dilated")]
            validate_interval(main, "native", boot[0][0])
            validate_interval(main, "sampled", boot[1][0])
            validate_interval(main, "displacement", boot[1][0] - boot[0][0])
    print("PASS 5760 MRI gaps, 384 leader decisions and phase 337 paired bootstrap")


def validate_ct(release, output):
    records = defaultdict(list)
    identifiers = defaultdict(set)
    organs = set()
    for row in read(release / CT_PATH):
        ids = row["split"], row["case"], row["label"]
        identifiers[ids[0]].add(ids[1])
        organs.add(ids[2])
        native = float(row["exact_a"]) - float(row["exact_b"])
        for prefix, family, phase in (("nn", row["family"], row["phase"]),
                                      ("native", "reference", "native_centers")):
            if prefix == "native" and (row["family"], row["phase"]) != ("2x", "0.125"):
                continue
            sampled = float(row[prefix + "_a"]) - float(row[prefix + "_b"])
            records[family].append((*ids, phase, native, sampled))
    means = defaultdict(list)
    counts = defaultdict(lambda: defaultdict(int))
    units = defaultdict(lambda: defaultdict(set))
    by_case = defaultdict(lambda: np.zeros(2))
    for family, group in records.items():
        for split, case, organ, phase, n, s in group:
            means[family, phase, organ].append((n, s))
            eligible = abs(n) > THRESHOLD
            decisive = abs(s) > THRESHOLD
            bands = ["all"]
            if eligible:
                bands.append("close" if abs(n) <= .02 else "larger")
            for band in bands:
                for cat in (organ, "adrenals" if "adrenal" in organ else "other_organs", "all_pooled"):
                    for part in (split, "pooled"):
                        key = family, band, part, cat
                        fields, people = counts[key], units[key]
                        fields["rows"] += 1
                        fields["native_eligible"] += eligible
                        fields["native_neutral"] += not eligible
                        fields["sampled_neutral"] += not decisive
                        fields["both_eligible"] += eligible and decisive
                        fields["eligible_to_neutral"] += eligible and not decisive
                        fields["reversed_rows"] += reverse(n, s)
                        fields["raw_reversals"] += reverse(n, s, RAW)
                        fields["native_ties"] += abs(n) <= RAW
                        fields["sampled_ties"] += abs(s) <= RAW
                        if eligible:
                            people["native_eligible_units"].add((case, organ))
                        if reverse(n, s):
                            people["units_with_reversal"].add((case, organ))
                    if family == "reference" and cat in ("all_pooled", "adrenals", "other_organs"):
                        by_case[band, cat, case] += [reverse(n, s), eligible]
    estimates = {key: np.mean(vals, axis=0) for key, vals in means.items()}
    organ_means = defaultdict(list)
    for (family, phase, organ), vals in estimates.items():
        organ_means[family, phase].append(vals)
    for key, vals in organ_means.items():
        require(len(vals) == 12)
        estimates[(*key, "organ_macro")] = np.mean(vals, axis=0)
    for row in read(output / "ct_gaps.csv"):
        validate_gap(row, *estimates.pop((row["family"], row["phase"], row["organ"])))
    require(not estimates)
    rng = np.random.default_rng(20261203)
    draws = {}
    for split in ("training", "validation"):
        size = len(identifiers[split])
        draws[split] = rng.multinomial(size, np.repeat(1 / size, size), size=N)
    rates = {}
    for row in read(output / "ct_counts.csv"):
        family, band, part, cat = key = tuple(row[t] for t in ("family", "band", "split", "group"))
        info = counts.pop(key)
        for field, value in info.items():
            require(value == int(row[field]), key, field)
        for field in ("native_eligible_units", "units_with_reversal"):
            require(len(units[key][field]) == int(row[field]), key, field)
        rates[key] = info["reversed_rows"] / info["native_eligible"]
        close(row["rate"], rates[key])
        close(row["any_rate"], len(units[key]["units_with_reversal"]) /
              len(units[key]["native_eligible_units"]))
        if family == "reference" and cat in ("all_pooled", "adrenals", "other_organs"):
            pair = np.zeros((N, 2))
            for split in draws if part == "pooled" else [part]:
                vals = np.array([by_case[band, cat, case] for case in sorted(identifiers[split])])
                pair += draws[split] @ vals
            with np.errstate(invalid="ignore"):
                validate_interval(row, "rate", pair[:, 0] / pair[:, 1])
    require(not counts)
    for row in read(output / "ct_macro.csv"):
        vals = [rates[row["family"], row["band"], row["split"], organ] for organ in organs]
        close(row["rate"], fsum(vals) / 12)
    print("PASS 117 CT gaps, 405 count strata, 27 macro estimates and 27 reference-rate intervals")


def edge_cases():
    import rank_reanalysis as engine

    near = np.array([-THRESHOLD, THRESHOLD, .006, -.006])
    np.testing.assert_array_equal(engine.direction(near), [0, 0, 1, -1])
    np.testing.assert_array_equal(engine.winners(np.array([[1, 1], [0, .1], [.1, 0]])), [2, 1, 0])
    require(engine.limits("rate", np.array([.1, np.nan]))["rate_undefined"] == 1)
    require(np.isnan(engine.ratio(0, 0)))
    print("PASS inclusive neutral band, first-place ties, undefined rates")


def validate_ranges(output):
    n = 0
    for target, cols in (("ct", ("family", "organ")), ("mri", ("family", "method", "a", "b"))):
        groups = defaultdict(list)
        for row in read(output / f"{target}_gaps.csv"):
            groups[tuple(row[c] for c in cols)].append(row)
        for row in read(output / f"{target}_ranges.csv"):
            items = groups.pop(tuple(row[c] for c in cols))
            scores = [float(x["sampled"]) for x in items]
            shifts = [float(x["displacement"]) for x in items]
            close(row["phases"], len(items))
            close(row["sampled_min"], min(scores))
            close(row["sampled_max"], max(scores))
            close(row["min_shift"], min(shifts))
            close(row["max_shift"], max(shifts))
            close(row["max_abs_shift"], max(map(abs, shifts)))
            for name in ("raw", "strict"):
                close(row[name + "_reversals"], sum(int(x[name + "_reversal"]) for x in items))
            n += 1
        require(not groups)
    require(n == 129)
    print("PASS 129 family-specific ranges")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--release", type=Path,
                        default=HERE.parents[1] / "release_20261211" / "dice-grid-evaluation")
    parser.add_argument("--output", type=Path, default=HERE / "results")
    args = parser.parse_args()
    receipt = json.loads((args.output / "receipt.json").read_text(encoding="utf-8"))
    for path, expected in [
        (HERE / "PROTOCOL.md", receipt["protocol"]["sha256"]),
        (HERE / "rank_reanalysis.py", receipt["program_sha256"]),
        *((args.release / p, h) for p, h in receipt["inputs"].items()),
        *((args.output / p, obj["sha256"]) for p, obj in receipt["outputs"].items()),
    ]:
        require(hashlib.sha256(path.read_bytes()).hexdigest() == expected, path)
    edge_cases()
    validate_mri(args.release, args.output)
    validate_ct(args.release, args.output)
    validate_ranges(args.output)

