"""Patient-paired reanalysis of the two published score ledgers. See PROTOCOL.md."""

from __future__ import annotations

import argparse
import hashlib
import json
from itertools import combinations, product
from pathlib import Path
import platform

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
MRI_FILE = "revision_20261209/probability/results/scores.csv.gz"
CT_FILE = "outputs/amos22_run/amos22_scores.csv"
PRIOR_COUNTS = "revision_20261209/probability/results/summary.csv"
PRIOR_MEANS = "revision_20261209/probability/results/cohort_means.csv"
HASHES = {
    MRI_FILE: "1bc502d818d99db3275aebe323355ebec31327c8062555868142c823da6724bd",
    CT_FILE: "5857a6bbfe518f8cda3a6d5d772e3bce367ae1dd61d72c414a57604ddade9e36",
    PRIOR_COUNTS: "839cf88a40a6485d5bd80664004895fe1f703dd56be5e5861ee6e4ad9bfd7fb2",
    PRIOR_MEANS: "3f7fda643a5e09d07cb9ed1217d9577f638fcddc365e06784553f73ca3a85f50",
}
B = 10_000
TOL = 0.005 + 1e-9
RAW = 1e-12
MODELS = ("plain", "residual", "dense", "gated", "dilated", "se")
PAIRS = np.array(list(combinations(range(len(MODELS)), 2)))
MRI_PHASES = ["".join(p) for p in product("1357", repeat=3)]
CT_PHASES = ["0.125", "0.375", "0.625", "0.875"]
CT_SPLITS = {"training": 200, "validation": 100}


def check(ok, message):
    if not ok:
        raise ValueError(message)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def validate_scores(table):
    a = table.to_numpy()
    check(np.isfinite(a).all() and a.min() >= 0 and a.max() <= 1, "Invalid Dice score")


def direction(gap, tol=TOL):
    return np.where(gap > tol, 1, np.where(gap < -tol, -1, 0))


def ratio(num, den):
    return np.divide(num, den, out=np.full(np.shape(num), np.nan), where=np.asarray(den) > 0)


def limits(field, draws):
    valid = draws[np.isfinite(draws)]
    lo, hi = np.percentile(valid, [2.5, 97.5]) if len(valid) else (np.nan, np.nan)
    return {field + "_lo": lo, field + "_hi": hi,
            field + "_undefined": len(draws) - len(valid)}


def contrast(native, sampled, boot_native, boot_sampled):
    sn, ss = int(direction(native)), int(direction(sampled))
    rn, rs = int(direction(native, RAW)), int(direction(sampled, RAW))
    return dict(
        native=native, sampled=sampled, displacement=sampled - native,
        native_sign=sn, sampled_sign=ss, raw_reversal=int(rn * rs < 0),
        native_tie=int(rn == 0), sampled_tie=int(rs == 0),
        strict_reversal=int(sn * ss < 0),
        **limits("native", boot_native), **limits("sampled", boot_sampled),
        **limits("displacement", boot_sampled - boot_native),
    )


def summarize_ranges(rows, keys):
    d = pd.DataFrame(rows)
    d["native_eligible"] = d.native_sign.ne(0)
    d["eligible_to_neutral"] = d.native_eligible & d.sampled_sign.eq(0)
    d["abs_shift"] = d.displacement.abs()
    return d.groupby(keys, sort=False, as_index=False).agg(
        phases=("phase", "size"), native=("native", "first"),
        native_lo=("native_lo", "first"), native_hi=("native_hi", "first"),
        sampled_min=("sampled", "min"), sampled_max=("sampled", "max"),
        min_shift=("displacement", "min"), max_shift=("displacement", "max"),
        max_abs_shift=("abs_shift", "max"), raw_reversals=("raw_reversal", "sum"),
        native_eligible=("native_eligible", "sum"),
        eligible_to_neutral=("eligible_to_neutral", "sum"),
        strict_reversals=("strict_reversal", "sum"),
    )


def winners(x):
    """Final index indicates a tie. Never silently break a tie in favour of model 0."""
    tied = (x.max(axis=-1, keepdims=True) - x <= RAW).sum(axis=-1) > 1
    return np.where(tied, x.shape[-1], x.argmax(axis=-1))


def winner_record(native, sampled, boot_native, boot_sampled):
    n, s = int(winners(native)), int(winners(sampled))
    bn, bs = winners(boot_native), winners(boot_sampled)
    labels = (*MODELS, "tie")
    unique = n < len(MODELS) and s < len(MODELS)
    changed = unique and n != s
    strict = changed and native[n] - native[s] > TOL and sampled[s] - sampled[n] > TOL
    usable = (bn < len(MODELS)) & (bs < len(MODELS))
    return dict(
        native_leader=labels[n], sampled_leader=labels[s],
        unique_both=int(unique), leader_changed=int(changed), strict_leader_changed=int(strict),
        draw_unique_both=usable.sum(), draw_leader_changed=((bn != bs) & usable).sum(),
        **{f"{key}_{label}": (values == i).sum()
           for key, values in (("draw_native", bn), ("draw_sampled", bs))
           for i, label in enumerate(labels)},
    )


def paired_differences(arr):
    return arr[..., PAIRS[:, 0]] - arr[..., PAIRS[:, 1]]


def mri_weights():
    indices = np.random.default_rng(20261212).integers(0, 100, size=(B, 100))
    return np.array([np.bincount(row, minlength=100) for row in indices], dtype=float)


def mri_counts(native, sampled):
    n = paired_differences(native)
    s = paired_differences(sampled)
    eligible = np.abs(n) > TOL
    neutral = np.abs(s) <= TOL
    strict = direction(n) * direction(s) < 0
    raw = direction(n, RAW) * direction(s, RAW) < 0
    return dict(
        rows=n.size, native_eligible=eligible.sum(), native_neutral=(~eligible).sum(),
        sampled_neutral=neutral.sum(), native_ties=(np.abs(n) <= RAW).sum(),
        sampled_ties=(np.abs(s) <= RAW).sum(),
        both_eligible=(eligible & ~neutral).sum(),
        eligible_to_neutral=(eligible & neutral).sum(),
        native_eligible_units=eligible.any(axis=0).sum(),
        reversed_rows=strict.sum(), units_with_reversal=strict.any(axis=0).sum(),
        raw_reversals=raw.sum(),
    )


def analyze_mri(data, prior, prior_means):
    families = ["2x2x2", "2x2x4"]
    rules = ("nearest", "probability", "logit")
    index = ["family", "phase", "case", "label"]
    ordered = data.set_index(index).sort_index()
    cases = sorted(data.case.unique())
    expected = pd.MultiIndex.from_product([families, MRI_PHASES, cases, [1, 2]])
    check(len(cases) == 100 and ordered.index.equals(expected), "Incomplete MRI grid")
    cols = [f"{rule}_{model}" for rule in ("native", *rules) for model in MODELS]
    validate_scores(ordered[cols])
    array = ordered[cols].to_numpy().reshape(2, 64, 100, 2, 4, 6)
    check(prior_means.index.equals(pd.MultiIndex.from_product([families, MRI_PHASES])),
          "Incomplete MRI prior cohort table")
    np.testing.assert_allclose(array.mean(axis=(2, 3)).reshape(128, 24),
                               prior_means[cols].to_numpy(), atol=1e-12, rtol=0)
    native = array[0, 0, :, :, 0, :]
    check((array[..., 0, :] == native).all(), "Native MRI values vary with phase")
    weights = mri_weights()
    volumes = native.mean(axis=1)
    means = volumes.mean(axis=0)
    boot = weights @ volumes / 100
    boot_gap = paired_differences(boot)
    counts, rows, leaders = [], [], []
    for i, family in enumerate(families):
        for j, rule in enumerate(rules, 1):
            sampled = array[i, :, :, :, j, :]
            per_volume = sampled.mean(axis=2)
            cohort = per_volume.mean(axis=1)
            conditions = dict(family=family, method=rule)
            for level, source, result in (
                ("volume_label", native, sampled), ("cohort", means, cohort)
            ):
                values = mri_counts(np.broadcast_to(source, result.shape), result)
                previous = prior.loc[family, rule, level].to_dict()
                check(all(values[k] == v for k, v in previous.items()),
                      f"Prior MRI {family}/{rule}/{level} totals differ")
                counts.append(dict(**conditions, level=level, **values))
            for p, phase in enumerate(MRI_PHASES):
                key = dict(**conditions, phase=phase)
                sampled_boot = weights @ np.ascontiguousarray(per_volume[p]) / 100
                leaders.append(dict(**key, **winner_record(means, cohort[p], boot, sampled_boot)))
                bg = paired_differences(sampled_boot)
                for k, (a, b) in enumerate(PAIRS):
                    rows.append(dict(**key, a=MODELS[a], b=MODELS[b], **contrast(
                        means[a] - means[b], cohort[p, a] - cohort[p, b],
                        boot_gap[:, k], bg[:, k])))
    return {
        "mri_counts": pd.DataFrame(counts), "mri_leaders": pd.DataFrame(leaders),
        "mri_gaps": pd.DataFrame(rows),
        "mri_ranges": summarize_ranges(rows, ["family", "method", "a", "b"]),
    }



def ct_weights():
    """Generate matched scan counts in the same split order as the original analysis."""
    rng = np.random.default_rng(20261203)
    draws = [rng.multinomial(size, np.full(size, 1 / size), size=B)
             for size in CT_SPLITS.values()]
    return np.concatenate(draws, axis=1).astype(float)


def ct_arrays(frame):
    """Convert sparse case-organ records to a scan-by-organ array with explicit missingness."""
    check(frame.dataset.eq("amos22").all() and frame.reference_mass.gt(0).all(),
          "Unexpected data source or reference mass")
    unique = frame[["split", "case"]].drop_duplicates()
    check(unique.case.is_unique and unique.split.value_counts().to_dict() == CT_SPLITS,
          "Unexpected split membership")
    cases, splits = [], []
    for split, size in CT_SPLITS.items():
        cases.extend(sorted(unique.case[unique.split == split]))
        splits.extend([split] * size)
    organs = sorted(frame.label.unique())
    check(len(organs) == 12 and sum("adrenal" in name for name in organs) == 2,
          "Unexpected organ set")
    validate_scores(frame[["exact_a", "exact_b", "native_a", "native_b", "nn_a", "nn_b"]])
    key = ["case", "label"]
    index = pd.MultiIndex.from_product([cases, organs], names=key)
    first = frame.drop_duplicates(key).set_index(key).reindex(index)
    check(first.exact_a.notna().sum() == 3572, "Incorrect number of positive CT pairs")
    expected = first.index[first.exact_a.notna()]
    exact = first.exact_a - first.exact_b
    sampled = first.native_a - first.native_b
    check(np.array_equal(direction(exact[expected]) != 0, first.exact_eligible.loc[expected]),
          "Eligibility does not match the archived CT flags")
    settings = {("reference", "native_centers"): sampled}
    for family, phase in product(("2x", "2x-2x-4x"), CT_PHASES):
        sub = frame.loc[(frame.family == family) & (frame.phase == phase)].set_index(key)
        check(sub.index.is_unique and set(sub.index) == set(expected), "Incomplete CT settings")
        cols = ["exact_a", "exact_b", "native_a", "native_b", "reference_mass",
                "exact_eligible", "native_reversal", "native_neutral"]
        check(sub[cols].loc[expected].equals(first[cols].loc[expected].astype(sub[cols].dtypes)),
              "Phase-dependent CT input or native score")
        settings[family, phase] = (sub.nn_a - sub.nn_b).reindex(index)
        for field, vals in (("native", sampled), ("coarse", settings[family, phase])):
            a, b = direction(exact[expected]), direction(vals[expected])
            check(np.array_equal(a * b < 0, sub.loc[expected, field + "_reversal"]) and
                  np.array_equal((a != 0) & (b == 0), sub.loc[expected, field + "_neutral"]),
                  "Event does not match the archived CT flags")
    check(len(frame) == len(expected) * (len(settings) - 1), "Unexpected extra CT setting")
    gaps = np.stack([exact, *settings.values()], axis=-1)
    return (gaps.reshape(len(cases), len(organs), -1), list(settings), np.array(splits), organs)


def ct_mean(gaps, settings, organs, weights):
    present = np.isfinite(gaps[..., 0])
    check((np.isfinite(gaps) == present[..., None]).all(), "Inconsistent CT availability")
    sums = weights @ np.nan_to_num(gaps).reshape(len(gaps), -1)
    denom = weights @ present.astype(float)
    check((denom > 0).all(), "CT resample lacks an entire organ")
    sampled = sums.reshape(len(weights), len(organs), -1) / denom[..., None]
    mean = np.nanmean(gaps, axis=0)
    rows = []
    for idx, name in enumerate([*organs, "organ_macro"]):
        if name == "organ_macro":
            obs, draws = mean.mean(axis=0), sampled.mean(axis=1)
        else:
            obs, draws = mean[idx], sampled[:, idx, :]
        for column, (family, phase) in enumerate(settings, 1):
            rows.append(dict(
                family=family, phase=phase, organ=name,
                **contrast(obs[0], obs[column], draws[:, 0], draws[:, column])))
    return rows


def ct_ratio_counts(gaps, phase_indices, keep):
    """Collapse phases inside case-organ before scan resampling. keep selects a gap band."""
    reference = gaps[:, :, 0, None]
    sampled = gaps[:, :, phase_indices]
    available = np.isfinite(reference) & keep[..., None]
    eligible = available & (np.abs(reference) > TOL)
    strict = eligible & (direction(reference) * direction(sampled) < 0)
    neutral = np.abs(sampled) <= TOL
    raw = direction(reference, RAW) * direction(sampled, RAW) < 0
    m = len(phase_indices)
    return {
        "rows": available[..., 0] * m,
        "native_eligible": eligible[..., 0] * m,
        "native_neutral": (available & ~eligible)[..., 0] * m,
        "both_eligible": (eligible & ~neutral).sum(axis=-1),
        "eligible_to_neutral": (eligible & neutral).sum(axis=-1),
        "sampled_neutral": (available & neutral).sum(axis=-1),
        "native_eligible_units": eligible[..., 0],
        "reversed_rows": strict.sum(axis=-1),
        "units_with_reversal": strict.any(axis=-1),
        "raw_reversals": (raw & available).sum(axis=-1),
        "native_ties": ((np.abs(reference) <= RAW) & available)[..., 0] * m,
        "sampled_ties": ((np.abs(sampled) <= RAW) & available).sum(axis=-1),
    }


def ct_rates(gaps, settings, splits, organs, weights):
    """Event rates are pooled ratios. Macro rates require 12 defined ratios per draw."""
    group_index = {name: np.array([k]) for k, name in enumerate(organs)}
    adrenal = np.array(["adrenal" in organ for organ in organs])
    group_index.update({
        "all_pooled": np.arange(len(organs)),
        "adrenals": np.where(adrenal)[0], "other_organs": np.where(~adrenal)[0],
    })
    pairs = []
    macro = []
    magnitude = np.abs(gaps[..., 0])
    bands = {"all": np.isfinite(magnitude), "close": (magnitude > TOL) & (magnitude <= .02),
             "larger": magnitude > .02}
    for family in dict.fromkeys(f for f, _ in settings):
        indices = [i for i, (f, _) in enumerate(settings, 1) if f == family]
        for band, keep in bands.items():
            counts = ct_ratio_counts(gaps, indices, keep)
            matrix = np.stack(list(counts.values()), axis=-1)
            for split in ["pooled", *CT_SPLITS]:
                active = np.ones(len(gaps), dtype=bool) if split == "pooled" else splits == split
                stats = dict(family=family, band=band, split=split)
                totals = matrix[active].sum(axis=0)
                outcome = np.stack([counts["reversed_rows"], counts["native_eligible"],
                                    counts["units_with_reversal"], counts["native_eligible_units"]],
                                   axis=-1)
                draws = weights[:, active] @ outcome[active].reshape(active.sum(), -1)
                draws = draws.reshape(len(weights), len(organs), 4)
                for group, idx in group_index.items():
                    n = dict(zip(counts, totals[idx].sum(axis=0)))
                    rev, eligible, any_rev, units = draws[:, idx, :].sum(axis=1).T
                    pairs.append(dict(
                        **stats, group=group, **n,
                        rate=ratio(n["reversed_rows"], n["native_eligible"]).item(),
                        **limits("rate", ratio(rev, eligible)),
                        any_rate=ratio(n["units_with_reversal"], n["native_eligible_units"]).item(),
                        **limits("any_rate", ratio(any_rev, units))))
                ratios = ratio(counts["reversed_rows"][active].sum(axis=0),
                               counts["native_eligible"][active].sum(axis=0))
                draw_rates = ratio(draws[..., 0], draws[..., 1])
                macro.append(dict(**stats, organs_defined=np.isfinite(ratios).sum(),
                                  rate=ratios.mean(), **limits("rate", draw_rates.mean(axis=1))))
    return pd.DataFrame(pairs), pd.DataFrame(macro)


def analyze_ct(data):
    gaps, settings, splits, organs = ct_arrays(data)
    weights = ct_weights()
    rows = ct_mean(gaps, settings, organs, weights)
    events, macro = ct_rates(gaps, settings, splits, organs, weights)
    return {
        "ct_gaps": pd.DataFrame(rows),
        "ct_ranges": summarize_ranges(rows, ["family", "organ"]),
        "ct_counts": events,
        "ct_macro": macro,
    }


def run(release, output):
    lock = json.loads((HERE / "LOCK.json").read_text(encoding="utf-8-sig"))
    check(sha(HERE / "PROTOCOL.md") == lock["sha256"], "Protocol digest mismatch")
    for name, expected in HASHES.items():
        check(sha(release / name) == expected, f"Released input digest mismatch for {name}")
    def ledger(name):
        return pd.read_csv(release / name, dtype={"phase": str}, float_precision="round_trip")
    prior = ledger(PRIOR_COUNTS).set_index(["family", "method", "level"]).sort_index()
    prior_means = ledger(PRIOR_MEANS).set_index(["family", "phase"]).sort_index()
    tables = {**analyze_ct(ledger(CT_FILE)), **analyze_mri(ledger(MRI_FILE), prior, prior_means)}
    output.mkdir(parents=True, exist_ok=True)
    receipt = dict(
        protocol=lock, python=platform.python_version(), numpy=np.__version__, pandas=pd.__version__,
        program_sha256=sha(Path(__file__)), inputs=HASHES, draws=B, mri_seed=20261212,
        ct_seed=20261203, outputs={})
    for name, df in tables.items():
        path = output / f"{name}.csv"
        df.to_csv(path, index=False, lineterminator="\n", float_format="%.16g")
        receipt["outputs"][path.name] = dict(rows=len(df), sha256=sha(path))
        print(path.name, len(df), flush=True)
    (output / "receipt.json").write_text(json.dumps(receipt, indent=2), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--release", type=Path,
                        default=HERE.parents[1] / "release_20261211" / "dice-grid-evaluation")
    parser.add_argument("--output", type=Path, default=HERE / "results")
    args = parser.parse_args()
    run(args.release, args.output)
