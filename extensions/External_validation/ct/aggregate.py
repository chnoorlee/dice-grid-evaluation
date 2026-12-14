"""POST HOC FLARE22 check of the equal-organ margin and leave-one-scan-out stability."""
import csv
import hashlib
import json
import math
from pathlib import Path
from statistics import fmean

RESULTS = Path("results")
SCORES = RESULTS / "scores.csv"
METHODS = ("physical", "center", "primary", "adrenal")
ADRENALS = {"left adrenal gland", "right adrenal gland"}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_json(name):
    return json.loads((RESULTS / name).read_text(encoding="utf-8"))


def state(value, delta):
    return "A" if value > delta else "B" if value < -delta else "band"


def analyze():
    source = digest(SCORES)
    original = read_json("flare_external.json")
    extra = read_json("policy_addendum.json")["flare_exploratory"]
    if any(h != source for h in (read_json("score_receipt.json")["csv_sha256"],
                                  original["source_sha256"], extra["source_sha256"])):
        raise ValueError("Score file differs from the source of an earlier analysis")
    delta, cutoff = original["delta"], original["policy_cutoff"]
    organs = sorted(original["native"]["organs"])
    if len(organs) != 12 or not ADRENALS.issubset(organs):
        raise ValueError("Unexpected organ set")
    panel = {}
    counts = {"primary": 0, "adrenal": 0}
    with SCORES.open(newline="", encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            scan = panel.setdefault(row["case"], {})
            organ = row["label"]
            if row["dataset"] != "FLARE22" or row["scored"] != "True" or organ in scan:
                raise ValueError("Invalid or duplicated scan-organ observation")
            p = float(row["exact_a"]) - float(row["exact_b"])
            c = float(row["native_a"]) - float(row["native_b"])
            primary = abs(c) <= cutoff
            adrenal = primary or organ in ADRENALS
            counts["primary"] += int(primary)
            counts["adrenal"] += int(adrenal)
            scan[organ] = dict(physical=p, center=c, primary=p if primary else c,
                               adrenal=p if adrenal else c)
    if len(panel) != 50 or any(sorted(scan) != organs for scan in panel.values()):
        raise ValueError("A complete 50 by 12 panel is required")
    if (counts["primary"] != original["native"]["decisions"]["triage"]["recomputed"]
            or counts["adrenal"] != extra["recomputed"]):
        raise ValueError("Different selective recomputation counts")

    def averages(drop=None):
        retained = [scan for case, scan in panel.items() if case != drop]
        return {m: fmean(fmean(scan[k][m] for scan in retained) for k in organs) for m in METHODS}

    full = averages()
    for key in ("physical", "center"):
        expected = original["native"]["equal_organ"][key]["estimate"]
        if not math.isclose(full[key], expected, abs_tol=1e-13, rel_tol=0):
            raise ValueError("Mean differs from full study")
    deleted = {case: averages(case) for case in sorted(panel)}
    summary = {}
    for method, mean in full.items():
        values = [row[method] for row in deleted.values()]
        states = [state(v, delta) for v in values]
        differences = sum(state(row[method], delta) != state(row["physical"], delta)
                          for row in deleted.values())
        summary[method] = dict(mean=mean, state=state(mean, delta), loo_min=min(values),
                               loo_max=max(values), loo_disagreements_with_physical=differences,
                               loo_states={s: states.count(s) for s in ("A", "band", "B")})
    return dict(analysis="POST HOC. FLARE22 equal-organ margins, A minus B. Omit one scan at a time.",
                source_sha256=source, analysis_sha256=digest(Path(__file__)), delta=delta,
                cutoff=cutoff, recomputed=counts, summary=summary, omitted_scan=deleted)


if __name__ == "__main__":
    result = analyze()
    (RESULTS / "aggregate.json").write_text(
        json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8", newline="\n")
    print(json.dumps(result["summary"], indent=2))
