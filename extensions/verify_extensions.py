"""Recount selected comparisons from the distributed ledgers with Python 3.9+."""
import csv
import hashlib
from pathlib import Path
from statistics import fmean

HERE = Path(__file__).resolve().parent
EXTERNAL = HERE / "External_validation"
EXPERIMENTS = HERE / "Reproducibility"
DELTA = 0.005 + 1e-9


def check(actual, expected, label):
    if actual != expected:
        raise ValueError(f"{label}: got {actual}, expected {expected}")


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def check_files():
    lines = (HERE / "SHA256SUMS.txt").read_text(encoding="utf-8").splitlines()
    for line in lines:
        expected, name = line.split("  ", 1)
        check(hashlib.sha256((HERE / name).read_bytes()).hexdigest(), expected, name)
    print(f"Verified {len(lines)} extension files.")


def counts(pairs):
    eligible = [(x, y) for x, y in pairs if abs(x) > DELTA]
    return len(eligible), sum(abs(y) > DELTA and x * y < 0 for x, y in eligible)


def check_ct():
    rows = read(EXTERNAL / "ct/results/scores.csv")
    check((len(rows), len({r["case"] for r in rows}), len({r["label"] for r in rows}),
           len({(r["case"], r["label"]) for r in rows})), (600, 50, 12, 600), "FLARE22 panel")
    pairs = [(float(r["exact_margin"]), float(r["native_margin"])) for r in rows]
    check(counts(pairs), (564, 2), "FLARE22 center sampling")
    revised = [(x, x if abs(y) <= 0.02 else y) for x, y in pairs]
    number = sum(abs(y) <= 0.02 for x, y in pairs)
    check(number, 136, "FLARE22 recomputed")
    check(counts(revised), (564, 0), "FLARE22 after recomputation")
    means = tuple(round(fmean(values), 5) for values in zip(*revised))
    check(means, (-0.00427, -0.00895), "FLARE22 physical and hybrid means")
    print(f"FLARE22: 2/564 reversals, 0 after {number}/600 recomputations.")
    print(f"Full physical mean {means[0]:.5f}, selective mean {means[1]:.5f}.")


def check_stroke():
    folder = EXTERNAL / "eval/results"
    paired = read(folder / "paired.csv")
    extra = [r for r in paired if r["mode"] == "brain"]
    primary = read(folder / "SOOP_margins.csv")
    check({r["case"] for r in extra}.isdisjoint({r["case"] for r in primary}),
          True, "SOOP disjoint case codes")
    panels = [
        ("ISLES", read(folder / "ISLES_margins.csv"), 52, 51, 4),
        ("SOOP primary", primary, 256, 214, 0),
        ("SOOP post hoc input masking", extra, 96, 94, 4),
    ]
    for label, rows, total, eligible, strict in panels:
        check((len(rows), len({r["case"] for r in rows})), (total, total), label)
        pairs = [(float(r["physical"]), float(r["near"])) for r in rows]
        check(counts(pairs), (eligible, strict), label)
        print(f"{label}: {strict}/{eligible} reversals in {total} entries.")


def check_archives():
    rows = read(EXPERIMENTS / "lattice/final/orders_ledger.csv")
    reversed_rows = [r for r in rows if r["reversal"] == "1"]
    both = sum(r["decomposition"] == "both" for r in reversed_rows)
    check((len(rows), len(reversed_rows), both), (12000, 1064, 718), "Hippocampal archive")
    summary = read(EXPERIMENTS / "amos_lattice/results/summary.csv")
    result = [(int(r["n"]), int(r["opposite_strict"])) for r in summary
              if r["group"] == "reversal" and r["family"] == "fraction"]
    check(result, [(451, 199)], "AMOS22 fraction summary")
    print("Opposite winners supported in at least 718/1064 hippocampal reversals.")
    print("AMOS22 fixed predictions: 199/451 in the stored fraction summary.")


if __name__ == "__main__":
    check_files()
    check_ct()
    check_stroke()
    check_archives()
