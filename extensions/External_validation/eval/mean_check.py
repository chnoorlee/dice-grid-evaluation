"""Post hoc replay of mean decisions and tolerance sensitivity. See MEAN_CHECK.md."""
import csv
import json
import math
from fractions import Fraction
from pathlib import Path

HERE = Path(__file__).resolve().parent
RES = HERE / "results"
CT = HERE.parent / "ct"
GRID = (0, 0.0025, 0.005, 0.010, 0.020)


def read(path):
    with path.open(newline="", encoding="utf-8-sig") as stream:
        yield from csv.DictReader(stream)


def state(x, tol):
    edge = tol + 1e-9
    return int(x > edge) - int(x < -edge)


def endpoint(total, n, direction):
    # The rational sum is exact for the stored binary floats. Round only once.
    exact = total / n
    rounded = float(exact)
    if (direction < 0 and rounded > exact) or (direction > 0 and rounded < exact):
        return math.nextafter(rounded, direction * math.inf)
    return rounded


def decide(intervals, obtain, tol, widest, trace=None):
    """Return the first conclusive interval. Only obtain() can see a revealed score."""
    if not intervals or not all(math.isfinite(l) and math.isfinite(h) and l <= h
                                for l, h in intervals.values()):
        raise ValueError("Invalid intervals")
    order = sorted(intervals)
    if widest:
        order.sort(key=lambda k: intervals[k][1] - intervals[k][0], reverse=True)
    lo, hi = (sum(Fraction(pair[i]) for pair in intervals.values()) for i in (0, 1))
    n = len(order)
    start = [endpoint(lo, n, -1), endpoint(hi, n, 1)]
    for count in range(n + 1):
        a, b = endpoint(lo, n, -1), endpoint(hi, n, 1)
        if trace is not None:
            trace.append((count, a, b))
        if state(a, tol) == state(b, tol):
            return dict(initial=start, final=[a, b], calls=count, decision=state(a, tol))
        if count == n:
            raise ArithmeticError("Mean indistinguishable from guarded cutoff at float precision")
        k = order[count]
        l, h = intervals[k]
        value = Fraction(obtain(k))
        if not l <= value <= h:
            raise ArithmeticError("Revealed value outside enclosure")
        lo += value - Fraction(l)
        hi += value - Fraction(h)


def mri():
    scores, bounds = {}, {}
    for r in read(RES / "transfer.csv"):
        key = r["mode"], r["case"]
        if key in scores:
            raise ValueError("Repeated MRI score")
        scores[key] = float(r["physical"]), float(r["near"])
    for file, panel, prefix in [("enclosure.csv", "cohort", ""), ("paired.csv", "mode", "bound_")]:
        for r in read(RES / file):
            key = r[panel], r["case"]
            if key in bounds or abs(scores[key][0] - float(r["physical"])) > 1e-12:
                raise ValueError("Repeated or inconsistent MRI comparison")
            bounds[key] = float(r[prefix + "low"]), float(r[prefix + "high"])
    if bounds.keys() != scores.keys() or len(bounds) != 500:
        raise ValueError("Missing MRI inputs")
    for name, n in [("ISLES", 52), ("SOOP", 256), ("raw", 96), ("brain", 96)]:
        cases = {k: pair for (m, k), pair in scores.items() if m == name}
        ranges = {k: bounds[name, k] for k in cases}
        if len(cases) != n or any(not math.isfinite(p) or not math.isfinite(s) for p, s in cases.values()):
            raise ArithmeticError("Check MRI enclosures")
        yield name, cases, ranges


def ct():
    for name, path, n, repeat in [
        ("AMOS22", CT / "original/amos22_scores.csv", 3572, 8),
        ("FLARE22", CT / "results/scores.csv", 600, 1),
    ]:
        cases, counts = {}, {}
        for r in read(path):
            k = r["case"], r["label"]
            a, b, c, d = (float(r[t]) for t in ("exact_a", "exact_b", "native_a", "native_b"))
            if not all(0 <= v <= 1 for v in (a, b, c, d)):
                raise ValueError("Invalid CT score")
            if cases.setdefault(k, (a - b, c - d)) != (a - b, c - d):
                raise ValueError("Inconsistent repeated CT margins")
            counts[k] = counts.get(k, 0) + 1
        if len(cases) != n or set(counts.values()) != {repeat}:
            raise ValueError("Check CT records")
        yield name, cases, None


def mean(values):
    return float(sum(map(Fraction, values)) / len(values))


def analyze(name, cases, ranges, panel):
    p, s = zip(*cases.values())
    out = dict(n=len(p), sweep=[])
    if name != "AMOS22":
        out.update(physical_mean=mean(p), sampled_mean=mean(s))
    if name == "FLARE22":
        out["selective_mean"] = mean([x if abs(y) <= 0.02 else y for x, y in cases.values()])
    if ranges:
        errors = [max(0.0, l - cases[k][0], cases[k][0] - h) for k, (l, h) in ranges.items()]
        out["outside_unpadded"] = sum(e > 0 for e in errors)
        out["largest_excursion"] = max(errors)
        if max(errors) > 1e-10:
            raise ArithmeticError("Enclosure error exceeds allowance")
        ranges = {k: (math.nextafter(l - 1e-10, -math.inf), math.nextafter(h + 1e-10, math.inf))
                  for k, (l, h) in ranges.items()}
    for tol in GRID:
        pairs = [(state(x, tol), state(y, tol)) for x, y in cases.values()]
        row = dict(tolerance=tol, eligible=sum(x != 0 for x, y in pairs),
                   reversed=sum(x * y < 0 for x, y in pairs), changed=sum(x != y for x, y in pairs))
        for k in ("physical_mean", "sampled_mean", "selective_mean"):
            if k in out:
                row[k + "_state"] = state(out[k], tol)
        if ranges:
            for order in ("width", "identifier"):
                trace = [] if name == "brain" and tol == 0.005 else None
                result = decide(ranges, lambda k: cases[k][0], tol, order == "width", trace)
                if trace is not None:
                    panel.extend((order, i, a, b, out["physical_mean"], tol, len(cases)) for i, a, b in trace)
                a, b = result["final"]
                if not (a <= out["physical_mean"] <= b and result["decision"] == row["physical_mean_state"]):
                    raise ArithmeticError("Full mean contradicts stopping rule")
                row[order] = result
        out["sweep"].append(row)
    return out


if __name__ == "__main__":
    panel = []
    results = {name: analyze(name, cases, bounds, panel) for name, cases, bounds in [*mri(), *ct()]}
    with (RES / "mean_path.csv").open("w", newline="", encoding="utf8") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["order", "calls", "lower", "upper", "mean", "tolerance", "n"])
        writer.writerows(panel)
    (RES / "mean_check.json").write_text(json.dumps(results, indent=2, allow_nan=False), encoding="utf8")
    for name, result in results.items():
        print(name, [(r["reversed"], r["eligible"], r.get("width", {}).get("calls"),
                      r.get("identifier", {}).get("calls")) for r in result["sweep"]])
