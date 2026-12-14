"""Post hoc supplementary clipping direction test. See REVERSE.md."""

import argparse
import csv
import json
import math
import os
import platform
from statistics import median
from time import perf_counter_ns

import numba
import numpy as np
from audit import RES, HERE, eligible, old_cases, external, write, sha
from decision import compare, classification, midpoint, clipped_dice, LIMIT
from timing import load

METHODS = ("forward", "reverse", "smaller", "hybrid", "reverse_hybrid")


def evaluate(ref, n, a, w, b, method):
    if method in ("forward", "hybrid"):
        return compare(ref, n, a, w, b, "clip" if method == "forward" else "hybrid")
    base = clipped_dice(b, n, ref, n)
    if method == "smaller" and np.count_nonzero(a) <= np.count_nonzero(ref):
        return clipped_dice(a, w, ref, n) - base, False
    fallback = False
    if method == "reverse_hybrid" and not (ref.shape == a.shape and np.array_equal(n, w)):
        gap = midpoint(ref, n, a, w, 4) - base
        if abs(gap) > LIMIT:
            return gap, False
        fallback = True
    return clipped_dice(ref, n, a, w) - base, fallback


def measure(cohort, stream):
    for i, (meta, path) in enumerate(stream):
        args = load(meta, path)
        if i == 0:
            for method in METHODS:
                evaluate(*args, method)
        row = dict(cohort=cohort, case=meta["case"])
        for j in range(3):
            k = (i + j) % len(METHODS)
            for method in METHODS[k:] + METHODS[:k]:
                t = perf_counter_ns()
                gap, flag = evaluate(*args, method)
                ms = (perf_counter_ns() - t) / 1e6
                if j and (gap != row[method] or int(flag) != row[method + "_fallback"]):
                    raise ArithmeticError("Inconsistent repeats")
                row[method] = gap
                row[method + "_fallback"] = int(flag)
                row[f"{method}_ms{j}"] = ms
        row["ref_count"] = np.count_nonzero(args[0])
        row["pred_count"] = np.count_nonzero(args[2])
        for m in METHODS:
            row[m + "_ms"] = median([row[m + "_ms" + str(j)] for j in range(3)])
        yield row
        if (i + 1) % 25 == 0:
            print(cohort, i + 1, flush=True)


def run():
    if numba.get_num_threads() != 6 or os.environ.get("OPENBLAS_NUM_THREADS") != "1":
        raise RuntimeError("Set NUMBA_NUM_THREADS=6 and OPENBLAS_NUM_THREADS=1")
    cases, done = eligible()
    if not done or len(cases) != 256:
        raise ValueError("Expected all 256 external cases")
    info = dict(
        platform=platform.platform(),
        processor=platform.processor(),
        python=platform.python_version(),
        numpy=np.__version__,
        numba=numba.__version__,
        threads=numba.get_num_threads(),
        openblas_threads=os.environ["OPENBLAS_NUM_THREADS"],
        files={
            f: sha(HERE / f)
            for f in [
                "reverse.py",
                "REVERSE.md",
                "decision.py",
                "timing.py",
                "audit.py",
                "geometry/score.py",
                "geometry/polyhedron.py",
                "geometry/oblique_bounds.py",
                "results/timing.csv",
            ]
        },
    )
    rows = list(measure("ISLES", old_cases()))
    rows.extend(measure("SOOP", map(external, cases)))
    write(RES / "reverse.csv", rows)
    (RES / "reverse_hardware.json").write_text(json.dumps(info, indent=2))


def records(name):
    with (RES / name).open(newline="") as f:
        return list(csv.DictReader(f))


def summarize():
    rows = records("reverse.csv")
    timings = records("timing.csv")
    if len(rows) != 308 or len(timings) != 308:
        raise ValueError("Unexpected sample length")
    summary = {}
    for cohort, n in (("ISLES", 52), ("SOOP", 256)):
        data = [r for r in rows if r["cohort"] == cohort]
        old = [r for r in timings if r["cohort"] == cohort]
        if (
            len(data) != n
            or len({r["case"] for r in data}) != n
            or [r["case"] for r in data] != [r["case"] for r in old]
        ):
            raise ValueError("Mismatched timing sample")
        for r, o in zip(data, old):
            if any(
                abs(float(r[m]) - float(o[k])) > 1e-12
                for m, k in (("forward", "clip"), ("hybrid", "hybrid"))
            ):
                raise ArithmeticError("Primary algorithm changed")
            if not (r["hybrid_fallback"] == r["reverse_hybrid_fallback"] == o["fallback"]):
                raise ArithmeticError("Changed fallback")
            for m in METHODS:
                times = [float(r[f"{m}_ms{j}"]) for j in range(3)]
                if (
                    not all(t > 0 and math.isfinite(t) for t in times)
                    or median(times) != float(r[m + "_ms"])
                    or not math.isfinite(float(r[m]))
                ):
                    raise ValueError("Invalid numeric record")
        times = {m: math.fsum(float(r[m + "_ms"]) for r in data) / 1000 for m in METHODS}
        diff = {m: max(abs(float(r[m]) - float(r["forward"])) for r in data) for m in METHODS}
        if max(diff[m] for m in ["reverse", "smaller"]) > 1e-7:
            raise ArithmeticError("Directional discrepancy")
        summary[cohort] = dict(
            n=n,
            smaller_uses_reverse=sum(int(r["ref_count"]) < int(r["pred_count"]) for r in data),
            fallback=sum(int(r["hybrid_fallback"]) for r in data),
            cost_s=times,
            max_margin_error=diff,
            changes={
                m: sum(
                    classification(float(r[m])) != classification(float(r["forward"])) for r in data
                )
                for m in METHODS
            },
            ratio_reverse_over_hybrid=times["reverse"] / times["hybrid"],
            ratio_reverse_over_reverse_hybrid=times["reverse"] / times["reverse_hybrid"],
        )
    report = json.dumps(summary, indent=2, allow_nan=False)
    (RES / "reverse_summary.json").write_text(report)
    print(report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--measure", action="store_true")
    if parser.parse_args().measure:
        run()
    summarize()
