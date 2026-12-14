"""Wall times for scoring loaded hard masks. Run with fixed NUMBA_NUM_THREADS=6."""

import json
import platform
from statistics import median
from time import perf_counter_ns
import numpy as np
import numba
import scipy
from audit import RES, OLD, ROOT, eligible, old_cases, external, unpack, write, sha
from decision import compare, METHODS
from sample import MODELS
import csv


def load(meta, path):
    with np.load(path) as b:
        ref = unpack(b, "ref", meta["Nshape"])
        a = unpack(b, "UW_avg", meta["Wshape"])
        second = unpack(b, "PN_avg", meta["Nshape"])
    return ref, np.array(meta["N"]), a, np.array(meta["W"]), second


def measure(cohort, stream):
    rows = []
    for meta, path in stream:
        args = load(meta, path)
        if not rows:
            for method in METHODS:
                compare(*args, method)
        row = {"cohort": cohort, "case": meta["case"]}
        for i in range(3):
            for method in METHODS[i:] + METHODS[:i]:
                t = perf_counter_ns()
                gap, flag = compare(*args, method)
                duration = (perf_counter_ns() - t) / 1e6
                if i and (gap != row[method] or (method == "hybrid" and flag != row["fallback"])):
                    raise ArithmeticError("Inconsistent repeats")
                row[method] = gap
                row[f"{method}_ms{i}"] = duration
                if method == "hybrid":
                    row["fallback"] = int(flag)
        for m in METHODS:
            row[m + "_ms"] = median([row[f"{m}_ms{i}"] for i in range(3)])
        rows.append(row)
        if len(rows) % 25 == 0:
            print(cohort, len(rows), flush=True)
    return rows


def run():
    if numba.get_num_threads() != 6:
        raise RuntimeError("Set NUMBA_NUM_THREADS=6 for this run")
    cases, done = eligible()
    if not done:
        raise ValueError("Incomplete external inputs")
    with (OLD / "geometry/results/scores.csv").open(newline="") as f:
        prior = [r for r in csv.DictReader(f) if r["seed"] == "avg"]
    if len(prior) != 52 * len(MODELS):
        raise ValueError("Development prediction records")
    write(RES / "development.csv", prior)
    meta = dict(
        platform=platform.platform(),
        processor=platform.processor(),
        python=platform.python_version(),
        numpy=np.__version__,
        scipy=scipy.__version__,
        numba=numba.__version__,
        threads=numba.get_num_threads(),
        files={
            f.name: sha(f)
            for f in [
                ROOT / "eval" / p
                for p in (
                    "decision.py",
                    "audit.py",
                    "timing.py",
                    "geometry/score.py",
                    "geometry/polyhedron.py",
                )
            ]
        },
    )
    results = measure("ISLES", old_cases())
    results.extend(measure("SOOP", map(external, cases)))
    write(RES / "timing.csv", results)
    (RES / "hardware.json").write_text(json.dumps(meta, indent=2))
    print("Timed", len(results), flush=True)


if __name__ == "__main__":
    run()
