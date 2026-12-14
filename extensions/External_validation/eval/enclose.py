"""Exploratory early decision by geometric containment, with a separate timing run."""

import argparse
import json
from time import perf_counter_ns
from statistics import median

import numpy as np
import numba
from audit import RES, ROOT, eligible, old_cases, external, classification, write, sha
from decision import compare, load_mask
from timing import load
from oblique_bounds import dice_bounds
from polyhedron import clipped_dice


def decide(ref, n, a, w, b):
    base = clipped_dice(b, n, ref, n)
    lower, upper = dice_bounds(a, w, ref, n, depth=2)
    lo = float(np.nextafter(lower - np.nextafter(base, np.inf), -np.inf))
    hi = float(np.nextafter(upper - np.nextafter(base, -np.inf), np.inf))
    if classification(lo) == classification(hi):
        return dict(low=lo, high=hi, decision=classification(lo), fallback=0, clipped_margin=None)
    gap = clipped_dice(a, w, ref, n) - base
    return dict(low=lo, high=hi, decision=classification(gap), fallback=1, clipped_margin=gap)


def study():
    if numba.get_num_threads() != 6:
        raise ValueError("Set NUMBA_NUM_THREADS=6")
    rows = []
    ids, done = eligible()
    if not done:
        raise ValueError("Incomplete SOOP")
    for cohort, stream in (("ISLES", old_cases()), ("SOOP", map(external, ids))):
        for j, (meta, path) in enumerate(stream):
            args = load(meta, path)
            if j == 0:
                decide(*args)
                compare(*args, "clip")
            row = dict(case=meta["case"], cohort=cohort)
            for i in range(3):
                for m in (("bound", "clip") if (i + j) % 2 == 0 else ("clip", "bound")):
                    if m == "clip":
                        t = perf_counter_ns()
                        gap, _ = compare(*args, "clip")
                        ms = (perf_counter_ns() - t) / 1e6
                        if i and row["physical"] != gap:
                            raise ArithmeticError("Unstable clipping")
                        row["physical"] = gap
                    else:
                        t = perf_counter_ns()
                        result = decide(*args)
                        ms = (perf_counter_ns() - t) / 1e6
                        if i and any(row[k] != v for k, v in result.items()):
                            raise ArithmeticError("Unstable bounds")
                        row.update(result)
                    row[m + "_ms" + str(i)] = ms
            for name in ["bound", "clip"]:
                row[name + "_ms"] = median([row[name + "_ms" + str(i)] for i in range(3)])
            row["containment_failure"] = int(not (row["low"] - 1e-10 <= gap <= row["high"] + 1e-10))
            row["disagreement"] = int(row["decision"] != classification(gap))
            rows.append(row)
            if len(rows) % 25 == 0:
                print(len(rows), flush=True)
    write(RES / "enclosure.csv", rows)
    files = [
        "enclose.py",
        "decision.py",
        "timing.py",
        "geometry/oblique_bounds.py",
        "geometry/polyhedron.py",
    ]
    (RES / "enclosure_hashes.json").write_text(
        json.dumps({f: sha(ROOT / "eval" / f) for f in files}, indent=2)
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", action="store_true")
    parser.add_argument("masks", nargs="*", metavar="NIFTI")
    args = parser.parse_args()
    if args.study and not args.masks:
        study()
    elif not args.study and len(args.masks) == 3:
        (ref, n), (a, w), (b, g) = map(load_mask, args.masks)
        if ref.shape != b.shape or not np.array_equal(g, n):
            raise ValueError("Second prediction must share the reference lattice")
        result = decide(ref, n, a, w, b)
        result["decision"] = {1: "A", 0: "band", -1: "B"}[result["decision"]]
        print(json.dumps(result))
    else:
        parser.error(
            "Use --study or supply reference, first and second binary masks in that order."
        )


if __name__ == "__main__":
    main()
