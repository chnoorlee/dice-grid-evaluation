"""Compare two 0/1 masks with a common reference, using the measured traversal code."""

import argparse
import json
from pathlib import Path

import numpy as np

from decision import classification, load_mask
from reverse import evaluate


def compare_files(reference, first, second, method="reverse"):
    if method not in ("reverse", "smaller", "reverse_hybrid"):
        raise ValueError("Unsupported traversal or fallback policy")
    (ref, n), (a, w), (b, g) = map(load_mask, [reference, first, second])
    if ref.shape != b.shape or not np.array_equal(g, n):
        raise ValueError("Second prediction must share the reference lattice")
    margin, fallback = evaluate(ref, n, a, w, b, method)
    exact = method != "reverse_hybrid" or fallback or (
        a.shape == ref.shape and np.array_equal(w, n)
    )
    return {
        "decision": {1: "A", -1: "B", 0: "band"}[classification(margin)],
        "margin_A_minus_B": float(margin),
        "method": method,
        "fallback": bool(fallback),
        "calculation": "native cell intersection" if exact else "midpoint estimate, uncertified",
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("reference", "first", "second"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--method", choices=("reverse", "smaller", "reverse_hybrid"), default="reverse")
    print(json.dumps(compare_files(**vars(parser.parse_args())), allow_nan=False))
