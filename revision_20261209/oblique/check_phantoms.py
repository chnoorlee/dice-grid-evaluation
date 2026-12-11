"""Analytic and numerical checks for oblique hard-mask cell geometry."""

import argparse
import json
from pathlib import Path

import numba
import numpy as np

from oblique_bounds import dice_bounds
from polyhedron import clipped_dice
from run_oblique import HERE, sampled_dice, summarize_pair


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default=HERE, type=Path)
    args = parser.parse_args()
    numba.set_num_threads(2)
    present = np.ones((1, 1, 1), dtype=bool)
    empty = np.zeros_like(present)
    ident = np.eye(4)
    shift = ident.copy()
    shift[0, 3] = .25
    gap = ident.copy()
    gap[1, 3] = 3.
    prism1 = np.diag([2., 1., 3., 1.])
    prism2 = np.array([[0., -2., 0., 0.], [1., 0., 0., 0.], [0., 0., 3., 0.], [0., 0., 0., 1.]])
    rotated = ident.copy()
    c = 2**-.5
    rotated[:2, :2] = [[c, -c], [c, c]]
    cases = [
        ("identical", present, ident, present, ident, 1.),
        ("quarter-translation", present, ident, present, shift, .75),
        ("disjoint", present, ident, present, gap, 0.),
        ("anisotropic-right-angle", present, prism1, present, prism2, 1.),
        ("forty-five-degrees", present, ident, present, rotated, 2*(np.sqrt(2)-1)),
        ("both-empty", empty, ident, empty, rotated, 1.),
        ("target-empty", present, ident, empty, rotated, 0.),
        ("source-empty", empty, ident, present, rotated, 0.),
    ]
    report = []
    for name, src, sa, tar, ta, truth in cases:
        last = (0., 1.)
        depths = {}
        for depth in (0, 1, 2, 3, 4):
            interval = dice_bounds(src, sa, tar, ta, depth=depth)
            assert interval[0] <= truth <= interval[1], (name, depth, interval, truth)
            assert last[0] <= interval[0] <= interval[1] <= last[1], (name, depth, last, interval)
            depths[depth] = interval
            last = interval
        value = clipped_dice(src, sa, tar, ta)
        swapped = clipped_dice(tar, ta, src, sa)
        assert max(abs(value-truth), abs(swapped-truth)) <= 2e-12, (name, value, swapped, truth)
        if not src.any() or not tar.any():
            assert sampled_dice(src, sa, tar, ta) == truth, name
        report.append(dict(phantom=name, analytic_dice=truth, intervals_by_depth=depths,
                           clipped_forward=value, clipped_reverse=swapped))
    # A difference half the floating comparison tolerance above the nominal
    # deadband does not qualify as a strict decision.
    baseline = dict(case="test", hemisphere="test", lower=0., upper=0., reference_center_dice=.9)
    near = dict(baseline, lower=.0050000005, upper=.0050000005, reference_center_dice=.8)
    assert summarize_pair(near, baseline)["decision"] == "ineligible"
    decided = dict(near, lower=.005000002, upper=.005000002)
    assert summarize_pair(decided, baseline)["decision"] == "reversal"
    tiny = np.diag([.1, .1, .1, 1.])
    tiny[:3, 3] = [.5, .5, .5]
    assert sampled_dice(empty, ident, present, tiny) == 1.  # Nonempty native support missed by all centers.
    (args.out / "phantoms.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"{len(report)} phantoms passed at five depths and in both clipping directions")


if __name__ == "__main__":
    main()
