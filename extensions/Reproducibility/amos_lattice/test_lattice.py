"""Independent exhaustive checks for the binary lattice constructions."""

from itertools import product
import unittest

import numpy as np

from lattice import (
    PHASES, aligned_extremes, conditional_outer, changed_digest,
    integer_masses, run_extremes, verify_changes,
)


def brute_project(mask, p):
    """Expand native voxels into 4 x 4 x 2 quanta and add directly in each block."""
    fine = mask.repeat(4, axis=0).repeat(4, axis=1).repeat(2, axis=2)
    x, y, z = (n // 8 - 1 for n in fine.shape)
    clipped = fine[p:p + 8*x, p:p + 8*y, p:p + 8*z]
    if clipped.sum() != 32 * mask.sum():
        raise ValueError("Insufficient padding for independent oracle")
    return clipped.reshape(x, 8, y, 8, z, 8).sum(axis=(1, 3, 5))


def brute_blocks(mask):
    return np.array([mask[x:x+2, y:y+2, z:z+4].sum() for x, y, z in
                     product(range(0, mask.shape[0], 2), range(0, mask.shape[1], 2),
                             range(0, mask.shape[2], 4))])


def brute_centers(mask, p):
    centers = []
    for n, step in zip(mask.shape, (2, 2, 4), strict=True):
        coords = (np.arange(-1, n // step) + p / 8 + 0.5) * step
        centers.append(np.floor(coords[(coords >= 0) & (coords < n)]).astype(int))
    return mask[np.ix_(*centers)]


def signed_changes_ok(old, new, low, high, p, center, aligned):
    idx, _ = changed_digest(old, new, np.zeros(3, dtype=int))
    verify_changes(old, new, idx, low, high, p, center, aligned)


class ExhaustiveTests(unittest.TestCase):
    def check_field(self, start, shape):
        rng = np.random.default_rng(991)
        costs = rng.uniform(-1, 1, (8, 8, 16))
        low = np.array(start)
        high = low + shape
        box = tuple(slice(i, j) for i, j in zip(low, high, strict=True))
        masks = []
        for bits in product((0, 1), repeat=int(np.prod(shape))):
            mask = np.zeros_like(costs, dtype=bool)
            mask[box] = np.reshape(bits, shape)
            masks.append(mask)
        objective = np.array([costs[m].sum() for m in masks])
        _, group = np.unique(np.array([brute_blocks(m) for m in masks]), axis=0, return_inverse=True)
        for label in np.unique(group):
            use = group == label
            actual = objective[use]
            original = masks[np.flatnonzero(use)[0]]
            for side, new in aligned_extremes(original, costs, low, high):
                signed_changes_ok(original, new, low, high, None, False, True)
                np.testing.assert_array_equal(brute_blocks(original), brute_blocks(new))
                self.assertAlmostEqual(costs[new].sum(), actual.min() if side == "low" else actual.max())
        for p in PHASES:
            archive = np.array([brute_project(m, p) for m in masks])
            _, group = np.unique(archive, axis=0, return_inverse=True)
            for k, original in enumerate(masks):
                np.testing.assert_array_equal(archive[k], integer_masses(original, p)[0])
                actual = objective[group == group[k]]
                lo, hi, init, end = conditional_outer(original, costs, low, high, p)
                self.assertLessEqual(lo, actual.min() + 1e-10)
                self.assertGreaterEqual(hi, actual.max() - 1e-10)
                self.assertGreaterEqual(init, end)
                if end == 0:
                    self.assertAlmostEqual(lo, hi)
                if k % 4 == 0:
                    endpoints = list(run_extremes(original, costs, p, low[2]-1, high[2]))
                    self.assertEqual(len(endpoints), 6)
                    for family, side, new in endpoints:
                        signed_changes_ok(original, new, low, high, p,
                                          family != "fraction", family == "center_aligned")
                        np.testing.assert_array_equal(archive[k], brute_project(new, p))
                        self.assertLessEqual(lo, costs[new].sum() + 1e-10)
                        self.assertGreaterEqual(hi, costs[new].sum() - 1e-10)

    def test_padded_field(self):
        self.check_field((3, 3, 6), (2, 1, 5))

    def test_field_clips_all_three_axes(self):
        self.check_field((3, 3, 7), (2, 2, 2))

    def test_all_run_endpoints(self):
        # Enumerate all 8 x 8 binary patterns on two different columns. One
        # column hits the evaluation center and the other one misses it.
        rng = np.random.default_rng(205)
        scores = rng.normal(size=(8, 8, 20))
        for p in PHASES:
            xy = int(np.floor((1 + p/8 + 0.5) * 2))
            z = int(np.ceil((1 + p/8) * 4))
            masks, key = [], []
            for bits in product((0, 1), repeat=6):
                ref = np.zeros_like(scores, dtype=bool)
                ref[xy:xy+2, xy, z:z+3] = np.reshape(bits, (2, 3))
                masks.append(ref)
                key.append([sum(bits[:3]), sum(bits[3:])])
            key = np.array(key)
            value = np.array([scores[m].sum() for m in masks])
            centers = np.array([brute_centers(m, p).tobytes() for m in masks])
            # The restricted family preserves counts in each *column*
            # within each aligned block. Full block totals alone would
            # also admit reciprocal z exchanges between columns.
            counts = np.array([m.reshape(8, 8, 5, 4).sum(axis=-1).tobytes() for m in masks])
            for i, ref in enumerate(masks):
                for family, side, new in run_extremes(ref, scores, p, z-1, z+3):
                    feasible = np.all(key == key[i], axis=1)
                    np.testing.assert_array_equal(brute_project(ref, p), brute_project(new, p))
                    if family != "fraction":
                        np.testing.assert_array_equal(brute_centers(ref, p), brute_centers(new, p))
                        feasible &= centers == centers[i]
                    if family == "center_aligned":
                        np.testing.assert_array_equal(brute_blocks(ref), brute_blocks(new))
                        feasible &= counts == counts[i]
                    exact = value[feasible].min() if side == "low" else value[feasible].max()
                    self.assertAlmostEqual(scores[new].sum(), exact)

    def test_false_witness_rejected(self):
        old = np.zeros((8, 8, 16), dtype=bool)
        old[3, 3, 6] = True
        new = np.zeros_like(old)
        new[4, 3, 6] = True
        with self.assertRaisesRegex(ValueError, "archive changed"):
            signed_changes_ok(old, new, np.zeros(3), np.array(old.shape), 1, False, False)


if __name__ == "__main__":
    unittest.main()

