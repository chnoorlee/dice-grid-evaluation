"""Exhaustive tests on tiny binary arrays, independent overlap construction."""
import unittest
from itertools import product

import numpy as np

from lattice import COARSE, Lattice, PHASES, SCALE, continuous, margin_bounds, overlap, strict, witness


def arrays(n):
    return np.array(list(product((False, True), repeat=n)))


def direct(mask, shape, phase):
    """Raster equivalent of exact mass on a 4 x 4 x 2 subvoxel array."""
    numerator = np.zeros(tuple(1 + (s*scale + 7-phase)//8
                               for s, scale in zip(shape, (4, 4, 2))), dtype=np.int64)
    arr = mask.reshape(shape)
    for axis, scale in enumerate((4, 4, 2)):
        arr = np.repeat(arr, scale, axis=axis)
    for xyz in np.argwhere(arr):
        numerator[tuple((xyz+8-phase)//8)] += 1
    return numerator.ravel()


def enclose(g, r, a, b):
    R, A, B, J = (g.archive(q) for q in (r, a, b, a & b))
    s = g.solve(R)
    def cap(x):
        return overlap(g, s, g.solve(x))
    return margin_bounds(int(r.sum()), int(a.sum()), int(b.sum()),
                         cap(A-J), cap(B-J), cap(A), cap(B)), continuous(R, A, B, J)


class BinaryAudit(unittest.TestCase):
    def test_overlap_and_domains(self):
        for shape in ((2, 2, 2), (1, 1, 8)):
            masks = arrays(8)
            for phase in PHASES:
                grid = Lattice(shape, phase)
                supports = []
                for m in masks:
                    val = grid.archive(m)
                    np.testing.assert_array_equal(val, direct(m, shape, phase))
                    support = grid.solve(val)
                    counts = np.add.reduceat(m.astype(int), grid.starts)
                    self.assertTrue(np.all(support.domains & (1 << counts)))
                    supports.append(support)
                for i, j in product(range(256), repeat=2):
                    lo, hi = overlap(grid, supports[i], supports[j])
                    self.assertTrue(lo <= int((masks[i] & masks[j]).sum()) <= hi)

    def test_all_binary_triples(self):
        shape = (1, 1, 4)
        masks = arrays(4)
        for phase in PHASES:
            g = Lattice(shape, phase)
            mass = [g.archive(q) for q in masks]
            sup = [g.solve(y) for y in mass]
            pairs = [[overlap(g, sr, sa) for sa in sup] for sr in sup]
            for i, j, k in product(range(1, 16), range(16), range(16)):
                r, a, b = masks[[i, j, k]]
                tr, ta, tb = (int(m.sum()) for m in (r, a, b))
                values = 2*(tr+tb)*(masks & a).sum(axis=1)-2*(tr+ta)*(masks & b).sum(axis=1)
                feasible = np.all(np.asarray(mass) == mass[i], axis=1)
                idx = lambda ar: int(np.flatnonzero(np.all(ar == masks, axis=1))[0])
                ol, oh = margin_bounds(tr, ta, tb, pairs[i][idx(a & ~b)],
                                       pairs[i][idx(b & ~a)], pairs[i][j], pairs[i][k])
                cl, ch = continuous(mass[i], mass[j], mass[k], g.archive(a & b))
                self.assertTrue(cl <= ol*SCALE <= values[feasible].min()*SCALE
                                <= values[feasible].max()*SCALE <= oh*SCALE <= ch)
                il, ih, _, _ = witness(g, r, a, b, mass[i])
                same = np.all(np.add.reduceat(masks.astype(int), g.starts, axis=1)
                              == np.add.reduceat(r.astype(int), g.starts), axis=1)
                self.assertEqual((il, ih), (values[same].min(), values[same].max()))

    def test_separation(self):
        # Two adjacent native unit voxels. First split at x=1/4.
        g = Lattice((2, 1, 1), 1)
        r = np.array([True, False])
        outer, continuous_num = enclose(g, r, r, ~r)
        self.assertEqual(outer, (4, 4))
        self.assertEqual(continuous_num, (-3*SCALE, 4*SCALE))

    def test_ambiguity(self):
        g = Lattice((1, 1, 3), 7)
        r = np.array([True, False, False])
        b = np.array([False, True, False])
        self.assertEqual(witness(g, r, r, b, g.archive(r))[:2], (-4, 4))
        self.assertEqual(enclose(g, r, r, b)[0], (-4, 4))

    def test_threshold(self):
        self.assertEqual(strict(5_000_001, 10**9), 0)
        self.assertEqual(strict(-5_000_002, 10**9), -1)
        self.assertEqual(strict(5_000_002, 10**9), 1)
        self.assertEqual(COARSE, 512)


if __name__ == '__main__':
    unittest.main()

