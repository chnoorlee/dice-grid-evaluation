"""Independent tiny exhaustive checks for both threshold programs."""
import unittest
from collections import defaultdict
from itertools import product

import numpy as np

import compact
import exact
from test_lattice import Lattice, PHASES, arrays, direct


class ThresholdAudit(unittest.TestCase):
    def check_archive(self, g, archive, values, den):
        for sign, opposite in product((-1, 1), (False, True)):
            band = den*5_000_001//1_000_000_000
            target = -band-1 if opposite else band
            for implementation in (exact, compact):
                result, masks, num, _ = implementation.test_feasible(
                    g, archive, sign, 1, opposite=opposite)
                self.assertIn(result, ('attained', 'infeasible', 'lower_bound'))
                self.assertEqual(result == 'attained', min(sign*v for v in values) <= target)
                if result == 'attained':
                    self.assertLessEqual(num, target)
                    self.assertIn(sign*num, values)
                    r, a, b = masks
                    observations = [direct(m, g.shape, g.phase) for m in (r, a, b, a & b)]
                    np.testing.assert_array_equal(observations, archive)

    def test_local_cost(self):
        for n, ca, cb in product((1, 2, 3), (1, 2, 7), (1, 2, 7)):
            for r, x, y, j in product(range(n+1), repeat=4):
                if x+y+j > n:
                    continue
                m = min(ca, cb)
                f = (m*(max(0, r+x-n)-min(r, y)) + (ca-m)*max(0, r+x+j-n)
                     - (cb-m)*min(r, y+j))
                self.assertEqual(f, exact.numerator((r, x, y, j), n, ca, cb, 1))

    def test_tiny_triples(self):
        # Group *all* triples by the archive seen by the solver.
        for n, phase in product((2, 3), PHASES):
            g = Lattice((1, 1, n), phase)
            lookup = arrays(n)
            mass = [tuple(direct(m, g.shape, phase)) for m in lookup]
            archive_values = defaultdict(set)
            for i, j, k in product(range(1, 2**n), range(2**n), range(2**n)):
                r, a, b = lookup[[i, j, k]]
                ca, cb = 2*int(r.sum()+b.sum()), 2*int(r.sum()+a.sum())
                num = ca*int((r & a).sum())-cb*int((r & b).sum())
                key = (mass[i], mass[j], mass[k], mass[j & k])
                archive_values[(key, ca*cb//4)].add(num)
            for (key, den), values in archive_values.items():
                self.check_archive(g, np.asarray(key), values, den)

    def test_intergroup_exchange(self):
        # Independent rasterization of two triples sharing all four archives.
        # Every footprint is distinct, so a within-group swap cannot help.
        g = Lattice((4, 4, 1), 1)
        p, q = arrays(16)[[322, 532]]
        self.assertTrue(np.all(g.size == 1))
        self.assertFalse((p & q).any())
        self.assertEqual(int(p.sum()), 3)
        self.assertEqual(int(q.sum()), 3)
        y = direct(p, g.shape, g.phase)
        np.testing.assert_array_equal(y, direct(q, g.shape, g.phase))
        # R=p or R=q with A=p,B=q attains the two absolute extrema.
        self.check_archive(g, [y, y, y, y*0], {-36, 36}, 36)

    def test_unequal_coefficients(self):
        # Exhaust all feasible masks at this small, nontrivial archive.
        g = Lattice((3, 1, 5), 5)
        pool = arrays(15)
        mass = (g.W @ np.add.reduceat(pool.astype(int), g.starts, axis=1).T).T
        self.assertTrue(np.array_equal(mass[4109], mass[864]))
        for i, j, k in ((4109, 864, 512), (864, 4109, 512), (512, 864, 4109),
                        (864, 4109, 4109 | 2), (512, 4109 | 2, 864)):
            key = mass[[i, j, k, j & k]]
            options = [np.flatnonzero(np.all(mass == y, axis=1)) for y in key[:3]]
            values = set()
            for ii, jj, kk in product(*options):
                if np.array_equal(mass[jj & kk], key[3]):
                    r, a, b = pool[[ii, jj, kk]]
                    ca, cb = 2*int(r.sum()+b.sum()), 2*int(r.sum()+a.sum())
                    values.add(ca*int((r & a).sum()) - cb*int((r & b).sum()))
            self.check_archive(g, key, values, ca*cb//4)


if __name__ == '__main__':
    unittest.main()

