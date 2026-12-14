"""Exercise alternate search strategies and the field-capacity control."""
import unittest
from itertools import product

import numpy as np

import compact
import costsearch
import costcut
import major
import cuts
import fov
import refined
from test_lattice import Lattice, PHASES, arrays, direct
import test_exact


class RefinementAudit(unittest.TestCase):
    def test_projected_models(self):
        baseline = test_exact.ThresholdAudit()
        saved = compact.test_feasible
        try:
            for implementation in (costsearch, refined, cuts, costcut, major):
                with self.subTest(model=implementation.__name__):
                    compact.test_feasible = implementation.test_feasible
                    baseline.test_intergroup_exchange()
                    baseline.test_unequal_coefficients()
        finally:
            compact.test_feasible = saved

    def test_field(self):
        # The control can narrow the interval on arbitrary masks.
        changes = 0
        for phase in PHASES:
            g = Lattice((2, 1, 1), phase)
            for r, a, b in product(arrays(2)[1:], arrays(2), arrays(2)):
                vec = [direct(q, g.shape, phase) for q in (r, a, b, a & b)]
                lo, hi = fov.control(g, *vec)
                c, d = fov.run.continuous(*vec)
                n = 2*int((r & a).sum())*int(r.sum()+b.sum())
                n -= 2*int((r & b).sum())*int(r.sum()+a.sum())
                self.assertTrue(c <= lo <= 32*n <= hi <= d)
                changes += (lo, hi) != (c, d)
        self.assertGreater(changes, 0)
        g = Lattice((2, 1, 1), 1)
        r = np.array([True, False])
        archive = [g.archive(x) for x in (r, r, ~r, r & ~r)]
        self.assertEqual(fov.control(g, *archive), (-64, 128))

    def test_projection_soundness(self):
        # Every possible binary mask on this domain must survive all projections.
        import consistency
        for phase in PHASES:
            g = Lattice((2, 2, 2), phase)
            for mask in arrays(8):
                known = g.solve(g.archive(mask))
                dom = consistency.refine(g, known)
                counts = np.add.reduceat(mask.astype(int), g.starts)
                self.assertTrue(np.all(dom & (1 << counts)))


if __name__ == '__main__':
    unittest.main()

