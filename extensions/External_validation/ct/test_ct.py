"""Small deterministic checks independent of patient data or checkpoints."""
import unittest

import numpy as np

from score import BAND, crop, metrics
from summarize import audit_rule, bootstrap, state


class GeometryTests(unittest.TestCase):
    def test_higher_cell_owns_tie_and_fov_clips(self):
        # Cell [0,1] is positive. A starts at its center and owns that tie.
        # A extends another cell beyond the image and B is empty.
        common = (1., 1., 1.)
        ref = crop(np.ones((1, 1, 1), bool), common)
        a = crop(np.ones((2, 1, 1), bool), common, np.asarray((.5, 0, 0)))
        b = crop(np.zeros((1, 1, 1), bool), common)
        x = metrics((ref, a, b), (1, 1, 1))
        self.assertAlmostEqual(x["exact_a"], 1 / 3)
        self.assertAlmostEqual(x["native_a"], 2 / 3)
        self.assertEqual(x["fov_a"], 1.)
        self.assertEqual([x["exact_b"], x["native_b"], x["fov_b"]], [0.] * 3)

    def test_original_grid_includes_all_foreground(self):
        mask = np.ones((3, 4, 2), bool)
        ref = crop(mask, (1., 1., 1.))
        pred = crop(mask, (1., 1., 1.), np.asarray((10., 0., 0.)))
        x = metrics((ref, pred, ref), mask.shape)
        self.assertEqual((x["exact_a"], x["native_a"], x["exact_b"], x["native_b"]), (0., 0., 1., 1.))


class PolicyTests(unittest.TestCase):
    def test_deadband_and_selection_are_distinct(self):
        np.testing.assert_array_equal(state(np.array([BAND, -BAND, .006, -.006])), [0, 0, 1, -1])
        p = np.array([[.015, -.03, np.nan], [.002, -.08, .02]])
        c = np.array([[-.020, .030, np.nan], [.01, .000, .02]])
        weights = np.ones((2, 2))
        report = audit_rule(p, c, weights)
        self.assertEqual(report["never"]["residual_disagreements"], 4)
        self.assertEqual(report["triage"]["recomputed"], 4)
        self.assertEqual(report["triage"]["captured_reversals"], 1)
        self.assertEqual(report["triage"]["missed_reversals"], 1)
        self.assertEqual(report["always"]["recomputed"], 5)
        self.assertEqual(report["always"]["residual_disagreements"], 0)

    def test_original_split_preserved(self):
        weights = bootstrap(np.array(["tr", "va", "tr", "va", "tr"]))
        np.testing.assert_array_equal(weights[0], 1)
        np.testing.assert_array_equal(weights[:, ::2].sum(axis=1), 3)
        np.testing.assert_array_equal(weights[:, 1::2].sum(axis=1), 2)


if __name__ == "__main__":
    unittest.main()
