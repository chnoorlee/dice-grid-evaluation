"""Check affine normalization and joint remapping for independent native lattices."""

from itertools import product
import unittest

import nibabel as nib
import numpy as np

from evaluate import compare, crop
from geometry import Grid, intersect_cells
from ultracortex import align_lattice, reference_frame


class ExternalGeometryTests(unittest.TestCase):
    def test_joint_matches_direct_three_box_intersection(self):
        rng = np.random.default_rng(18)
        for ndim in (2, 3):
            shape = (3,) * ndim
            a = Grid(rng.random(shape) > 0.4, (-0.25,) * ndim, (0.75,) * ndim)
            b = Grid(rng.random(shape) > 0.4, (0.2,) * ndim, (0.6,) * ndim)
            origin = np.array([-0.4] * ndim)
            spacing = np.array([0.9] * ndim)
            actual = intersect_cells(a, b)
            expected = np.zeros(shape)
            for k in product(range(3), repeat=ndim):
                t_start = origin + spacing * np.array(k)
                for i, j in product(np.argwhere(a.mask), np.argwhere(b.mask)):
                    a_start = a.origin + i * np.asarray(a.spacing)
                    b_start = b.origin + j * np.asarray(b.spacing)
                    lo = np.maximum.reduce([t_start, a_start, b_start])
                    hi = np.minimum.reduce([t_start + spacing, a_start + a.spacing, b_start + b.spacing])
                    expected[k] += np.prod(np.maximum(hi - lo, 0) / spacing)
            np.testing.assert_allclose(actual.occupancy(origin, spacing, shape), expected, atol=1e-14)
            self.assertAlmostEqual(actual.mass, expected.sum() * np.prod(spacing))

    def test_disjoint_grids_have_zero_joint_mass(self):
        a = Grid(np.ones((3, 3), dtype=bool), (0, 0), (1, 1))
        b = Grid(np.ones((3, 3), dtype=bool), (3, 3), (1, 1))
        joint = intersect_cells(a, b)
        self.assertEqual(joint.mass, 0)
        self.assertFalse(joint.occupancy((0, 0), (1, 1), (6, 6)).any())

    def test_reorientation_preserves_world_centers_and_empty_candidate_is_supported(self):
        angle = 0.4
        rotation = np.array([[np.cos(angle), -np.sin(angle), 0],
                             [np.sin(angle), np.cos(angle), 0], [0, 0, 1]])
        affine = np.eye(4)
        affine[:3, :3] = rotation @ np.diag([0.6, 0.7, 0.8])
        affine[:3, 3] = [-5, 8, 1]
        source = np.zeros((3, 4, 5), dtype=np.int16)
        source[1:, 1:3, 1:4] = 3
        ref = nib.Nifti1Image(source, affine)
        transform = np.array([[0, 1, 0], [0, 0, -1], [1, 0, 0]])
        prediction_affine = np.eye(4)
        prediction_affine[:3, :3] = rotation @ transform
        prediction_affine[:3, 3] = affine[:3, 3] + rotation @ [0.3, 2.1, 0.4]
        values = np.zeros((3, 4, 3), dtype=np.int16)
        values[1, 2, 1] = 3
        pred = nib.Nifti1Image(values, prediction_affine)
        basis, edge = reference_frame(ref)
        aligned, start, steps, residual = align_lattice(pred, basis, edge)
        np.testing.assert_allclose(steps, np.ones(3))
        self.assertLess(residual, 1e-12)
        original_center = prediction_affine @ [1, 2, 1, 1]
        index = np.argwhere(aligned == 3)[0]
        np.testing.assert_allclose(edge + basis @ (start + (index + 0.5) * steps), original_center[:3])
        a = crop(aligned == 3, steps, start)
        b = crop(aligned == 99, steps, start + 0.1)
        rows = list(compare(crop(source == 3, np.array([0.6, 0.7, 0.8])), a, b, "test", "1", "left",
                            np.array([0.6, 0.7, 0.8]), {"2x": (2, 2, 2)}))
        self.assertEqual(len(rows), 4)
        self.assertTrue(all(row["exact_b"] == 0 for row in rows))
        rotated = nib.Nifti1Image(values, np.eye(4))
        with self.assertRaisesRegex(ValueError, "tolerance"):
            align_lattice(rotated, basis, edge)


if __name__ == "__main__":
    unittest.main()
