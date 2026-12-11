import unittest
from itertools import combinations, product

import numpy as np

from analysis.geometry import (
    Grid,
    bounds,
    center_dice,
    exact_dice,
    margin_bounds,
    occupancy,
    sample,
)


def voxel_pair_dice(a: Grid, b: Grid) -> float:
    """Independent, deliberately slow Cartesian oracle for small masks."""
    a_indices = np.argwhere(a.mask)
    b_indices = np.argwhere(b.mask)
    a_volume = np.prod(a.spacing) * len(a_indices)
    b_volume = np.prod(b.spacing) * len(b_indices)
    if a_volume + b_volume == 0:
        return 1.0

    intersection = 0.0
    for a_index, b_index in product(a_indices, b_indices):
        a_lower = np.add(a.origin, np.multiply(a_index, a.spacing))
        b_lower = np.add(b.origin, np.multiply(b_index, b.spacing))
        lower = np.maximum(a_lower, b_lower)
        upper = np.minimum(np.add(a_lower, a.spacing), np.add(b_lower, b.spacing))
        intersection += np.prod(np.maximum(upper - lower, 0))
    return float(2 * intersection / (a_volume + b_volume))


class GeometryTests(unittest.TestCase):
    def test_random_anisotropic_grids_match_cartesian_oracle(self) -> None:
        rng = np.random.default_rng(13)
        for dimension in (2, 3):
            for _ in range(12):
                shape_a = rng.integers(2, 5, size=dimension)
                shape_b = rng.integers(2, 5, size=dimension)
                a = Grid(
                    rng.random(shape_a) < 0.6,
                    rng.uniform(-1, 1, dimension),
                    rng.uniform(0.4, 1.8, dimension),
                )
                b = Grid(
                    rng.random(shape_b) < 0.6,
                    rng.uniform(-1, 1, dimension),
                    rng.uniform(0.4, 1.8, dimension),
                )
                self.assertAlmostEqual(exact_dice(a, b), voxel_pair_dice(a, b), places=12)
                self.assertAlmostEqual(exact_dice(a, b), exact_dice(b, a), places=12)

    def test_aligned_boxes_and_face_touching(self) -> None:
        a = Grid(np.ones((2, 3, 1)), (-1, 0, 1), (1, 2, 3))
        same = Grid(np.ones((4, 1, 2)), (-1, 0, 1), (0.5, 6, 1.5))
        touching = Grid(np.ones((1, 1, 1)), (1, 0, 1), (3, 6, 3))
        self.assertAlmostEqual(exact_dice(a, same), 1.0)
        self.assertEqual(exact_dice(a, touching), 0.0)

    def test_resampling_direction_can_change_the_score(self) -> None:
        a = Grid(np.ones((1, 1)), (0, 0), (2, 1))
        b = Grid(np.ones((1, 1)), (0.2, 0), (0.5, 1))
        self.assertAlmostEqual(exact_dice(a, b), 0.4)
        self.assertEqual(center_dice(a.mask, sample(b, a.origin, a.spacing, a.shape)), 0.0)
        self.assertEqual(center_dice(b.mask, sample(a, b.origin, b.spacing, b.shape)), 1.0)

    def test_sampling_respects_half_open_boundaries_and_background(self) -> None:
        source = Grid(np.array([[False], [True]]), (0, 0), (1, 1))
        sampled = sample(source, (-0.75, 0), (0.5, 1), (6, 1))
        np.testing.assert_array_equal(sampled[:, 0], [False, False, False, True, True, False])

    def test_occupancies_conserve_mass_and_bounds_tighten_under_refinement(self) -> None:
        a = Grid(np.array([[True, True], [False, True]]), (0, 0), (1.5, 1))
        b = Grid(np.array([[True, False], [True, True]]), (0.4, -0.2), (1.15, 1.8))
        lower, upper = 0.0, 1.0
        for subdivisions in (1, 2, 4, 8, 16):
            spacing = (4 / subdivisions, 5 / subdivisions)
            a_fractions = occupancy(a, (0, -1), spacing, (subdivisions, subdivisions))
            b_fractions = occupancy(b, (0, -1), spacing, (subdivisions, subdivisions))
            self.assertAlmostEqual(a_fractions.sum() * np.prod(spacing), 4.5)
            self.assertAlmostEqual(b_fractions.sum() * np.prod(spacing), 6.21)
            next_lower, next_upper = bounds(a_fractions, b_fractions)
            self.assertLessEqual(lower - 1e-12, next_lower)
            self.assertLessEqual(next_upper, upper + 1e-12)
            self.assertLessEqual(next_lower, exact_dice(a, b) + 1e-12)
            self.assertLessEqual(exact_dice(a, b), next_upper + 1e-12)
            lower, upper = next_lower, next_upper
        self.assertLess(upper - lower, 0.1)

    def test_bounds_give_all_supported_intersections_for_one_cell(self) -> None:
        # Each fractional foreground is a union of equal-volume microcells.
        ref, candidate = np.array([0.5]), np.array([0.75])
        self.assertEqual(bounds(ref, candidate), (0.4, 0.8))
        np.testing.assert_allclose(margin_bounds(ref, candidate, candidate, candidate), (0, 0))

    def test_joint_bounds_match_exhaustive_reference_assignments(self) -> None:
        a = np.array([[0, 1, 1, 1], [1, 0, 1, 1], [0, 0, 1, 1]], dtype=bool)
        b = np.array([[0, 0, 1, 1], [1, 0, 0, 1], [1, 1, 1, 0]], dtype=bool)
        ref_counts = [3, 2, 1]
        possible_locations = [list(combinations(range(a.shape[1]), count)) for count in ref_counts]
        scores = []
        for locations in product(*possible_locations):
            ref = np.zeros_like(a)
            for row, columns in enumerate(locations):
                ref[row, list(columns)] = True
            scores.append(center_dice(a, ref) - center_dice(b, ref))

        a_fractions = a.mean(axis=1)
        b_fractions = b.mean(axis=1)
        ref_fractions = np.array(ref_counts) / a.shape[1]
        joint_fractions = (a & b).mean(axis=1)
        joint = margin_bounds(ref_fractions, a_fractions, b_fractions, joint_fractions)
        np.testing.assert_allclose(joint, (min(scores), max(scores)))
        a_low, a_high = bounds(ref_fractions, a_fractions)
        b_low, b_high = bounds(ref_fractions, b_fractions)
        self.assertLess(a_low - b_high, joint[0])
        self.assertGreater(a_high - b_low, joint[1])

    def test_empty_masks_and_invalid_joint(self) -> None:
        empty = Grid(np.zeros((1, 1)), (0, 0), (1, 1))
        foreground = Grid(np.ones((1, 1)), (2, 2), (1, 1))
        self.assertEqual(exact_dice(empty, foreground), 0.0)
        self.assertEqual(exact_dice(empty, empty), 1.0)
        self.assertEqual(bounds([0.0], [0.0]), (1.0, 1.0))
        self.assertEqual(margin_bounds([0.0], [0.0], [1.0], [0.0]), (1.0, 1.0))
        self.assertEqual(margin_bounds([0.0], [1.0], [0.0], [0.0]), (-1.0, -1.0))
        with self.assertRaises(ValueError):
            margin_bounds([0.2], [0.8], [0.8], [0.5])
        np.testing.assert_allclose(margin_bounds([0.4], [0.5], [0.5], [0.5 + 1e-12]), (0, 0))
        np.testing.assert_allclose(margin_bounds([0.4], [1.0], [1.0], [1.0 + 1e-12]), (0, 0))


if __name__ == "__main__":
    unittest.main()
