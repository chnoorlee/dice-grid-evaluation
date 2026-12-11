"""Compare interval endpoints to direct convex voxel intersections on small test masks."""

import argparse
from itertools import combinations
import json
from pathlib import Path
import sys

import numpy as np
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "oblique"))
from oblique_bounds import dice_bounds
from polyhedron import clipped_dice


def voxel_planes(affine, index):
    """Return world-coordinate half-spaces N x <= b for one parallelepiped."""
    inverse = np.linalg.inv(affine[:3, :3])
    normals = np.vstack([inverse, -inverse])
    center = affine[:3, :3] @ index + affine[:3, 3]
    return normals, normals @ center + 0.5


def intersection_volume(first, second, triples):
    normals = np.vstack([first[0], second[0]])
    bounds = np.concatenate([first[1], second[1]])
    matrices = normals[triples]
    usable = np.abs(np.linalg.det(matrices)) > 1e-11
    vertices = np.linalg.solve(matrices[usable], bounds[triples[usable], None])[..., 0]
    inside = np.all(vertices @ normals.T <= bounds + 1e-10, axis=1)
    corners = vertices[inside]
    if len(corners) < 4 or np.linalg.matrix_rank(corners - corners[0], tol=1e-10) < 3:
        return 0.0
    return float(ConvexHull(corners).volume)


def geometry(rng, reflect):
    affine = np.eye(4)
    spacing = rng.uniform(0.6, 1.5, 3)
    if reflect:
        spacing[1] *= -1
    affine[:3, :3] = Rotation.random(random_state=rng).as_matrix() @ np.diag(spacing)
    # Rotate around the center of the 2x2x2 lattice, then shift that center.
    affine[:3, 3] = rng.uniform(-0.35, 0.35, 3) - affine[:3, :3] @ np.full(3, 0.5)
    return affine


def check():
    rng = np.random.default_rng(20261209)
    triples = np.array(list(combinations(range(12), 3)))
    records = []
    max_error = 0.0
    for case in range(24):
        masks = []
        for _ in range(2):
            mask = np.zeros(8, dtype=bool)
            mask[rng.choice(8, size=4, replace=False)] = True
            masks.append(mask.reshape(2, 2, 2))
        affines = [geometry(rng, False), geometry(rng, case % 2 == 0)]
        planes = [[voxel_planes(aff, idx) for idx in np.argwhere(mask)]
                  for aff, mask in zip(affines, masks)]
        volume = sum(intersection_volume(a, b, triples) for a in planes[0] for b in planes[1])
        denominator = sum(mask.sum() * abs(np.linalg.det(aff[:3, :3]))
                          for mask, aff in zip(masks, affines))
        score = 2 * volume / denominator
        record = {"case": case, "polyhedral_reference": float(score)}
        for direction, i in (("forward", 0), ("swapped", 1)):
            lo, hi = dice_bounds(masks[i], affines[i], masks[1-i], affines[1-i], depth=4)
            if not lo - 1e-9 <= score <= hi + 1e-9:
                raise ValueError(f"Reference outside interval: {case}, {direction}, {lo}, {score}, {hi}")
            record[direction] = [float(lo), float(hi)]
            estimate = clipped_dice(masks[i], affines[i], masks[1-i], affines[1-i])
            error = abs(score - estimate)
            if error > 1e-9:
                raise ValueError(f"Polyhedral implementations disagree: {case}, {direction}, {error}")
            record[direction + "_clipped"] = estimate
            max_error = max(max_error, error)
        records.append(record)
    return {"seed": 20261209, "depth": 4, "max_clipping_error": float(max_error), "cases": records}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    result_path = parser.parse_args().output
    result_path.write_text(json.dumps(check(), indent=2) + "\n", encoding="utf-8")
