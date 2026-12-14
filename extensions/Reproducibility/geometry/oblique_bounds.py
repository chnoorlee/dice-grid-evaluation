"""Native binary voxel-cell Dice bounds under an invertible three-dimensional affine."""

from fractions import Fraction
from itertools import product

import numba as nb
import numpy as np


def rational_map(source_affine, target_affine):
    """Solve target * map = source using the exact binary values of the headers."""
    source, target = (np.asarray(a, dtype=np.float64) for a in (source_affine, target_affine))
    for affine in (source, target):
        if affine.shape != (4, 4) or not np.isfinite(affine).all() or not np.array_equal(
                affine[3], [0, 0, 0, 1]):
            raise ValueError("Expected a finite affine with a standard homogeneous last row")
    rows = [[Fraction(float(x)) for x in row] for row in np.column_stack((target, source))]
    for j in range(4):
        pivot = next((i for i in range(j, 4) if rows[i][j]), None)
        if pivot is None:
            raise ValueError("Singular target affine")
        rows[j], rows[pivot] = rows[pivot], rows[j]
        scale = rows[j][j]
        rows[j] = [x / scale for x in rows[j]]
        for i in range(4):
            if i != j:
                factor = rows[i][j]
                rows[i] = [a - factor * b for a, b in zip(rows[i], rows[j])]
    return [row[4:] for row in rows]


def voxel_volume(affine):
    a, b, c = [[Fraction(float(v)) for v in row[:3]] for row in affine[:3]]
    det = a[0] * (b[1]*c[2] - b[2]*c[1]) - a[1] * (b[0]*c[2] - b[2]*c[0]) + a[2] * (b[0]*c[1] - b[1]*c[0])
    if det == 0:
        raise ValueError("Singular source affine")
    return abs(det)


@nb.njit
def box_state(mask, cx, cy, cz, radius):
    # Zero extension. The outward-padded index box may include face contacts.
    x0 = int(np.floor(cx - radius[0] + 0.5))
    y0 = int(np.floor(cy - radius[1] + 0.5))
    z0 = int(np.floor(cz - radius[2] + 0.5))
    x1 = int(np.floor(cx + radius[0] + 0.5))
    y1 = int(np.floor(cy + radius[1] + 0.5))
    z1 = int(np.floor(cz + radius[2] + 0.5))
    nx, ny, nz = mask.shape
    hits_background = x0 < 0 or y0 < 0 or z0 < 0 or x1 >= nx or y1 >= ny or z1 >= nz
    hits_foreground = False
    for x in range(max(0, x0), min(nx - 1, x1) + 1):
        for y in range(max(0, y0), min(ny - 1, y1) + 1):
            for z in range(max(0, z0), min(nz - 1, z1) + 1):
                if mask[x, y, z]:
                    hits_foreground = True
                else:
                    hits_background = True
                if hits_foreground and hits_background:
                    return 2
    return 1 if hits_foreground else 0


@nb.njit(parallel=True)
def accumulate(mask, foreground, linear, offset, radii, child_shifts):
    depth = radii.shape[0] - 1
    counts = np.empty((len(foreground), 2), dtype=np.int64)
    for q in nb.prange(len(foreground)):
        centers = np.zeros((7 * depth + 1, 3))
        levels = np.zeros(7 * depth + 1, dtype=np.int64)
        for k in range(3):
            centers[0, k] = offset[k]
            for j in range(3):
                centers[0, k] += linear[k, j] * foreground[q, j]
        top = 0
        fixed, mixed = 0, 0
        while top >= 0:
            level = levels[top]
            cx, cy, cz = centers[top, 0], centers[top, 1], centers[top, 2]
            state = box_state(mask, cx, cy, cz, radii[level])
            top -= 1
            if state == 1:
                fixed += 8 ** (depth - level)
            elif state == 2:
                if level == depth:
                    mixed += 1
                else:
                    for child in range(8):
                        top += 1
                        centers[top, 0] = cx + child_shifts[level, child, 0]
                        centers[top, 1] = cy + child_shifts[level, child, 1]
                        centers[top, 2] = cz + child_shifts[level, child, 2]
                        levels[top] = level + 1
        counts[q, 0], counts[q, 1] = fixed, mixed
    return counts[:, 0].sum(), counts[:, 1].sum()


def dice_bounds(source, source_affine, target, target_affine, depth=4):
    """Return conservative floating endpoints of the native foreground-cell Dice."""
    if len(source.shape) != 3 or len(target.shape) != 3 or source.dtype != bool or target.dtype != bool:
        raise ValueError("Expected 3D boolean support masks")
    if not isinstance(depth, int) or not 0 <= depth <= 8:
        raise ValueError("Depth must be an integer from 0 to 8")
    n, m = int(np.count_nonzero(source)), int(np.count_nonzero(target))
    vs, vt = voxel_volume(source_affine), voxel_volume(target_affine)
    denom = n*vs + m*vt
    if denom == 0:
        return 1., 1.
    if n == 0 or m == 0:
        return 0., 0.
    if n * 8**depth >= 2**63:
        raise OverflowError("Subcell accumulator would overflow")
    if source.shape == target.shape and np.array_equal(source_affine, target_affine):
        overlap = int(np.count_nonzero(source & target))*vs
        low = high = 2*overlap / denom
    else:
        mapping = np.array(rational_map(source_affine, target_affine), dtype=float)
        linear, offset = mapping[:3, :3], mapping[:3, 3]
        # Bound binary64 roundoff in coefficient conversion, center propagation,
        # AABB support radii and the final index expressions. For each row each
        # summand is transformed by fewer than 32+8*depth rounded operations.
        scale = abs(offset) + np.abs(linear) @ (np.array(source.shape, dtype=float) + 2.) + 2.
        if not np.isfinite(scale).all() or np.max(scale) >= 2.**50:
            raise ValueError("Transformed coordinates exceed the supported integer-index range")
        pad = (32 + 8*depth) * np.finfo(float).eps * scale
        radii = np.array([np.sum(abs(linear), axis=1) * (0.5**(i+1)) + pad for i in range(depth+1)])
        signs = np.array(list(product((-1., 1.), repeat=3)))
        shifts = np.empty((depth, 8, 3))
        for level in range(depth):
            shifts[level] = (signs @ linear.T) * (0.5**(level+2))
        fixed, mixed = accumulate(np.ascontiguousarray(target), np.argwhere(source),
                                  linear, offset, radii, shifts)
        if not 0 <= fixed <= fixed + mixed <= n * 8**depth:
            raise ArithmeticError("Volume accounting failed")
        low = 2 * fixed*vs / (8**depth * denom)
        high = 2 * min((fixed+mixed)*vs / 8**depth, m*vt) / denom
    return (max(0., np.nextafter(float(low), -np.inf)), min(1., np.nextafter(float(high), np.inf)))
