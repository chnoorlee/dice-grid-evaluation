"""Floating-point voxel-polyhedron intersection, independent of octree classification."""

import numba as nb
import numpy as np

from oblique_bounds import rational_map, voxel_volume


def parallelepiped_faces(linear):
    faces = []
    for axis in range(3):
        other = [i for i in range(3) if i != axis]
        for side in (-.5, .5):
            face = []
            for a, b in ((-.5, -.5), (.5, -.5), (.5, .5), (-.5, .5)):
                corner = np.empty(3)
                corner[axis] = side
                corner[other] = a, b
                face.append(linear @ corner)
            faces.append(face)
    return np.array(faces)


@nb.njit
def append_unique(cap, ncap, point):
    for j in range(ncap):
        if (abs(cap[j, 0]-point[0]) <= 2e-13 and abs(cap[j, 1]-point[1]) <= 2e-13
                and abs(cap[j, 2]-point[2]) <= 2e-13):
            return ncap
    if ncap >= len(cap):
        raise ValueError("Convex cap buffer exceeded")
    cap[ncap] = point
    return ncap + 1


@nb.njit
def intersection_volume(initial_faces, cx, cy, cz):
    # Clip the source parallelepiped to a target unit cube centered at zero.
    # Each convex face is kept in cyclic order; a cut adds one convex cap.
    faces = np.empty((14, 24, 3))
    next_faces = np.empty_like(faces)
    counts = np.zeros(14, dtype=np.int64)
    next_counts = np.zeros_like(counts)
    cap = np.empty((24, 3))
    center = np.array([cx, cy, cz])
    for f in range(6):
        counts[f] = 4
        for j in range(4):
            for k in range(3):
                faces[f, j, k] = initial_faces[f, j, k] + center[k]
    nf = 6
    for axis in range(3):
        for side in (-1, 1):
            ncap, new_nf = 0, 0
            for f in range(nf):
                nout = 0
                for j in range(counts[f]):
                    prev = (j-1) % counts[f]
                    a, b = faces[f, prev], faces[f, j]
                    da, db = side * a[axis] - .5, side * b[axis] - .5
                    if (da > 0) != (db > 0):
                        t = da / (da-db)
                        point = next_faces[new_nf, nout]
                        for k in range(3):
                            point[k] = a[k] + t*(b[k]-a[k])
                        point[axis] = side * .5
                        ncap = append_unique(cap, ncap, point)
                        if da != 0. and db != 0.:
                            nout += 1
                    if db <= 0:
                        next_faces[new_nf, nout] = b
                        nout += 1
                if nout >= 3:
                    next_counts[new_nf] = nout
                    new_nf += 1
            if new_nf == 0:
                return 0.
            if ncap >= 3:
                p, q = (axis+1) % 3, (axis+2) % 3
                cp, cq = 0., 0.
                for j in range(ncap):
                    cp += cap[j, p]
                    cq += cap[j, q]
                angles = np.empty(ncap)
                for j in range(ncap):
                    angles[j] = np.arctan2(cap[j, q]-cq/ncap, cap[j, p]-cp/ncap)
                order = np.argsort(angles)
                for j in range(ncap):
                    next_faces[new_nf, j] = cap[order[j]]
                next_counts[new_nf] = ncap
                new_nf += 1
            faces, next_faces = next_faces, faces
            counts, next_counts = next_counts, counts
            nf = new_nf
    interior = np.zeros(3)
    for f in range(nf):
        for k in range(3):
            interior[k] += faces[f, 0, k] / nf
    volume = 0.
    for f in range(nf):
        a = faces[f, 0] - interior
        for j in range(1, counts[f]-1):
            b, c = faces[f, j] - interior, faces[f, j+1] - interior
            determinant = (a[0]*(b[1]*c[2]-b[2]*c[1]) + a[1]*(b[2]*c[0]-b[0]*c[2])
                           + a[2]*(b[0]*c[1]-b[1]*c[0]))
            volume += abs(determinant) / 6.
    return volume


@nb.njit
def occupied(mask, i, j, k):
    return (0 <= i < mask.shape[0] and 0 <= j < mask.shape[1] and 0 <= k < mask.shape[2]
            and mask[i, j, k])


@nb.njit(parallel=True)
def intersect_cells(points, target, linear, offset, faces, radius, source_volume):
    contributions = np.empty(len(points))
    for n in nb.prange(len(points)):
        center = np.empty(3)
        for k in range(3):
            center[k] = offset[k]
            for q in range(3):
                center[k] += linear[k, q]*points[n, q]
        lo = np.floor(center - radius + .5).astype(np.int64)
        hi = np.ceil(center + radius - .5).astype(np.int64)
        count = 0
        for i in range(lo[0], hi[0]+1):
            for j in range(lo[1], hi[1]+1):
                for k in range(lo[2], hi[2]+1):
                    count += int(occupied(target, i, j, k))
        total = np.prod(hi - lo + 1)
        if count == 0:
            contributions[n] = 0.
        elif count == total:
            contributions[n] = source_volume
        else:
            smaller_is_foreground = count <= total//2
            partial = 0.
            for i in range(lo[0], hi[0]+1):
                for j in range(lo[1], hi[1]+1):
                    for k in range(lo[2], hi[2]+1):
                        if occupied(target, i, j, k) == smaller_is_foreground:
                            partial += intersection_volume(faces, center[0]-i, center[1]-j, center[2]-k)
            contributions[n] = partial if smaller_is_foreground else source_volume-partial
    return contributions


def clipped_dice(source, source_affine, target, target_affine):
    """Evaluate native voxel-cell intersection in target index coordinates."""
    n, m = np.count_nonzero(source), np.count_nonzero(target)
    if n == 0 or m == 0:
        return 1. if n == m else 0.
    if source.shape == target.shape and np.array_equal(source_affine, target_affine):
        return 2*np.count_nonzero(source & target)/(n+m)
    transform = np.array(rational_map(source_affine, target_affine), dtype=float)
    linear, offset = transform[:3, :3], transform[:3, 3]
    radius = abs(linear).sum(axis=1)*.5
    vs = float(voxel_volume(source_affine) / voxel_volume(target_affine))
    parts = intersect_cells(np.argwhere(source), np.ascontiguousarray(target), linear, offset,
                            parallelepiped_faces(linear), radius, vs)
    if np.min(parts) < -1e-10*vs or np.max(parts) > (1+1e-10)*vs:
        raise ArithmeticError("Clipped volume outside feasible voxel volume")
    return float(2*parts.sum() / (n*vs+m))
