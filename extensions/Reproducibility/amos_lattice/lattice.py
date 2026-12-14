"""Binary-reference witnesses and outer bounds on the AMOS22 native lattice.

Coordinates are relative to the reference lower edge, or to an aligned
crop whose lower indices are multiples of (2, 2, 4). All array axes follow
the released evaluator, including its signed-permutation alignment.
"""

from __future__ import annotations

from hashlib import sha256
from itertools import product

import numpy as np


STEP = np.array([2, 2, 4])
SCALE = np.array([4, 4, 2])
PHASES = (1, 3, 5, 7)
TOL = 1e-9
DELTA = 0.005 + TOL


def require(value, detail):
    if not value:
        raise ValueError(detail)


def block_strides(shape):
    return np.array([shape[1] * shape[2], shape[2], 1], dtype=np.int64)


def in_field(coords, low, high):
    return ((coords >= low) & (coords < high)).all(axis=-1)


def changed_digest(old, new, start):
    """Hash global native coordinates and new values, in lexicographic order."""
    index = np.argwhere(old != new)
    vals = new[tuple(index.T)]
    digest = sha256(np.column_stack([start + index, vals]).astype("<i4").tobytes()).hexdigest()
    return index, digest


def verify_changes(old, new, index, low, high, p, preserve_centers, preserve_counts):
    """Project signed changes by an integer sweep, independent of the optimizing routines."""
    require(old.dtype == new.dtype == bool and old.shape == new.shape, "Changed lattice")
    require(in_field(index, low, high).all(), "Change outside image")
    delta = np.where(new[tuple(index.T)], 1, -1)
    require(delta.sum() == 0 and old.sum() == new.sum(), "Foreground mass changed")
    if len(index) == 0:
        return
    if preserve_counts:
        _, inv = np.unique((index // STEP) @ block_strides(np.array(old.shape) // STEP),
                           return_inverse=True)
        totals = np.zeros(inv.max() + 1, dtype=np.int64)
        np.add.at(totals, inv, delta)
        require(not totals.any(), "Aligned block counts changed")
    if p is None:
        return
    if preserve_centers:
        # A native voxel contains a coarse center exactly when its left edge
        # precedes that center by less than one native voxel.
        sampled = (((p + 4 - index * SCALE) % 8) < SCALE).all(axis=1)
        require(not sampled.any(), "Coarse center labels changed")
    # In 1/4, 1/4, 1/2 units, each coarse edge is p mod 8 along each axis.
    q = index * SCALE - p
    cell = q // 8
    left = np.minimum(SCALE, 8 - q % 8)
    right = SCALE - left
    lo = cell.min(axis=0)
    upper = cell.max(axis=0) + 2
    accum = np.zeros(upper - lo, dtype=np.int64)
    for offset in product((0, 1), repeat=3):
        size = np.prod(np.where(offset, right, left), axis=1)
        np.add.at(accum, tuple((cell - lo + offset).T), size * delta)
    require(not accum.any(), "Fractional R archive changed")


def runs(ref, scores, p, first_z, last_z):
    """Return extrema for the three nested families of admissible z permutations."""
    require(p in PHASES, "Unexpected diagonal phase")
    first = p // 2 + 1
    first += 4 * max(0, (first_z + 1 - first + 3) // 4)
    stop = last_z - 2
    if first >= stop:
        return
    windows = [ref[:, :, first + k:stop + k:4] for k in range(3)]
    i, j, k = np.where((windows[0] != windows[1]) | (windows[1] != windows[2]))
    z0 = k * 4 + first
    base = (i * ref.shape[1] + j) * ref.shape[2] + z0
    idx = base[:, None] + np.arange(3)
    bits = ref.ravel()[idx]
    minority = bits.sum(axis=1) == 1
    old = np.argmax(bits == minority[:, None], axis=1)
    weight = scores.ravel()[idx] * np.where(minority, 1, -1)[:, None]
    center_xy = ((i % 2) == ((p + 4) // 4 % 2)) & ((j % 2) == ((p + 4) // 4 % 2))
    allowed = np.ones(idx.shape, dtype=bool)
    for name in ("fraction", "center", "center_aligned"):
        if name == "center":
            allowed[center_xy] = ((old[center_xy, None] == 1) == (np.arange(3) == 1))
        if name == "center_aligned":
            allowed &= ((z0[:, None] + np.arange(3)) // 4 == (z0 + old)[:, None] // 4)
        require(allowed[np.arange(len(old)), old].all(), "Original reference excluded")
        for side, factor in (("low", 1), ("high", -1)):
            price = factor * weight
            target = np.argmin(np.where(allowed, price, np.inf), axis=1)
            better = price[np.arange(len(old)), target] < price[np.arange(len(old)), old]
            src, dst = (base + old)[better], (base + target)[better]
            yield name, side, src, dst


def run_extremes(ref, scores, p, first_z, last_z):
    found = False
    for name, side, src, dst in runs(ref, scores, p, first_z, last_z):
        found = True
        changed = ref.copy(order="C")
        changed.ravel()[src] ^= True
        changed.ravel()[dst] ^= True
        yield name, side, changed
    if not found:
        for name, side in product(("fraction", "center", "center_aligned"), ("low", "high")):
            yield name, side, ref.copy()


def aligned_extremes(ref, scores, low, high):
    """Exact extrema if only aligned R counts and the native predictions are kept."""
    n = np.array(ref.shape)
    require(not (n % STEP).any(), "Incomplete aligned work block")
    x, y, z = n // STEP
    counts = ref.reshape(x, 2, y, 2, z, 4).sum(axis=(1, 3, 5))
    mixed = np.argwhere((counts > 0) & (counts < 16))
    starts = mixed * STEP
    offsets = np.array(list(product(range(2), range(2), range(4))))
    positions = starts[:, None, :] + offsets
    valid = in_field(positions, low, high)
    number = counts[tuple(mixed.T)]
    require((valid.sum(axis=1) >= number).all(), "Aligned block overfilled")
    loc = positions @ block_strides(n)
    weight = scores.ravel()[loc]
    for side, sign in (("low", 1), ("high", -1)):
        order = np.argsort(np.where(valid, sign * weight, np.inf), axis=1, kind="stable")
        result = ref.copy(order="C")
        result.ravel()[np.take_along_axis(loc, order, axis=1)] = np.arange(16) < number[:, None]
        yield side, result


def integer_masses(ref, p):
    """Convolve fourfold x,y and twofold z lengths. Coarse-cell total is 512."""
    values = ref.astype(np.int16)
    lengths = []
    for axis in (2, 1, 0):
        stride, scale = STEP[axis], SCALE[axis]
        offset, remainder = divmod(p, scale)
        h = np.array([scale - remainder, *([scale] * (stride - 1)), remainder],
                     dtype=np.int16)
        lengths.insert(0, h)
        vals = np.moveaxis(values, axis, 0)
        stop = len(vals) - stride
        values = np.moveaxis(sum(w * vals[offset + k:stop + k:stride]
                                for k, w in enumerate(h)), 0, axis)
    require(values.sum(dtype=np.int64) == 32 * ref.sum(dtype=np.int64),
            "Incomplete mixed-cell coverage")
    return values, lengths


def dual_lower(price, idx, mass, demand, active):
    """Feasible dual value using independent cell cutoffs and shared per-voxel variables."""
    ordered = np.argsort(np.where(active, price[idx], np.inf), axis=1)
    ordered_weight = np.take_along_axis(mass * active, ordered, axis=1)
    cutoff = np.argmax(ordered_weight.cumsum(axis=1) >= demand[:, None], axis=1)
    row = np.arange(len(demand))
    multipliers = price[idx[row, ordered[row, cutoff]]]
    used = np.zeros(len(price), dtype=bool)
    used[idx[active]] = True
    contribution = np.bincount(idx.ravel(), (mass * active * multipliers[:, None]).ravel(),
                               minlength=len(price)) / 32
    return float((multipliers @ demand) / 32 +
                 np.minimum(0, price[used] - contribution[used]).sum())


def conditional_outer(ref, scores, low, high, p):
    """Conditional limits when A and B are fixed. One shifted archive only.

    'ref' supplies observed integer masses and a feasibility check. The linear
    optimization itself uses only the masses, support, native predictions and
    reference cardinality. Every location outside mixed cells is forced by a
    pure cell. Integer capacities and pure-cell checks are exact.
    """
    masses, lengths = integer_masses(ref, p)
    mixed = np.argwhere((masses > 0) & (masses < 512))
    original = float(scores[ref].sum())
    if not len(mixed):
        return original, original, 0, 0
    shifts = np.array(list(product(range(3), range(3), range(5))))
    capacities = np.prod(np.array([h[shifts[:, a]] for a, h in enumerate(lengths)]), axis=0)
    starts = mixed * STEP + p // SCALE
    linear = block_strides(ref.shape)
    edges = (starts @ linear)[:, None] + (shifts @ linear)[None, :]
    vox, inv = np.unique(edges.ravel(), return_inverse=True)
    idx = inv.reshape(edges.shape)
    truth = ref.ravel()[vox]
    prices = scores.ravel()[vox]
    demand = masses[tuple(mixed.T)].astype(np.int32)
    require(np.array_equal(truth[idx] @ capacities, demand), "Incorrect mixed-cell projection")
    covered = np.zeros(len(vox), dtype=np.int32)
    np.add.at(covered, idx, capacities)
    require((covered <= 32).all(), "Native voxel received excess overlap")
    coords = np.stack(np.unravel_index(vox, ref.shape), axis=-1)
    unknown = (covered == 32) & in_field(coords, low, high)
    initial_unknown = int(unknown.sum())
    while unknown.any():
        active = unknown[idx]
        room = active @ capacities
        residual = demand - ((~active & truth[idx]) @ capacities)
        require(((residual >= 0) & (residual <= room)).all(), "Infeasible cell demand")
        must_zero = active & (capacities > residual[:, None])
        must_one = active & (capacities > (room - residual)[:, None])
        if not (must_zero.any() or must_one.any()):
            break
        require(not truth[idx[must_zero]].any() and truth[idx[must_one]].all(),
                "A binary implication excluded the observed assignment")
        unknown[idx[must_zero | must_one]] = False
    if not unknown.any():
        return original, original, initial_unknown, 0
    fixed = original - prices[truth & unknown].sum()
    rows = active.any(axis=1)
    args = idx[rows], capacities, residual[rows], active[rows]
    lower = fixed + dual_lower(prices, *args)
    upper = fixed - dual_lower(-prices, *args)
    return float(lower), float(upper), initial_unknown, int(unknown.sum())

