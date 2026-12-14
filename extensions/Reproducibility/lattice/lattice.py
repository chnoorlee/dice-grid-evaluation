"""Integer native-grid identification at Task04's four diagonal (2,2,4) phases.

Only exact archived masses and known field geometry enter outer bounds. Original
binary arrays are used to form the archives and to construct verified witnesses.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from hashlib import sha256
from itertools import product

import numpy as np
from scipy.sparse import csr_matrix, kron

SCALE = 32  # 1/4 * 1/4 * 1/2 native volume, i.e. 1/512 coarse volume
COARSE = 16 * SCALE
PHASES = (1, 3, 5, 7)  # numerators over eight
VALUES = [tuple(k for k in range(4) if d & (1 << k)) for d in range(16)]


def require(ok, detail):
    if not ok:
        raise ValueError(detail)


def _axis(length, step, numerator):
    """Exact lengths using quarter steps in x,y and half steps in z."""
    scale = 8 // step
    origin = numerator - 8
    edges = np.arange(origin, length * scale + 8, 8)
    start = scale * np.arange(length)
    w = np.maximum(0, np.minimum(edges[1:, None], start + scale)
                   - np.maximum(edges[:-1, None], start))
    require((w.sum(axis=0) == scale).all(), 'partial coordinate coverage')
    return w.astype(np.int64)


def _prefix(bits, axes):
    for axis in axes:
        bits = np.bitwise_xor.accumulate(bits, axis=axis)
    return bits


class Lattice:
    """Group native voxels with identical columns. Only z can repeat."""
    def __init__(self, shape, phase):
        require(phase in PHASES and len(shape) == 3 and min(shape) > 0, 'geometry')
        self.shape = tuple(shape)
        self.phase = phase
        wx, wy, wz = (_axis(n, d, phase) for n, d in zip(shape, (2, 2, 4)))
        self.coarse = (len(wx), len(wy), len(wz))
        # Roots of consecutive runs of identical z footprints.
        roots = np.r_[0, 1 + np.nonzero(np.any(np.diff(wz) != 0, axis=0))[0]]
        depths = np.diff(np.r_[roots, shape[2]])
        require(int(depths.max()) <= 3, 'unexpected group size')
        self.ng = (shape[0], shape[1], len(roots))
        self.size = np.tile(depths, shape[0] * shape[1]).astype(np.int64)
        self.starts = (shape[2] * np.arange(shape[0] * shape[1])[:, None]
                       + roots[None, :]).ravel()
        self.group = np.repeat(np.arange(len(self.size)), self.size)
        self.W = kron(kron(csr_matrix(wx), csr_matrix(wy), format='csr'),
                      csr_matrix(wz[:, roots]), format='csr')
        self.total = self.W @ self.size
        self.nvox = int(np.prod(shape))
        require(np.all(self.W.sum(axis=0).A1 == SCALE), 'column sum')
        require(np.all(self.total <= COARSE), 'cell coverage')
        # A split column has positive volume in precisely two consecutive cells.
        split = [np.flatnonzero(np.count_nonzero(w, axis=0) == 2)
                 for w in (wx, wy, wz[:, roots])]
        self.corner = np.ix_(*split)
        self.long = np.ix_(split[0], split[1], np.flatnonzero(
            np.count_nonzero(wz[:, roots], axis=0) == 1))
        self.whole_z = wz[:, roots][:, self.long[2].ravel()].argmax(axis=0)
        require(tuple(len(a) for a in split) == tuple(n-1 for n in self.coarse),
                'split indexing')

    def archive(self, mask):
        flat = np.asarray(mask).ravel()
        require(flat.size == self.nvox and np.all((flat == 0) | (flat == 1)),
                'bad native mask')
        return self.W @ np.add.reduceat(flat.astype(np.int64), self.starts)

    def parity(self, y):
        """Recover corner values and the parity of z-whole counts by GF(2)."""
        y = np.asarray(y)
        require(y.dtype.kind == 'i' and y.shape == self.total.shape and
                np.all((y >= 0) & (y <= self.total)), 'invalid mass')
        require(y.sum() % SCALE == 0, 'non-integral native volume')
        corner = _prefix((y & 1).reshape(self.coarse), (0, 1, 2))
        known = np.zeros(self.ng, dtype=np.int64)
        known[self.corner] = corner[:-1, :-1, :-1]
        residual = y - self.W @ known.ravel()
        require(np.all(residual % 2 == 0) and np.all(residual >= 0),
                'bad corner parity')
        planes = _prefix(((residual // 2) & 1).reshape(self.coarse), (0, 1))
        known[self.long] = planes[:-1, :-1, self.whole_z]
        require(np.all((y - self.W @ known.ravel()) % 4 == 0), 'bad axial parity')
        domain = ((2 << self.size) - 1).reshape(self.ng)
        for index in (self.corner, self.long):
            domain[index] &= 5 << known[index]  # 0101 = {0,2}, 1010 = {1,3}
        return domain.ravel()

    def solve(self, y):
        domains = self.parity(y)
        pure = (y == 0) | (y == self.total)
        domains[self.W[y == 0].indices] &= 1
        full = self.W[y == self.total].indices
        domains[full] &= 1 << self.size[full]
        require(domains.min() > 0, 'parity conflicts with pure cells')
        # Restrict the propagation graph to the initially unfixed columns.
        free = np.flatnonzero(domains & (domains-1))
        fixed = np.floor(np.log2(domains)).astype(np.int64)
        fixed[free] = 0
        rhs = y - self.W @ fixed
        mat = self.W[:, free]
        relevant = np.flatnonzero(np.diff(mat.indptr))
        require(not np.any(pure[relevant]), 'pure row not resolved')
        rest = rhs.copy()
        rest[relevant] = 0
        require(not np.any(rest), 'inconsistent fixed archive')
        if len(free):
            domains[free] = propagate(mat[relevant], rhs[relevant], domains[free])
        return Support(y, domains)


def propagate(mat, rhs, start):
    """Generalized arc consistency on each exact weighted integer equation.

    An integer bit at position t represents a reachable sum t. The right-to-left
    pass keeps precisely the residuals compatible with an attainable prefix.
    """
    values = start.tolist()
    cols = mat.tocsc()
    by_col = [cols.indices[a:b].tolist() for a, b in zip(cols.indptr, cols.indptr[1:])]
    rows = [list(zip(mat.indices[a:b].tolist(), mat.data[a:b].tolist()))
            for a, b in zip(mat.indptr, mat.indptr[1:])]
    targets = rhs.tolist()
    todo = deque(range(len(rows)))
    pending = [True]*len(rows)
    while todo:
        i = todo.popleft()
        pending[i] = False
        row = rows[i]
        reachable = 1
        prefixes = []
        for g, w in row:
            prefixes.append(reachable)
            new = 0
            for k in VALUES[values[g]]:
                new |= reachable << (w*k)
            reachable = new
        require(targets[i] >= 0 and (reachable >> targets[i]) & 1,
                'unreachable cell mass')
        back = 1 << targets[i]
        for (g, w), prefix in zip(reversed(row), reversed(prefixes)):
            valid = 0
            new = 0
            for k in VALUES[values[g]]:
                bits = back >> (w*k)
                if prefix & bits:
                    valid |= 1 << k
                    new |= bits
            require(valid, 'empty domain')
            back = new
            if values[g] != valid:
                values[g] = valid
                for other in by_col[g]:
                    if other != i and not pending[other]:
                        todo.append(other)
                        pending[other] = True
    return np.asarray(values, dtype=np.int64)


@dataclass
class Support:
    mass: np.ndarray
    domains: np.ndarray


def _make_table():
    # For each feasible group size and pair of count domains, retain the
    # minimum possible count in each of the four R/S cells and both diagonals.
    table = np.zeros((4, 16, 16, 6), dtype=np.int64)
    for n in range(1, 4):
        for p, q in product(range(1, 2 << n), repeat=2):
            table[n, p, q] = np.min([
                (max(0, r+s-n), max(0, n-r-s), max(0, r-s), max(0, s-r),
                 abs(r-s), abs(r+s-n))
                for r, s in product(VALUES[p], VALUES[q])], axis=0)
    return table


TABLE = _make_table()


def overlap(grid, ref, cand):
    """Integer enclosure on native intersection count using local constraints."""
    r, s = ref.mass, cand.mass
    both, neither, only_r, only_s, diff, same = (grid.W @ TABLE[
        grid.size, ref.domains, cand.domains]).T
    lower = np.maximum.reduce([both, r+s-grid.total+neither,
                               (r+s-grid.total+same+1)//2])
    upper = np.minimum.reduce([r-only_r, s-only_s, (r+s-diff)//2])
    lo = int((lower.sum()+SCALE-1)//SCALE)
    hi = int(upper.sum()//SCALE)
    require(np.all(lower <= upper) and lo <= hi, 'invalid overlap enclosure')
    return lo, hi


def margin_bounds(r_mass, a_mass, b_mass, only_a, only_b, ra, rb):
    """Combine enclosures for A-only, B-only and the smaller residual term."""
    ca = 2*(r_mass+b_mass)
    cb = 2*(r_mass+a_mass)
    common = min(ca, cb)
    return (common*(only_a[0]-only_b[1]) + (ca-common)*ra[0] - (cb-common)*rb[1],
            common*(only_a[1]-only_b[0]) + (ca-common)*ra[1] - (cb-common)*rb[0])


def continuous(r, a, b, joint):
    """Reconstruct the original continuous extrema in integer numerator units."""
    def frechet(q):
        return int(np.maximum(0, r+q-COARSE).sum()), int(np.minimum(r, q).sum())
    return margin_bounds(*(int(x.sum()//SCALE) for x in (r, a, b)),
                         frechet(a-joint), frechet(b-joint), frechet(a), frechet(b))


def _digest(indices):
    return sha256(np.sort(indices).astype('<i8').tobytes()).hexdigest()


def witness(grid, r, a, b, target):
    """Construct the exact two reference masks by sorting within each footprint."""
    active = np.unique(grid.group[np.flatnonzero(r)])
    idx = grid.starts[active, None]+np.arange(3)
    valid = np.arange(3) < grid.size[active, None]
    idx[~valid] = 0  # sentinel, excluded before scoring
    counts = (valid & r.ravel()[idx]).sum(axis=1)
    total_r, total_a, total_b = (int(x.sum()) for x in (r, a, b))
    ca, cb = 2*(total_r+total_b), 2*(total_r+total_a)
    coef = ca*a.ravel()[idx] - cb*b.ravel()[idx]
    values, hashes = [], []
    for sign in (1, -1):
        key = np.where(valid, sign*coef, ca+cb+1)
        order = key.argsort(axis=1, kind='stable')
        keep = np.arange(3) < counts[:, None]
        selected = np.take_along_axis(idx, order, axis=1)[keep]
        mask = np.zeros(grid.nvox, dtype=bool)
        mask[selected] = True
        require(mask.sum() == total_r and np.array_equal(grid.archive(mask), target),
                'witness did not preserve archived reference')
        direct = ca*int((mask & a.ravel()).sum()) - cb*int((mask & b.ravel()).sum())
        require(sign*direct == np.sort(key, axis=1)[keep].sum(), 'witness score')
        values.append(direct)
        hashes.append(_digest(selected))
    return (*values, *hashes)


def strict(numerator, denominator):
    """Compare signed rational margin to exactly 0.005 + 1e-9."""
    left, right = int(numerator)*1_000_000_000, int(denominator)*5_000_001
    return int(left > right) - int(left < -right)


def decision(lower, upper, denominator):
    return int(strict(lower, denominator) == 1) - int(strict(upper, denominator) == -1)

