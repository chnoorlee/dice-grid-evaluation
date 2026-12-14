"""Pairwise consistency of exact local weighted-sum tables."""
from __future__ import annotations

from collections import defaultdict, deque

import numpy as np

from lattice import VALUES, require


def cart(dom, weights):
    arr = np.zeros((1, 0), dtype=np.int8)
    total = np.zeros(1, dtype=np.int64)
    for d, w in zip(dom, weights, strict=True):
        vals = VALUES[d]
        n = len(vals)
        total = (total[:, None]+np.array(vals, dtype=np.int64)[None, :]*w).ravel()
        arr = np.column_stack([np.repeat(arr, n, axis=0),
                               np.tile(np.asarray(vals, dtype=np.int8), len(arr))])
    return arr, total


def enumerate_row(dom, weights, target):
    split = len(dom)//2
    left, a = cart(dom[:split], weights[:split])
    right, b = cart(dom[split:], weights[split:])
    order = np.argsort(b)
    b = b[order]
    need = target-a
    starts = np.searchsorted(b, need)
    lens = np.searchsorted(b, need, side='right')-starts
    left_indices = np.repeat(np.arange(len(a)), lens)
    right_indices = np.arange(len(left_indices))+np.repeat(starts+lens-np.cumsum(lens), lens)
    require(len(left_indices), 'inconsistent table')
    return np.hstack((left[left_indices], right[order[right_indices]]))


def tables(grid, support):
    y = support.mass
    start = support.domains
    free = np.flatnonzero(start & (start-1))
    if not len(free):
        return []
    mat = grid.W[:, free]
    fixed = np.zeros_like(start)
    for k in (1, 2, 3):
        fixed[start == 1 << k] = k
    rhs = y-grid.W @ fixed
    tables = []
    for i in np.flatnonzero(np.diff(mat.indptr)):
        sl = slice(mat.indptr[i], mat.indptr[i+1])
        cols = free[mat.indices[sl]]
        dom = start[cols].tolist()
        rows = enumerate_row(dom, mat.data[sl], rhs[i])
        tables.append((cols, rows))
    return tables


def revise(tabs):
    n = len(tabs)
    incidence = defaultdict(list)
    common = [defaultdict(list) for _ in range(n)]
    for i, (cols, _) in enumerate(tabs):
        for a, col in enumerate(cols):
            for j, b in incidence[col]:
                common[i][j].append((a, b))
                common[j][i].append((b, a))
            incidence[col].append((i, a))
    queue = deque(range(n))
    pending = [True]*n
    while queue:
        i = queue.popleft()
        pending[i] = False
        for j, linked in common[i].items():
            src, dst = zip(*linked, strict=True)
            scale = 4**np.arange(len(src), dtype=np.int64)
            allowed = tabs[i][1][:, src] @ scale
            other = tabs[j][1][:, dst] @ scale
            ok = np.isin(other, allowed)
            require(np.any(ok), 'no shared support')
            if not np.all(ok):
                tabs[j] = (tabs[j][0], tabs[j][1][ok])
                if not pending[j]:
                    queue.append(j)
                    pending[j] = True
    return tabs


def refine(grid, support):
    tabs = revise(tables(grid, support))
    out = support.domains.copy()
    for cols, rows in tabs:
        out[cols] &= np.bitwise_or.reduce(1 << rows.astype(np.int64), axis=0)
    require(np.min(out) > 0, 'empty revised domain')
    return out

