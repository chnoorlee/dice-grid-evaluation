"""Exact finite-domain feasibility test for unresolved Task04 archives."""
from __future__ import annotations

from functools import lru_cache
from itertools import product
from math import gcd
from pathlib import Path
import sys

import numpy as np

from lattice import SCALE, VALUES, require

# Optional directory used by our private Windows environment.
if (Path(__file__).parent/'_local/ortools').is_dir():
    sys.path.insert(0, str(Path(__file__).parent/'_local'))

from ortools.sat.python import cp_model as cp


@lru_cache(maxsize=20000)
def admissible(n, dr, dx, dy, dj, da, db, de):
    """All locally supported counts of R, A-only, B-only and joint A,B."""
    rows = []
    for r, x, y, j in product(VALUES[dr], VALUES[dx], VALUES[dy], VALUES[dj]):
        if x+j in VALUES[da] and y+j in VALUES[db] and n-x-y-j in VALUES[de]:
            rows.append((r, x, y, j))
    require(rows, 'missing support')
    return tuple(rows)


def numerator(q, n, ca, cb, sign):
    r, x, y, j = q
    w = [ca*sign]*x + [-cb*sign]*y + [(ca-cb)*sign]*j + [0]*(n-x-y-j)
    return sum(sorted(w)[:r])


def realize(grid, counts, ca, cb, sign):
    """One canonical extremal assignment for each group of equally weighted voxels."""
    r, x, y, j = counts.T
    require(np.all(counts >= 0) and np.all(r <= grid.size)
            and np.all(x+y+j <= grid.size), 'bad count vector')
    # First x sites A-only, then y B-only, then j shared, then background.
    pos = np.arange(3)[None, :]
    a = (pos < x[:, None]) | ((pos >= (x+y)[:, None]) & (pos < (x+y+j)[:, None]))
    b = (pos >= x[:, None]) & (pos < (x+y+j)[:, None])
    valid = pos < grid.size[:, None]
    coef = np.where(valid, sign*(ca*a-cb*b), ca+cb+1)
    order = np.argsort(coef, axis=1, kind='stable')
    ref = np.argsort(order, axis=1) < r[:, None]
    return np.stack([ref[valid], a[valid], b[valid]])


def check_example(grid, archive, masks, ca, cb, sign):
    r, a, b = masks
    actual = (grid.archive(r), grid.archive(a), grid.archive(b), grid.archive(a & b))
    for y, observed in zip(archive, actual, strict=True):
        require(np.array_equal(y, observed), 'counterexample failed archive replay')
    return sign*(ca*int((r & a).sum())-cb*int((r & b).sum()))


def build(grid, archive, sign):
    """Exact integer model. One selected pattern per non-singleton group."""
    R, A, B, J = archive
    nr, na, nb = (int(t.sum()//SCALE) for t in (R, A, B))
    den = (nr+na)*(nr+nb)
    ca, cb = 2*(nr+nb), 2*(nr+na)
    require(sign in (-1, 1) and np.sign(den) == 1, 'invalid comparison')
    rhs = [R, A-J, B-J, J, A, B, grid.total-A-B+J]
    domains = np.stack([grid.solve(y).domains for y in rhs], axis=1)
    # Unambiguous groups need no model variables.
    base = np.zeros((len(grid.size), 4), dtype=np.int64)
    for k in (1, 2, 3):
        base[domains[:, :4] == (1 << k)] = k
    var_groups = np.flatnonzero(np.any(domains[:, :4] & (domains[:, :4]-1), axis=1))
    model = cp.CpModel()
    chosen = []
    costs = []
    terms = [[] for _ in range(4)]
    for g in var_groups.tolist():
        n = int(grid.size[g])
        patterns = admissible(n, *domains[g].tolist())
        f = [numerator(q, n, ca, cb, sign) for q in patterns]
        i = f.index(min(f))
        base[g] = patterns[i]
        if len(patterns) == 1:
            continue
        bits = [model.new_bool_var('') for _ in patterns]
        model.add_exactly_one(bits)
        chosen.append((g, patterns, bits))
        for tup, var, cost in zip(patterns, bits, f, strict=True):
            if cost > f[i]:
                costs.append((var, cost-f[i]))
            for d in range(4):
                diff = tup[d]-patterns[i][d]
                if diff:
                    terms[d].append((g, var, diff))
    # The base assignment minimizes each local cost before cross-cell constraints.
    base_masks = realize(grid, base, ca, cb, sign)
    rr, aa, bb = base_masks
    base_num = sign*(ca*int((rr & aa).sum())-cb*int((rr & bb).sum()))
    by_column = grid.W.tocsc()
    for d in range(4):
        diffs = rhs[d]-grid.W @ base[:, d]
        equations = {}
        for g, var, value in terms[d]:
            sl = slice(by_column.indptr[g], by_column.indptr[g+1])
            for i, w in zip(by_column.indices[sl], by_column.data[sl], strict=True):
                equations.setdefault(int(i), []).append((var, value*int(w)))
        for i, equation in equations.items():
            c = gcd(*(abs(v) for _, v in equation))
            require(int(diffs[i]) % c == 0, 'row gcd')
            model.add(cp.LinearExpr.weighted_sum([b for b, _ in equation],
                                                  [v//c for _, v in equation]) == int(diffs[i])//c)
            diffs[i] = 0
        require(not np.any(diffs), 'unaccounted mass')
    return model, base, chosen, costs, base_num, ca, cb, den


def test_feasible(grid, archive, sign, budget, opposite=False, *, seed=0):
    model, base, chosen, costs, base_num, ca, cb, den = build(grid, archive, sign)
    band = den*5_000_001//1_000_000_000
    target = -band-1 if opposite else band
    if base_num > target:
        return 'lower_bound', None, None, 0.0
    if costs:
        c = gcd(*(v for _, v in costs))
        model.add(cp.LinearExpr.weighted_sum([b for b, _ in costs],
                                              [v//c for _, v in costs]) <= (target-base_num)//c)
    error = model.validate()
    require(not error, error)
    solver = cp.CpSolver()
    params = solver.parameters
    params.num_workers = 1
    params.random_seed = seed
    params.linearization_level = 0
    params.max_deterministic_time = float(budget)
    params.use_sat_inprocessing = True
    status = solver.solve(model)
    used = solver.response_proto.deterministic_time
    if status == cp.INFEASIBLE:
        return 'infeasible', None, None, used
    if status == cp.UNKNOWN:
        return 'unknown', None, None, used
    require(status in (cp.FEASIBLE, cp.OPTIMAL), f'CP-SAT status {status}')
    for g, patterns, bits in chosen:
        selected = [q for q, bit in zip(patterns, bits, strict=True) if solver.value(bit)]
        require(len(selected) == 1, 'invalid pattern selection')
        base[g] = selected[0]
    masks = realize(grid, base, ca, cb, sign)
    num = check_example(grid, archive, masks, ca, cb, sign)
    require(num == base_num + sum(v*solver.value(bit) for bit, v in costs)
            and num <= target, 'bad counterexample score')
    return 'attained', masks, num, used

