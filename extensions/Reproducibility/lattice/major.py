"""Equivalent integer epigraph model, distinct from one-hot tuple search."""
from __future__ import annotations

from math import gcd

import numpy as np

from exact import admissible, check_example, cp, realize
from lattice import require, SCALE, overlap


def build(grid, archive, sign, opposite):
    R, A, B, J = archive
    if sign == -1:
        A, B = B, A
    nr, na, nb = (int(t.sum()//SCALE) for t in (R, A, B))
    den = (nr+na)*(nr+nb)
    ca, cb = 2*(nr+nb), 2*(nr+na)
    m = min(ca, cb)
    require(sign in (-1, 1) and den > 0, 'invalid comparison')
    rhs = [R, A-J, B-J, J, A, B, grid.total-A-B+J]
    supports = [grid.solve(y) for y in rhs]
    domains = np.stack([s.domains for s in supports], axis=1)
    fixed = np.zeros((len(grid.size), 4), dtype=np.int64)
    for k in (1, 2, 3):
        fixed[domains[:, :4] == (1 << k)] = k
    var_groups = np.flatnonzero(np.any(domains[:, :4] & (domains[:, :4]-1), axis=1))
    model = cp.CpModel()
    variables = [{} for _ in range(4)]
    cost = []
    intersections = [[], [], [], []]
    rule = [m, m, ca-m, cb-m]
    for g in var_groups.tolist():
        n = int(grid.size[g])
        patterns = admissible(n, *domains[g].tolist())
        q = []
        for d, vals in enumerate(zip(*patterns, strict=True)):
            u = sorted(set(vals))
            if len(u) > 1:
                var = model.new_int_var_from_domain(cp.Domain.from_values(u), '')
                q.append(var)
                variables[d][g] = var
            else:
                fixed[g, d] = u[0]
                q.append(u[0])
        if all(isinstance(c, int) for c in q):
            continue
        r, x, y, j = q
        for z, vals in zip((x+j, y+j, n-x-y-j), zip(*[(u+v, w+v, n-u-w-v)
                  for _, u, w, v in patterns], strict=True), strict=True):
            if not isinstance(z, int):
                model.add_linear_expression_in_domain(z, cp.Domain.from_values(sorted(set(vals))))
        # Minimum over references of the given count, attained simultaneously by
        # filling B-only first, A-only last and ordering the two middle classes.
        vals_by_q = [(rr+xx-n, yy-rr, rr+xx+jj-n, yy+jj-rr)
                     for rr, xx, yy, jj in patterns]
        expr = [r+x-n, y-r, r+x+j-n, y+j-r]
        for k, vals in enumerate(zip(*vals_by_q, strict=True)):
            if rule[k] == 0:
                continue
            shift = (0, y, 0, y+j)[k]
            if max(vals) <= 0:
                term = 0
            elif min(vals) >= 0:
                term = expr[k]
            else:
                term = model.new_int_var(0, max(vals), '')
                model.add_max_equality(term, [expr[k], 0])
            cost.append(rule[k]*(term-shift))
            intersections[k].append((term-shift)*(1 if k%2 == 0 else -1))
    # Every group with a free variable was accounted for by the epigraph.
    free = sorted({g for variables_in_dim in variables for g in variables_in_dim})
    fixed_for_cost = fixed.copy()
    fixed_for_cost[free] = 0
    rr, aa, bb = realize(grid, fixed_for_cost, ca, cb, 1)
    fixed_num = ca*int((rr & aa).sum())-cb*int((rr & bb).sum())
    by_column = grid.W.tocsc()
    for d in range(4):
        diffs = rhs[d]-grid.W @ fixed[:, d]
        equations = {}
        for g, var in variables[d].items():
            sl = slice(by_column.indptr[g], by_column.indptr[g+1])
            for i, w in zip(by_column.indices[sl], by_column.data[sl], strict=True):
                equations.setdefault(int(i), []).append((var, int(w)))
        for i, equation in equations.items():
            c = gcd(*(v for _, v in equation))
            require(int(diffs[i]) % c == 0, 'row gcd')
            model.add(cp.LinearExpr.weighted_sum([b for b, _ in equation],
                                                  [v//c for _, v in equation]) == int(diffs[i])//c)
            diffs[i] = 0
        require(not np.any(diffs), 'unaccounted mass')
    band = den*5_000_001//1_000_000_000
    target = -band-1 if opposite else band
    model.add(cp.LinearExpr.sum(cost) <= target-fixed_num)
    # Redundant integer constraints on the attained extremal intersections.
    for k, mask in enumerate((aa & ~bb, bb & ~aa, aa, bb)):
        if not rule[k]:
            intersections[k] = 0
            continue
        z = cp.LinearExpr.sum(intersections[k])+int((rr & mask).sum())
        lo, hi = overlap(grid, supports[0], supports[(1, 2, 4, 5)[k]])
        intersections[k] = model.new_int_var(lo, hi, '')
        model.add(intersections[k] == z)
    x, y, a, b = intersections
    model.add(m*(x-y)+(ca-m)*a-(cb-m)*b <= target)
    model.minimize(m*(x-y)+(ca-m)*a-(cb-m)*b)
    return model, fixed, variables, ca, cb, target


def test_feasible(grid, archive, sign, budget, opposite=False, *, seed=0):
    model, fixed, variables, ca, cb, target = build(grid, archive, sign, opposite)
    error = model.validate()
    require(not error, error)
    solver = cp.CpSolver()
    params = solver.parameters
    params.num_workers = 1
    params.random_seed = seed
    params.linearization_level = 2
    params.use_exact_lp_reason = True
    params.stop_after_first_solution = True
    params.max_deterministic_time = float(budget)
    params.use_sat_inprocessing = True
    status = solver.solve(model)
    used = solver.response_proto.deterministic_time
    if status == cp.INFEASIBLE:
        return 'infeasible', None, None, used
    if status == cp.UNKNOWN:
        return 'unknown', None, None, used
    require(status in (cp.FEASIBLE, cp.OPTIMAL), f'CP-SAT status {status}')
    for d in range(4):
        for g, var in variables[d].items():
            fixed[g, d] = solver.value(var)
    masks = realize(grid, fixed, ca, cb, 1)
    if sign == -1:
        masks = masks[[0, 2, 1]]
        ca, cb = cb, ca
    num = check_example(grid, archive, masks, ca, cb, sign)
    require(num <= target, 'bad counterexample score')
    return 'attained', masks, num, used

