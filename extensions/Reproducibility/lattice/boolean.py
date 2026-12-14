"""Independent finite-domain Boolean feasibility using integer cardinality sums."""
from math import gcd

import z3

from exact import build, check_example, realize
from lattice import require


def test_feasible(grid, archive, sign, budget, opposite=False, *, seed=0):
    model, base, chosen, costs, base_num, ca, cb, den = build(grid, archive, sign)
    band = den*5_000_001//10**9
    target = -band-1 if opposite else band
    if base_num > target:
        return 'lower_bound', None, None, 0.0
    if costs:
        c = gcd(*(v for _, v in costs))
        from exact import cp
        model.add(cp.LinearExpr.weighted_sum([b for b, _ in costs],
                                              [v//c for _, v in costs]) <= (target-base_num)//c)
    solver = z3.SolverFor('QF_FD')
    solver.set(timeout=int(budget*1000), random_seed=seed)
    bits = [z3.Bool(f'v{i}') for i in range(len(model.proto.variables))]
    for var in model.proto.variables:
        require(list(var.domain) == [0, 1], 'expected Boolean')
    for ct in model.proto.constraints:
        if ct.has_exactly_one():
            solver.add(z3.PbEq([(bits[i], 1) for i in ct.exactly_one.literals], 1))
            continue
        require(ct.has_linear(), 'unknown Boolean equation')
        lin = ct.linear
        terms = []
        shift = 0
        for i, a in zip(lin.vars, lin.coeffs, strict=True):
            require(i >= 0, 'signed literal')
            if a < 0:
                terms.append((z3.Not(bits[i]), -a))
                shift -= a
            elif a > 0:
                terms.append((bits[i], a))
        low, high = lin.domain
        require(sum(v for _, v in terms) < 2**30 and 0 <= high+shift < 2**30, 'PB bound')
        if low == high:
            solver.add(z3.PbEq(terms, high+shift))
        else:
            require(low == -2**63, 'gap relation')
            solver.add(z3.PbLe(terms, high+shift))
    status = solver.check()
    if status == z3.unsat:
        return 'infeasible', None, None, 0.0
    if status == z3.unknown:
        return 'unknown', None, None, 0.0
    sol = solver.model()
    for group, patterns, variables in chosen:
        selected = [q for q, var in zip(patterns, variables, strict=True)
                    if z3.is_true(sol.eval(bits[var.index]))]
        require(len(selected) == 1, 'assignment')
        base[group] = selected[0]
    masks = realize(grid, base, ca, cb, sign)
    number = check_example(grid, archive, masks, ca, cb, sign)
    require(number <= target, 'wrong counterexample')
    return 'attained', masks, number, 0.0

