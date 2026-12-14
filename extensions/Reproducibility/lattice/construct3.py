"""Use a floating-point search only to propose native counts, never to certify."""
from warnings import catch_warnings, filterwarnings

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import coo_matrix

import compact
from lattice import require


def lp(model, seconds):
    low, high, lhs, rhs, coef = [], [], [], [], []
    selectors = []

    def constraint(pairs, l, h):
        coef.extend((len(lhs), col, val) for col, val in pairs)
        lhs.append(l)
        rhs.append(h)

    for col, var in enumerate(model.proto.variables):
        dom = list(var.domain)
        low.append(dom[0])
        high.append(dom[-1])
        if len(dom) > 2:
            selectors.append(([(col, 1)], dom))
    for ct in model.proto.constraints:
        lin = ct.linear
        dom = list(lin.domain)
        pairs = list(zip(lin.vars, lin.coeffs, strict=True))
        if len(dom) > 2:
            selectors.append((pairs, dom))
        else:
            constraint(pairs, -np.inf if dom[0] == -2**63 else dom[0],
                       np.inf if dom[-1] == 2**63-1 else dom[-1])
    obj = pairs
    for pairs, dom in selectors:
        allowed = [v for l, h in zip(dom[::2], dom[1::2], strict=True) for v in range(l, h+1)]
        start = len(low)
        low.extend([0]*len(allowed))
        high.extend([1]*len(allowed))
        constraint([(start+k, 1) for k in range(len(allowed))], 1, 1)
        constraint(pairs+[(start+k, -v) for k, v in enumerate(allowed)], 0, 0)
    c = np.zeros(len(low))
    for col, val in obj:
        c[col] = val
    row, col, val = zip(*coef, strict=True)
    a = coo_matrix((val, (row, col)), shape=(len(lhs), len(low))).tocsc()
    with catch_warnings():
        filterwarnings('ignore', 'Unrecognized options detected')
        return milp(c, integrality=1, bounds=Bounds(low, high),
                    constraints=LinearConstraint(a, lhs, rhs),
                    options={'threads': 1, 'time_limit': seconds, 'mip_rel_gap': 0.0, 'presolve': False, 'mip_max_improving_sols': 1})


def test_feasible(grid, archive, sign, budget, opposite=False, *, seed=0):
    model, fixed, variables, ca, cb, target = compact.build(grid, archive, sign, opposite)
    res = lp(model, budget)
    if res.x is not None:
        for d in range(4):
            for g, var in variables[d].items():
                fixed[g, d] = round(res.x[var.index])
        masks = compact.realize(grid, fixed, ca, cb, 1)
        if sign == -1:
            masks = masks[[0, 2, 1]]
            ca, cb = cb, ca
        num = compact.check_example(grid, archive, masks, ca, cb, sign)
        require(num <= target, 'bad counterexample score')
        return 'attained', masks, num, 0.0
    return 'unknown', None, None, 0.0

