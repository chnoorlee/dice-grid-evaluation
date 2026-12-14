"""Add exact projected integer cuts derived from neighboring cell tables."""
from itertools import combinations

import numpy as np

import costsearch as compact
import consistency
from lattice import Support, require


class Projections:
    def __init__(self, grid):
        self.grid = grid
        self.tables = []

    def __getattr__(self, name):
        return getattr(self.grid, name)

    def solve(self, vector):
        support = self.grid.solve(vector)
        tabs = consistency.revise(consistency.tables(self.grid, support))
        self.tables.append(tabs)
        domains = support.domains.copy()
        for cols, rows in tabs:
            domains[cols] &= np.bitwise_or.reduce(1 << rows.astype(np.int64), axis=0)
        require(domains.min() > 0, 'empty projection')
        return Support(vector, domains)

    def augment(self, model, variables):
        for tabs, mapping in zip(self.tables[:4], variables, strict=True):
            used = set()
            for cols, rows in tabs:
                active = {i: int(g) for i, g in enumerate(cols) if g in mapping}
                lo = rows.min(axis=0)
                hi = rows.max(axis=0)
                for i, j in combinations(active, 2):
                    gi, gj = active[i], active[j]
                    if (gi, gj) in used:
                        continue
                    used.add((gi, gj))
                    if lo[i] == hi[i] or lo[j] == hi[j]:
                        continue
                    a, b = mapping[gi], mapping[gj]
                    # Every globally feasible tuple is in this projection.
                    # A missing pair is therefore an exact redundant exclusion.
                    present = np.bincount(4*rows[:, i]+rows[:, j], minlength=16).reshape((4, 4))
                    missing = (present == 0) & present.any(axis=1)[:, None] & present.any(axis=0)
                    if not np.any(missing):
                        continue
                    model.add_forbidden_assignments([a, b], np.argwhere(missing).tolist())
                    ii, jj = np.nonzero(present)
                    for sign in (-1, 1):
                        vals = ii+sign*jj
                        low = int(lo[i]+(lo[j] if sign > 0 else -hi[j]))
                        high = int(hi[i]+(hi[j] if sign > 0 else -lo[j]))
                        if vals.min() > low or vals.max() < high:
                            model.add_linear_constraint(a+sign*b, int(vals.min()), int(vals.max()))


def test_feasible(grid, archive, sign, budget, opposite=False, *, seed=0):
    cp = compact.cp
    proj = Projections(grid)
    model, fixed, variables, ca, cb, target = compact.build(proj, archive, sign, opposite)
    proj.augment(model, variables)
    error = model.validate()
    require(not error, error)
    solver = cp.CpSolver()
    params = solver.parameters
    params.num_workers = 1
    params.random_seed = seed
    params.linearization_level = 2
    params.use_exact_lp_reason = True
    params.search_branching = cp.PSEUDO_COST_SEARCH
    params.stop_after_first_solution = True
    params.max_deterministic_time = float(budget)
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
    masks = compact.realize(grid, fixed, ca, cb, 1)
    if sign == -1:
        masks = masks[[0, 2, 1]]
        ca, cb = cb, ca
    num = compact.check_example(grid, archive, masks, ca, cb, sign)
    require(num <= target, 'bad counterexample score')
    return 'attained', masks, num, used

