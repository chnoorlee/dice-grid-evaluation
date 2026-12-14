"""Intersect each pair of cell relations on shared counts before searching."""
import consistency
import costsearch
from lattice import Support


class Refined:
    def __init__(self, grid):
        self.grid = grid

    def __getattr__(self, name):
        return getattr(self.grid, name)

    def solve(self, vector):
        support = self.grid.solve(vector)
        return Support(vector, consistency.refine(self.grid, support))


def test_feasible(grid, archive, sign, budget, opposite=False, *, seed=0):
    return costsearch.test_feasible(Refined(grid), archive, sign, budget, opposite, seed=seed)

