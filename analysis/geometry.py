"""Overlap of binary masks reconstructed as axis-aligned rectangular cells."""

from dataclasses import dataclass
from operator import index
from typing import Sequence

import numpy as np
from scipy.sparse import csr_matrix


_FRACTION_TOLERANCE = 1e-10


def _lattice(
    origin: Sequence[float], spacing: Sequence[float], shape: Sequence[int]
) -> tuple[tuple[float, ...], tuple[float, ...], tuple[int, ...]]:
    origin = tuple(float(value) for value in origin)
    spacing = tuple(float(value) for value in spacing)
    shape = tuple(index(value) for value in shape)
    if len(shape) not in (2, 3) or len(origin) != len(shape) or len(spacing) != len(shape):
        raise ValueError("Origin, spacing and array shape must agree in 2-D or 3-D.")
    if not np.isfinite(origin).all() or not np.isfinite(spacing).all():
        raise ValueError("Origin and spacing must be finite.")
    if min(spacing) <= 0 or min(shape) <= 0:
        raise ValueError("Spacing and array dimensions must be positive.")
    return origin, spacing, shape


@dataclass(frozen=True, eq=False)
class Grid:
    """Mask geometry in array-axis order with ``origin`` at its lower corner.

    Each cell is lower-closed and upper-open. Values outside the grid are
    background. The wrapped array should remain unmodified during evaluation.
    """

    mask: np.ndarray
    origin: tuple[float, ...]
    spacing: tuple[float, ...]

    def __post_init__(self) -> None:
        mask = np.asarray(self.mask)
        origin, spacing, _ = _lattice(self.origin, self.spacing, mask.shape)
        if mask.dtype != np.bool_ and not np.all((mask == 0) | (mask == 1)):
            raise ValueError("A mask must contain only binary values.")
        object.__setattr__(self, "mask", mask.astype(bool, copy=False))
        object.__setattr__(self, "origin", origin)
        object.__setattr__(self, "spacing", spacing)

    @property
    def shape(self) -> tuple[int, ...]:
        return self.mask.shape


def _edges(origin: float, spacing: float, size: int) -> np.ndarray:
    coordinates = origin + spacing * np.arange(size + 1, dtype=np.float64)
    if not np.isfinite(coordinates).all() or not np.all(np.diff(coordinates) > 0):
        raise ValueError("Grid edges must be finite and distinct in float64.")
    return coordinates


def _axis_weights(
    source_edges: np.ndarray, target_edges: np.ndarray, target_spacing: float
) -> csr_matrix:
    """Return overlap lengths divided by target cell length along one axis."""
    source_size = len(source_edges) - 1
    target_size = len(target_edges) - 1
    rows, columns, weights = [], [], []
    source_index = target_index = 0
    while source_index < source_size and target_index < target_size:
        source_right = source_edges[source_index + 1]
        target_right = target_edges[target_index + 1]
        left = max(source_edges[source_index], target_edges[target_index])
        overlap = min(source_right, target_right) - left
        if overlap > 0:
            rows.append(target_index)
            columns.append(source_index)
            weights.append(overlap / target_spacing)
        if source_right <= target_right:
            source_index += 1
        if target_right <= source_right:
            target_index += 1
    return csr_matrix((weights, (rows, columns)), shape=(target_size, source_size))


def _project_axis(values: np.ndarray, axis: int, weights: csr_matrix) -> np.ndarray:
    moved = np.moveaxis(values, axis, 0)
    projected = weights @ moved.reshape(moved.shape[0], -1)
    return np.moveaxis(projected.reshape((weights.shape[0], *moved.shape[1:])), 0, axis)


def occupancy(
    grid: Grid, origin: Sequence[float], spacing: Sequence[float], shape: Sequence[int]
) -> np.ndarray:
    """Return the physical foreground fraction of each comparison cell.

    The source and target use a shared axis orientation and length unit.
    Include all foreground in a shared comparison lattice if using ``bounds``
    to score whole masks. A smaller field measures only the foreground inside it.
    """
    origin, spacing, shape = _lattice(origin, spacing, shape)
    if len(shape) != grid.mask.ndim:
        raise ValueError("Source and comparison grids must have the same dimension.")
    if (origin, spacing, shape) == (grid.origin, grid.spacing, grid.shape):
        return grid.mask.astype(np.float64)

    result = grid.mask
    # Shrink axes first to limit the size of intermediate arrays.
    axis_order = sorted(range(len(shape)), key=lambda axis: shape[axis] / grid.shape[axis])
    for axis in axis_order:
        if (origin[axis], spacing[axis], shape[axis]) == (
            grid.origin[axis], grid.spacing[axis], grid.shape[axis]
        ):
            continue
        source_edges = _edges(grid.origin[axis], grid.spacing[axis], grid.shape[axis])
        target_edges = _edges(origin[axis], spacing[axis], shape[axis])
        weights = _axis_weights(source_edges, target_edges, spacing[axis])
        if weights.nnz == 0:
            return np.zeros(shape, dtype=np.float64)
        result = _project_axis(result, axis, weights)
    return np.clip(result, 0.0, 1.0, out=result)


@dataclass(frozen=True, eq=False)
class CellIntersection:
    """Intersection of regular grids on their common rectilinear refinement."""

    mask: np.ndarray
    edges: tuple[np.ndarray, ...]

    def occupancy(self, origin, spacing, shape) -> np.ndarray:
        origin, spacing, shape = _lattice(origin, spacing, shape)
        if len(shape) != self.mask.ndim:
            raise ValueError("Intersection and comparison grids must have the same dimension.")
        if not self.edges:
            return np.zeros(shape, dtype=np.float64)
        values = self.mask
        for axis in sorted(range(len(shape)), key=lambda i: shape[i] / self.mask.shape[i]):
            target = _edges(origin[axis], spacing[axis], shape[axis])
            weights = _axis_weights(self.edges[axis], target, spacing[axis])
            values = _project_axis(values, axis, weights)
        return np.clip(values, 0.0, 1.0, out=values)

    @property
    def mass(self) -> float:
        if not self.edges:
            return 0.0
        starts = tuple(axis[0] for axis in self.edges)
        widths = tuple(axis[-1] - axis[0] for axis in self.edges)
        whole = self.occupancy(starts, widths, (1,) * len(widths))
        return float(whole.item() * np.prod(widths))


def intersect_cells(a: Grid, b: Grid) -> CellIntersection:
    """Voxelize the physical intersection on the union of the two sets of edges."""
    if a.mask.ndim != b.mask.ndim:
        raise ValueError("Both masks must have the same dimension.")
    refinement, a_indices, b_indices = [], [], []
    for axis in range(a.mask.ndim):
        ae = _edges(a.origin[axis], a.spacing[axis], a.shape[axis])
        be = _edges(b.origin[axis], b.spacing[axis], b.shape[axis])
        lo, hi = max(ae[0], be[0]), min(ae[-1], be[-1])
        if lo >= hi:
            return CellIntersection(np.empty((0,) * a.mask.ndim, dtype=bool), ())
        edges = np.union1d(ae[(ae >= lo) & (ae <= hi)], be[(be >= lo) & (be <= hi)])
        refinement.append(edges)
        a_indices.append(np.searchsorted(ae, edges[:-1], side="right") - 1)
        b_indices.append(np.searchsorted(be, edges[:-1], side="right") - 1)
    mask = a.mask[np.ix_(*a_indices)]
    mask &= b.mask[np.ix_(*b_indices)]
    return CellIntersection(mask, tuple(refinement))


def exact_dice(a: Grid, b: Grid) -> float:
    """Compute physical Dice of the two cell unions, up to float64 roundoff."""
    if a.mask.ndim != b.mask.ndim:
        raise ValueError("Both masks must have the same dimension.")
    if (a.origin, a.spacing, a.shape) == (b.origin, b.spacing, b.shape):
        return center_dice(a.mask, b.mask)

    a_count = np.count_nonzero(a.mask)
    b_count = np.count_nonzero(b.mask)
    if a_count == b_count == 0:
        return 1.0
    if a_count == 0 or b_count == 0:
        return 0.0

    if a.mask.size > b.mask.size:
        a, b = b, a
        a_count, b_count = b_count, a_count
    a_cell_volume = np.prod(a.spacing)
    b_cell_volume = np.prod(b.spacing)
    b_in_a = occupancy(b, a.origin, a.spacing, a.shape)
    intersection = a_cell_volume * np.sum(b_in_a, where=a.mask)
    total_volume = a_cell_volume * a_count + b_cell_volume * b_count
    return float(np.clip(2.0 * intersection / total_volume, 0.0, 1.0))


def sample(
    grid: Grid, origin: Sequence[float], spacing: Sequence[float], shape: Sequence[int],
    *, edge_tolerance_mm: float = 0.0,
) -> np.ndarray:
    """Sample target centers, assigning an edge tie to the upper source cell."""
    origin, spacing, shape = _lattice(origin, spacing, shape)
    if len(shape) != grid.mask.ndim:
        raise ValueError("Source and comparison grids must have the same dimension.")
    if not np.isfinite(edge_tolerance_mm) or edge_tolerance_mm < 0:
        raise ValueError("The source edge tolerance must be finite and nonnegative.")

    indices, valid = [], []
    for axis, size in enumerate(shape):
        source_edges = _edges(grid.origin[axis], grid.spacing[axis], grid.shape[axis])
        target_edges = _edges(origin[axis], spacing[axis], size)
        target_centers = target_edges[:-1] + np.diff(target_edges) / 2.0
        selected = np.searchsorted(source_edges, target_centers, side="right") - 1
        if edge_tolerance_mm:
            # A center just below an edge may be a floating-point representation of a tie.
            upper_edge = np.minimum(selected + 1, grid.shape[axis])
            on_edge = np.abs(source_edges[upper_edge] - target_centers) <= edge_tolerance_mm
            selected[on_edge] = upper_edge[on_edge]
        valid.append((selected >= 0) & (selected < grid.shape[axis]))
        indices.append(np.clip(selected, 0, grid.shape[axis] - 1))

    labels = grid.mask[np.ix_(*indices)]
    for axis, axis_valid in enumerate(valid):
        axis_shape = [1] * len(shape)
        axis_shape[axis] = shape[axis]
        labels &= axis_valid.reshape(axis_shape)
    return labels


def _fraction_arrays(*occupancies: np.ndarray) -> tuple[np.ndarray, ...]:
    arrays = tuple(np.asarray(occ, dtype=np.float64) for occ in occupancies)
    if arrays[0].size == 0 or any(array.shape != arrays[0].shape for array in arrays):
        raise ValueError("Fraction arrays must have the same nonempty comparison shape.")
    normalized = []
    for array in arrays:
        if not np.isfinite(array).all():
            raise ValueError("Occupancy fractions must be finite and lie in [0, 1].")
        minimum, maximum = array.min(), array.max()
        if minimum < -_FRACTION_TOLERANCE or maximum > 1.0 + _FRACTION_TOLERANCE:
            raise ValueError("Occupancy fractions must be finite and lie in [0, 1].")
        if minimum < 0.0 or maximum > 1.0:
            array = np.clip(array, 0.0, 1.0)
        normalized.append(array)
    return tuple(normalized)


def bounds(occ_a: np.ndarray, occ_b: np.ndarray) -> tuple[float, float]:
    """Sharp Dice bounds from exact fractions on the same equal-volume lattice."""
    a, b = _fraction_arrays(occ_a, occ_b)
    total = a.sum() + b.sum()
    if total == 0.0:
        return 1.0, 1.0
    low = 2.0 * np.maximum(a + b - 1.0, 0.0).sum() / total
    high = 2.0 * np.minimum(a, b).sum() / total
    return float(low), float(high)


def margin_bounds(
    occ_ref: np.ndarray, occ_a: np.ndarray, occ_b: np.ndarray, occ_joint: np.ndarray
) -> tuple[float, float]:
    """Sharp bounds for Dice(A,R) minus Dice(B,R) given joint candidate fractions.

    ``occ_joint`` is the fraction simultaneously occupied by A and B. All four
    arrays must use the same equal-volume grid covering the full foreground.
    Tiny arithmetic inconsistencies in the joint fractions are clipped to
    their feasible per-cell ranges.
    """
    ref, a, b, joint = _fraction_arrays(occ_ref, occ_a, occ_b, occ_joint)
    min_joint = np.maximum(a + b - 1.0, 0.0)
    max_joint = np.minimum(a, b)
    if np.any(joint < min_joint - _FRACTION_TOLERANCE) or np.any(
        joint > max_joint + _FRACTION_TOLERANCE
    ):
        raise ValueError("Joint fractions are inconsistent with the candidate fractions.")
    joint = np.clip(joint, min_joint, max_joint)

    ref_mass, a_mass, b_mass = ref.sum(), a.sum(), b.sum()
    if ref_mass == 0.0:
        margin = float(a_mass == 0.0) - float(b_mass == 0.0)
        return margin, margin

    a_weight = 2.0 / (ref_mass + a_mass)
    b_weight = 2.0 / (ref_mass + b_mass)
    strata = [
        (0.0, np.maximum(1.0 - (a + b - joint), 0.0)),
        (a_weight, a - joint),
        (-b_weight, b - joint),
        (a_weight - b_weight, joint),
    ]
    strata.sort(key=lambda stratum: stratum[0])

    def fill(ordered_strata: Sequence[tuple[float, np.ndarray]]) -> float:
        remaining = ref.copy()
        margin = 0.0
        for weight, capacity in ordered_strata:
            assigned = np.minimum(remaining, capacity)
            remaining -= assigned
            margin += weight * assigned.sum()
        return float(margin)

    return fill(strata), fill(strata[::-1])


def center_dice(a: np.ndarray, b: np.ndarray) -> float:
    """Binary Dice for two masks sampled on a single equal-volume lattice."""
    a = np.asarray(a, dtype=bool)
    b = np.asarray(b, dtype=bool)
    if a.shape != b.shape:
        raise ValueError("Masks must have the same comparison shape.")
    total = np.count_nonzero(a) + np.count_nonzero(b)
    if total == 0:
        return 1.0
    return float(2 * np.count_nonzero(a & b) / total)
