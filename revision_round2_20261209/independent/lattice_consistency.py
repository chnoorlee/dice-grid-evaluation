"""Check whether released reference centers admit a label map on the FastSurfer grid."""

import csv
from pathlib import Path
import tempfile

import nibabel as nib
import numpy as np
from numba import njit

from check import CASES, DKT_LEFT, OUT, fetch_inputs


@njit
def counts(ref, transform, shape):
    visits = np.zeros(shape, dtype=np.int32)
    positive = np.zeros(shape, dtype=np.int32)
    outside_positive = 0
    for i in range(ref.shape[0]):
        for j in range(ref.shape[1]):
            for k in range(ref.shape[2]):
                u = int(np.floor(transform[0, 0]*i + transform[0, 1]*j + transform[0, 2]*k + transform[0, 3] + .5))
                v = int(np.floor(transform[1, 0]*i + transform[1, 1]*j + transform[1, 2]*k + transform[1, 3] + .5))
                w = int(np.floor(transform[2, 0]*i + transform[2, 1]*j + transform[2, 2]*k + transform[2, 3] + .5))
                if 0 <= u < shape[0] and 0 <= v < shape[1] and 0 <= w < shape[2]:
                    visits[u, v, w] += 1
                    positive[u, v, w] += ref[i, j, k]
                elif ref[i, j, k]:
                    outside_positive += 1
    return visits, positive, outside_positive


def main():
    rows = []
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        fetch_inputs(folder)
        for case in CASES:
            ref_im = nib.load(folder / f"{case}-label.nii.gz")
            ref = np.asarray(ref_im.dataobj)
            pred_im = nib.load(folder / f"{case}-fastsurfer-vinn.nii.gz")
            dest_to_source = np.linalg.solve(pred_im.affine, ref_im.affine)
            for side, offset in (("left", 0), ("right", 1000)):
                mask = np.ascontiguousarray(np.isin(ref, np.array(DKT_LEFT) + offset))
                for shift in ((0, 0, 0), (.5, 0, 0), (0, .5, 0), (0, 0, .5), (.5, .5, .5)):
                    matrix = dest_to_source.copy()
                    # Half-cell positive and negative offsets describe the same shifted lattice.
                    matrix[:3, 3] += shift
                    n, p, outside = counts(mask, matrix, pred_im.shape)
                    mixed = (p > 0) & (p < n)
                    rows.append(dict(case=case, hemisphere=side, shift_candidate_index=str(shift),
                                     mapped_to_multiply_sampled_cells_fg=int(p[n > 1].sum()),
                                     foreground_centers=int(mask.sum()), conflicting_cells=int(mixed.sum()),
                                     unavoidable_mismatches=int(np.minimum(p[mixed], (n[mixed] - p[mixed])).sum())
                                     + outside, foreground_out_of_bounds=outside))
    with (OUT / "lattice_consistency.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
