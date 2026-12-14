"""Research utility for three-way comparisons of two binary masks against a reference.
The second mask must share the reference grid. See PROTOCOL.md for scope.
"""

import argparse
import json
from pathlib import Path
import sys
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent / "geometry"))
from score import classification, midpoint
from polyhedron import clipped_dice

METHODS = ("clip", "mid4", "hybrid")
LIMIT = 0.010 + 1e-9


def compare(ref, n, a, w, b, method):
    """Return A minus B and the clipping fallback indicator for prevalidated inputs."""
    if method not in METHODS:
        raise ValueError(method)
    base = clipped_dice(b, n, ref, n)
    if method == "clip" or (a.shape == ref.shape and np.array_equal(w, n)):
        return clipped_dice(a, w, ref, n) - base, False
    estimate = midpoint(ref, n, a, w, 4) - base
    if method == "hybrid" and abs(estimate) <= LIMIT:
        return clipped_dice(a, w, ref, n) - base, True
    return estimate, False


def load_mask(path):
    import nibabel as nib
    from itertools import product

    image = nib.load(str(path))
    if len(image.shape) != 3 or image.header.get_xyzt_units()[0] != "mm":
        raise ValueError("Use a 3D NIfTI image with explicit mm units")
    q, s = image.get_qform(coded=True)[0], image.get_sform(coded=True)[0]
    if q is None and s is None:
        raise ValueError("Missing coordinate frame")
    if q is not None and s is not None:
        corners = np.array(list(product(*[(-0.5, d - 0.5) for d in image.shape])))
        dist = np.linalg.norm(nib.affines.apply_affine(q - s, corners), axis=1)
        if not np.isfinite(dist).all() or dist.max() > 0.005:
            raise ValueError("Inconsistent qform and sform")
    aff = image.affine
    if not np.isfinite(aff).all() or abs(np.linalg.det(aff[:3, :3])) < 1e-10:
        raise ValueError("Invalid affine")
    arr = image.get_fdata()
    if not np.isin(arr, [0, 1]).all():
        raise ValueError("Use 0/1 binary masks")
    return np.ascontiguousarray(arr, dtype=bool), aff


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("reference", "first", "second"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--method", choices=METHODS, default="clip")
    args = parser.parse_args()
    ref, n = load_mask(args.reference)
    a, w = load_mask(args.first)
    b, g = load_mask(args.second)
    if ref.shape != b.shape or not np.array_equal(g, n):
        raise ValueError("Second mask must be on the identical reference lattice")
    gap, fallback = compare(ref, n, a, w, b, args.method)
    exact = args.method == "clip" or fallback or (a.shape == ref.shape and np.array_equal(w, n))
    print(
        json.dumps(
            dict(
                margin_A_minus_B=gap,
                decision={1: "A", 0: "band", -1: "B"}[classification(gap)],
                method=args.method,
                fallback=bool(fallback),
                calculation=(
                    "native cell intersection" if exact else "midpoint estimate, uncertified"
                ),
            )
        )
    )


if __name__ == "__main__":
    main()
