"""Render coronal and axial MSD Task01 tumour masks for one case."""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np

from brats import CANDIDATE_CODES, LABELS


def _slice(data, axis, index):
    """Return a two-dimensional slice with the remaining axes in display order."""
    plane = np.take(data, index, axis=axis)
    return np.moveaxis(plane, 0, 0).T


def make_figure(case, inputs, predictions, target):
    """Draw reference, HD-GLIO, and nnU-Net whole-tumour and enhancing-tumour masks."""
    image = nib.load(inputs / "imagesTr" / f"{case}.nii.gz")
    reference = nib.load(inputs / "labelsTr" / f"{case}.nii.gz")
    raw = np.asanyarray(image.dataobj).astype(np.float32)
    ref = np.asanyarray(reference.dataobj).astype(int)
    if not np.allclose(image.affine, reference.affine, atol=1e-4, rtol=0):
        raise ValueError("Image and reference geometries disagree.")
    spacing = np.asarray(reference.header.get_zooms()[:3], dtype=float)
    reference_whole = np.isin(ref, LABELS["whole tumor"])
    t1c = raw[..., 2]
    low, high = np.percentile(t1c[reference_whole], [1, 99])
    t1c = np.where(reference_whole, np.clip(t1c - low, 0, high - low), 0)

    masks = [("Reference", reference_whole, np.isin(ref, LABELS["enhancing tumor"]))]
    for name, title in (("hdglio", "HD-GLIO"), ("nnunet", "nnU-Net")):
        prediction = nib.load(predictions / name / f"{case}.nii.gz")
        if prediction.shape != reference.shape or not np.allclose(
            prediction.affine, reference.affine, atol=1e-4, rtol=0
        ):
            raise ValueError(f"{title} and reference geometries disagree.")
        values = np.asanyarray(prediction.dataobj).astype(int)
        whole = np.isin(values, CANDIDATE_CODES["whole tumor"][name])
        enhancing = np.isin(values, CANDIDATE_CODES["enhancing tumor"][name])
        masks.append((title, whole, enhancing))

    coordinates = np.argwhere(reference_whole)
    lower = np.maximum(coordinates.min(axis=0) - 8, 0)
    upper = np.minimum(coordinates.max(axis=0) + 9, ref.shape)
    t1c = t1c[tuple(slice(a, b) for a, b in zip(lower, upper, strict=True))]
    masks = [(title, whole[tuple(slice(a, b) for a, b in zip(lower, upper, strict=True))],
              enhancing[tuple(slice(a, b) for a, b in zip(lower, upper, strict=True))])
             for title, whole, enhancing in masks]
    centre = np.round(np.mean(np.argwhere(masks[0][1]), axis=0)).astype(int)
    views = ((1, "Coronal"), (2, "Axial"))
    fig, panels = plt.subplots(2, 3, figsize=(7.15, 5.1), layout="constrained")
    for row, (axis, view) in enumerate(views):
        index = int(np.clip(centre[axis], 0, t1c.shape[axis] - 1))
        image_plane = _slice(t1c, axis, index)
        other = [i for i in range(3) if i != axis]
        extent = (0, t1c.shape[other[0]] * spacing[other[0]], 0, t1c.shape[other[1]] * spacing[other[1]])
        for col, (title, whole, enhancing) in enumerate(masks):
            ax = panels[row, col]
            ax.imshow(image_plane, cmap="gray", extent=extent, origin="lower", vmin=0, vmax=high - low)
            whole_plane = _slice(whole.astype(float), axis, index)
            ax.imshow(np.ma.masked_where(whole_plane < 0.5, whole_plane), cmap=matplotlib.colors.ListedColormap(["#43c2b1"]),
                      extent=extent, origin="lower", interpolation="nearest", alpha=0.45)
            if enhancing.any():
                ax.contour(_slice(enhancing.astype(float), axis, index), levels=[0.5], colors=["#fff3c8"],
                           linewidths=0.5, extent=extent, origin="lower")
            ax.set_xticks([])
            ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_visible(False)
        panels[row, 0].set_ylabel(view, fontsize=10)
    for ax, (title, _, _) in zip(panels[0], masks, strict=True):
        ax.set_title(title, fontsize=10)
    fig.savefig(target, dpi=500)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", required=True)
    parser.add_argument("--inputs", required=True, type=Path)
    parser.add_argument("--predictions", required=True, type=Path)
    parser.add_argument("--target", required=True, type=Path)
    args = parser.parse_args()
    make_figure(args.case, args.inputs, args.predictions, args.target)


if __name__ == "__main__":
    main()
