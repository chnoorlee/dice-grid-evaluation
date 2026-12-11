"""Render a two-plane DKT cortical audit from the Mindboggle external evaluation."""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np

from evaluate import crop
from geometry import sample
from mindboggle import LEFT_CODES, RIGHT_CODES
from ultracortex import align_lattice, reference_frame


def make_figure(case, inputs, predictions, target):
    ref_path = next(inputs.glob(f"*_volumes/{case}/labels.DKT31.manual.nii.gz"))
    raw_path = ref_path.with_name("t1weighted.nii.gz")
    ref = nib.load(ref_path)
    raw = nib.load(raw_path)
    if ref.shape != raw.shape or not np.allclose(ref.affine, raw.affine, atol=1e-4, rtol=0):
        raise ValueError("The visual source and annotation must share the published native geometry.")
    basis, edge = reference_frame(ref)
    values, _, spacing, _ = align_lattice(ref, basis, edge)
    intensity = np.asanyarray(raw.dataobj)
    positive = intensity[(values > 0) & np.isfinite(intensity)]
    low, high = np.percentile(positive, [1, 99])
    intensity_max = high - low
    masks = [crop(np.isin(values, (*LEFT_CODES, *RIGHT_CODES)), spacing)]
    for name in ("synthseg-v1", "fastsurfer-vinn"):
        img = nib.load(predictions / name / f"{case}.nii.gz")
        data, origin, step, _ = align_lattice(img, basis, edge)
        masks.append(crop(np.isin(data, (3, 42)), step, origin))
    axes_labels = nib.aff2axcodes(ref.affine)
    view_names = {"R": "Sagittal", "L": "Sagittal", "A": "Coronal", "P": "Coronal",
                  "S": "Axial", "I": "Axial"}
    fixed = (masks[0].origin + np.asarray(masks[0].shape) * spacing / 2) / spacing
    fig, panels = plt.subplots(2, 3, figsize=(7.15, 5.2), layout="constrained")
    for row, axis in enumerate((0, 1)):
        index = int(np.floor(fixed[axis]))
        shape = list(values.shape)
        shape[axis] = 1
        start = np.zeros(3)
        start[axis] = index * spacing[axis]
        image = np.take(intensity, index, axis=axis)
        anatomy = np.take(values, index, axis=axis)
        image = np.where(anatomy > 0, np.clip(image - low, 0, intensity_max), 0)
        sides = (spacing * np.asarray(values.shape))[[i for i in range(3) if i != axis]]
        extent = (0, sides[0], 0, sides[1])
        foregrounds = [np.squeeze(sample(mask, start, spacing, shape), axis=axis) for mask in masks]
        for col, foreground in enumerate(foregrounds):
            overlay = np.ma.masked_where(~foreground, foreground)
            ax = panels[row, col]
            ax.imshow(image.T, cmap="gray", extent=extent, origin="lower", vmin=0, vmax=intensity_max)
            ax.imshow(overlay.T, cmap=matplotlib.colors.ListedColormap(["#43c2b1"]),
                      extent=extent, origin="lower", interpolation="nearest", alpha=0.66)
            if col > 0:
                ax.contour(foregrounds[0].T, levels=[0.5], colors=["#fff3c8"],
                           linewidths=0.35, extent=extent, origin="lower")
            if col == 0:
                x, y = sides * 0.06
                ax.plot([x, x + 20], [y, y], c="#ffffff", linewidth=1)
                ax.text(x + 10, y + 3, "20 mm", color="#ffffff", fontsize=6, ha="center")
            ax.set_xticks([])
            ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_visible(False)
        panels[row, 0].set_ylabel(view_names[axes_labels[axis]], fontsize=10)
    for ax, title in zip(panels[0], ("Expert DKT31", "SynthSeg v1.0", "FastSurferVINN"), strict=True):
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
