"""Display an audited AMOS22 organ in axial and coronal CT views with matched enlargements."""

import argparse
import json
from pathlib import Path
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.patheffects as path_effects
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
import nibabel as nib
import numpy as np

# In the reproducibility package this script is next to amos22.py.
if not Path(__file__).with_name("amos22.py").is_file():
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "analysis"))
from amos22 import INPUT_FOLDERS, ROLE_ORDER, SAMPLE_EDGE_TOLERANCE_MM, STRUCTURES, digest


LAYERS = (
    ("AMOS22 reference", "#ffda68", "--"),
    ("TotalSegmentator", "#43dfff", "-"),
    ("Swin UNETR Small", "#ff9a83", "-"),
)
VIEWS = (
    ("Axial", (0, 1), 2, ("L", "R", "P", "A")),
    ("Coronal", (0, 2), 1, ("L", "R", "I", "S")),
)
CT_WINDOW_HU = (-150, 250)
ARTWORK_DPI = 500


def audited_images(case, organ, inputs, predictions, outputs):
    flow = outputs / "amos22_flow.json"
    receipt_path = outputs / "amos22_merge_receipt.json"
    receipt = json.loads(receipt_path.read_bytes())
    if receipt["outputs_sha256"][flow.name] != digest(flow):
        raise ValueError("Merged AMOS22 flow does not match its receipt.")
    direct = json.loads((outputs / "amos22_direct_check.json").read_bytes())
    identity = direct["identity"]
    if (direct["status"] != "pass"
            or identity["lock_sha256"] != receipt["identity"]["lock_sha256"]
            or identity["merge_receipt_sha256"] != digest(receipt_path)
            or identity["merged_outputs_sha256"] != receipt["outputs_sha256"]):
        raise ValueError("The independent AMOS22 verification does not certify this merge.")
    matches = [row for row in json.loads(flow.read_bytes()) if row["case"] == case]
    if len(matches) != 1:
        raise ValueError(f"Expected one entry for {case} in the merged AMOS22 flow.")
    row = matches[0]
    if row["status"] != "geometry_qualified" or row["organs"][organ]["scored"] is not True:
        raise ValueError(f"Expected a geometry-qualified scored organ for {case}, {organ}.")

    images = {}
    for role in ROLE_ORDER:
        record = row["files"][role]
        if role in ("image", "label"):
            expected = f"amos22/{INPUT_FOLDERS[row['split'], role]}/{case}.nii.gz"
            path = inputs / expected
        else:
            expected = f"{role}/{case}.nii.gz"
            path = predictions / expected
        if (record["status"] != "valid" or record["path"] != expected
                or path.stat().st_size != record["bytes"] or digest(path) != record["sha256"]):
            raise ValueError(f"File does not match the merged audit for {case}, {role}.")
        images[role] = nib.load(path)
    return images


def centroid_voxel(reference, affine):
    foreground = np.argwhere(reference)
    if len(foreground) == 0:
        raise ValueError("The selected reference organ is empty.")
    world_delta = (foreground - foreground.mean(axis=0)) @ affine[:3, :3].T
    distance_squared = np.einsum("ij,ij->i", world_delta, world_delta)
    return foreground[np.argmin(distance_squared)]


def display_sample(values, native_from_ct, voxel_spacing, code, shape, axes, fixed_axis, fixed_index):
    """Read binary cell membership at native CT display pixel centres."""
    x, y = np.meshgrid(np.arange(shape[axes[0]]), np.arange(shape[axes[1]]))
    native = (
        native_from_ct[:3, axes[0], None, None] * x
        + native_from_ct[:3, axes[1], None, None] * y
        + native_from_ct[:3, fixed_axis, None, None] * fixed_index
        + native_from_ct[:3, 3, None, None]
    )
    tolerance_vox = SAMPLE_EDGE_TOLERANCE_MM / voxel_spacing
    indices = np.floor(native + 0.5 + tolerance_vox[:, None, None]).astype(np.intp)
    in_bounds = np.all((indices >= 0) & (indices < np.asarray(values.shape)[:, None, None]), axis=0)
    sampled = np.zeros(x.shape, dtype=bool)
    sampled[in_bounds] = values[tuple(indices[:, in_bounds])] == code
    return sampled


def draw_outline(ax, mask, spacing, layer, linewidth):
    if mask.any():
        _, color, linestyle = layer
        size_y, size_x = mask.shape
        x = np.arange(-1, size_x + 1) * spacing[0]
        y = np.arange(-1, size_y + 1) * spacing[1]
        contour = ax.contour(
            x, y, np.pad(mask, 1), levels=[0.5], colors=[color],
            linestyles=[linestyle], linewidths=[linewidth],
        )
        contour.set_path_effects([
            path_effects.Stroke(linewidth=linewidth + 0.65, foreground="#151515"),
            path_effects.Normal(),
        ])


def draw_figure(images, organ, target, png=None):
    source_ct, source_ref = images["image"], images["label"]
    if (source_ct.shape != source_ref.shape
            or not np.allclose(source_ct.affine, source_ref.affine, atol=1e-4, rtol=0)):
        raise ValueError("The original CT and AMOS22 label must share one lattice.")
    ct = nib.as_closest_canonical(source_ct)
    codes = STRUCTURES[organ]
    reference = np.asanyarray(nib.as_closest_canonical(source_ref).dataobj) == codes[0]
    centre = centroid_voxel(reference, ct.affine)
    spacing = nib.affines.voxel_sizes(ct.affine)
    ct_values = np.asanyarray(ct.dataobj)
    ref_orientation = nib.orientations.io_orientation(source_ref.affine)
    candidates = []
    for role, code in zip(("totalseg", "swin"), codes[1:], strict=True):
        image = images[role]
        # Preserve native voxels while matching the scorer's reference-oriented edge ties.
        transform = nib.orientations.ornt_transform(
            nib.orientations.io_orientation(image.affine), ref_orientation
        )
        aligned = image.as_reoriented(transform)
        candidates.append((
            np.asanyarray(aligned.dataobj), np.linalg.solve(aligned.affine, ct.affine),
            nib.affines.voxel_sizes(aligned.affine), code,
        ))

    with plt.rc_context({"font.family": "DejaVu Sans", "pdf.fonttype": 42}):
        fig, panels = plt.subplots(2, 3, figsize=(7.6, 4.7), layout="constrained")
        try:
            for panel_row, (view, axes, fixed_axis, directions) in zip(panels, VIEWS, strict=True):
                index = centre[fixed_axis]
                ct_slice = np.take(ct_values, index, axis=fixed_axis).T
                ref_slice = np.take(reference, index, axis=fixed_axis).T
                samples = [
                    display_sample(*candidate, ct.shape, axes, fixed_axis, index)
                    for candidate in candidates
                ]
                sx, sy = spacing[list(axes)]
                height, width = ct_slice.shape
                extent = (-0.5 * sx, (width - 0.5) * sx, -0.5 * sy, (height - 0.5) * sy)
                # Both model panels use the same fixed 50-mm square about the reference landmark.
                cx, cy = centre[list(axes)] * spacing[list(axes)]
                half_width = 25.0
                for column, ax in enumerate(panel_row):
                    ax.imshow(ct_slice, cmap="gray", origin="lower", extent=extent,
                              interpolation="nearest", vmin=CT_WINDOW_HU[0], vmax=CT_WINDOW_HU[1])
                    if column:
                        draw_outline(ax, samples[column - 1], (sx, sy), LAYERS[column], 1.05)
                    draw_outline(ax, ref_slice, (sx, sy), LAYERS[0], 0.9)
                    ax.set_xlim(extent[:2])
                    ax.set_ylim(extent[2:])
                    if column == 0:
                        ax.add_patch(Rectangle((cx-half_width, cy-half_width), 2*half_width, 2*half_width,
                                               fill=False, edgecolor="white", linewidth=0.9))
                    else:
                        ax.set_xlim(cx-half_width, cx+half_width)
                        ax.set_ylim(cy-half_width, cy+half_width)
                        bar_x, bar_y = cx-22, cy-21
                        ax.plot([bar_x, bar_x+10], [bar_y, bar_y], color="white", lw=1.6)
                        ax.text(bar_x, bar_y+1.2, "10 mm", fontsize=6.5, color="white")
                    ax.set_xticks([])
                    ax.set_yticks([])
                    for spine in ax.spines.values():
                        spine.set_visible(False)
                    if column == 0:
                        ax.set_ylabel(view, fontsize=8)
                        for direction, pos in zip(
                            directions, ((0.04, 0.50), (0.96, 0.50), (0.50, 0.04), (0.50, 0.96)),
                            strict=True,
                        ):
                            ax.text(*pos, direction, transform=ax.transAxes, ha="center", va="center",
                                    size=7, color="white", weight="bold", bbox={"facecolor": "black",
                                                                               "edgecolor": "none",
                                                                               "pad": 1})
            for ax, (name, _, _) in zip(panels[0], LAYERS, strict=True):
                ax.set_title("Reference location" if name == LAYERS[0][0] else name, fontsize=9, pad=4)
            handles = [
                Line2D([], [], color=color, linestyle=style, linewidth=1.3, label=name,
                       path_effects=[path_effects.Stroke(linewidth=2.1, foreground="#363636"),
                                     path_effects.Normal()])
                for name, color, style in LAYERS
            ]
            fig.legend(handles=handles, loc="outside lower center", ncols=3, fontsize=7, frameon=False)
            target.parent.mkdir(parents=True, exist_ok=True)
            fig.savefig(target, dpi=ARTWORK_DPI, metadata={"CreationDate": None, "ModDate": None})
            if png is not None:
                png.parent.mkdir(parents=True, exist_ok=True)
                fig.savefig(png, dpi=ARTWORK_DPI, facecolor="white")
        finally:
            plt.close(fig)
    return centre, nib.affines.apply_affine(ct.affine, centre)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", required=True)
    parser.add_argument("--organ", choices=STRUCTURES, required=True)
    parser.add_argument("--inputs", type=Path, required=True, help="Root containing amos22/")
    parser.add_argument("--predictions", type=Path, required=True, help="Root containing totalseg/ and swin/")
    parser.add_argument("--outputs", type=Path, required=True,
                        help="Folder containing merged AMOS22 flow, receipt, and direct verification")
    parser.add_argument("--target", type=Path, required=True, help="Output figure PDF")
    parser.add_argument("--png", type=Path, help="Optional PNG preview")
    args = parser.parse_args()
    if args.target.suffix.lower() != ".pdf" or (args.png is not None and args.png.suffix.lower() != ".png"):
        parser.error("Use a .pdf target and, if requested, a .png preview.")
    images = audited_images(args.case, args.organ, args.inputs, args.predictions, args.outputs)
    centre, world = draw_figure(images, args.organ, args.target, args.png)
    print(f"{args.case}, {args.organ}: RAS voxel {centre.tolist()} at {world.tolist()} mm")


if __name__ == "__main__":
    main()
