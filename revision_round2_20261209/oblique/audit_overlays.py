"""Render physical-plane cortex overlays and audit stored Mindboggle geometry."""

import argparse
import json
import sys
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import nibabel as nib
import numba
import numpy as np
from scipy import ndimage
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[1]
sys.path.insert(0, str(PROJECT / "revision_20261209/oblique"))
from run_oblique import CASES, LEFT_CODES, MODELS, check_values, read_inputs, write_csv
from polyhedron import clipped_dice

RIGHT_CODES = tuple(i + 1000 for i in LEFT_CODES)
MODEL_NAMES = ("SynthSeg", "FastSurferVINN")
REF_COLOR = "#ffc857"
PRED_COLOR = "#45e1ff"
DISPLAY_MM = 0.25
LIA = np.array([[-1., 0., 0.], [0., 0., 1.], [0., -1., 0.]])


def corners(lo, hi):
    return np.array(list(product(*zip(lo, hi))), dtype=float)


def max_corner_error(left, right, shape):
    pts = corners(np.full(3, -.5), np.asarray(shape) - .5)
    return float(np.max(np.linalg.norm(nib.affines.apply_affine(left, pts) -
                                       nib.affines.apply_affine(right, pts), axis=1)))


def header_entry(case, role, image, rel_path, digest):
    q, qc = image.get_qform(coded=True)
    s, sc = image.get_sform(coded=True)
    return dict(case=case, role=role, path=rel_path, sha256=digest, shape=list(image.shape),
                units=image.header.get_xyzt_units()[0], orientation="".join(nib.aff2axcodes(image.affine)),
                sform_code=int(sc), qform_code=int(qc), affine=image.affine.tolist(),
                sform=s.tolist() if sc else None, qform=q.tolist() if qc else None,
                q_s_max_corner_mm=max_corner_error(q, s, image.shape) if qc and sc else None)


def raw_to_lia(t1, pred):
    # Strict FreeSurfer conformation fixes the world location at index shape/2.
    expected = np.eye(4)
    expected[:3, :3] = LIA
    expected[:3, 3] = nib.affines.apply_affine(t1.affine, np.array(t1.shape) / 2) - LIA @ np.full(3, 128.)
    if pred.shape != (256,) * 3:
        raise ValueError(f"Expected 256-cube output, observed {pred.shape}")
    return max_corner_error(expected, pred.affine, pred.shape)


def relative_rotation(affine):
    # Remove signed axis permutations by reorienting each voxel basis to RAS.
    orient = nib.orientations.io_orientation(affine)
    ras = affine[:3, :3] @ nib.orientations.inv_ornt_aff(orient, (1, 1, 1))[:3, :3]
    u, _, vt = np.linalg.svd(ras)
    proper = u @ vt
    if np.linalg.det(proper) <= 0:
        raise ValueError("A right-handed rotation was expected")
    return Rotation.from_matrix(proper)


def sample_at(image, affine, world, order):
    idx = nib.affines.apply_affine(np.linalg.inv(affine), world)
    return ndimage.map_coordinates(image, np.moveaxis(idx, -1, 0), order=order,
                                    mode="grid-constant", prefilter=False)


def hull_mask(binary):
    # Fade no intensities inside the 2D convex hull. Mask exterior anatomy.
    border = binary & ~ndimage.binary_erosion(binary)
    points = np.argwhere(border)
    hull = ConvexHull(points)
    grid = np.indices(binary.shape)
    inside = np.ones(binary.shape, dtype=bool)
    for a, b, c in hull.equations:
        inside &= (a * grid[0] + b * grid[1] + c <= 1e-6)
    return inside


def make_plane(plane, level, world_ref, images, t1data, ref_mask, model_masks):
    fixed = 2 if plane == "Axial" else 1
    vertical = 1 if fixed == 2 else 2
    near = world_ref[np.abs(world_ref[:, fixed] - level) < 2.]
    h = np.arange(np.floor(near[:, 0].min()) - 5., np.ceil(near[:, 0].max()) + 5., DISPLAY_MM)
    v = np.arange(np.floor(near[:, vertical].min()) - 5., np.ceil(near[:, vertical].max()) + 5., DISPLAY_MM)
    world = np.full((len(v), len(h), 3), level, dtype=float)
    world[:, :, 0] = h[None, :]
    world[:, :, vertical] = v[:, None]
    ref = sample_at(ref_mask, images[1].affine, world, 0)
    interior = hull_mask(ref)
    t1 = sample_at(t1data, images[0].affine, world, 1)
    preds = [sample_at(mask, img.affine, world, 0) for mask, img in zip(model_masks, images[2:])]
    return h, v, t1, interior, ref, preds


def draw_case(axes, case, images, t1data, ref_mask, model_masks):
    world_ref = nib.affines.apply_affine(images[1].affine, np.argwhere(ref_mask))
    centroid = world_ref.mean(axis=0)
    levels = np.rint(centroid).astype(int)
    planes = [make_plane(name, level, world_ref, images, t1data, ref_mask, model_masks)
              for name, level in (("Axial", levels[2]), ("Coronal", levels[1]))]
    values = np.concatenate([t1[inside] for _, _, t1, inside, _, _ in planes])
    vmin, vmax = np.percentile(values, (.5, 99.5))
    for p, (h, v, t1, inside, ref, preds) in enumerate(planes):
        shade = np.ma.masked_where(~inside, t1)
        gray = plt.get_cmap("gray").with_extremes(bad="#12171a")
        for m, pred in enumerate(preds):
            ax = axes[p * 2 + m]
            ax.set_facecolor("#12171a")
            ax.imshow(shade, origin="lower", cmap=gray, vmin=vmin, vmax=vmax,
                      extent=(h[0]-DISPLAY_MM/2, h[-1]+DISPLAY_MM/2,
                              v[0]-DISPLAY_MM/2, v[-1]+DISPLAY_MM/2), interpolation="nearest")
            ax.contour(h, v, pred.astype(np.uint8), [.5], colors=[PRED_COLOR], linewidths=.5,
                       antialiased=True)
            ax.contour(h, v, ref.astype(np.uint8), [.5], colors=[REF_COLOR], linewidths=.38,
                       linestyles=[(0, (1.6, 1.4))], antialiased=True)
            ax.set_aspect("equal", adjustable="datalim")
            ax.set_xticks([])
            ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_visible(False)
            if m == 0:
                # Left edge is anatomical left in both world-RAS plane views.
                ax.text(.025, .97, "L", transform=ax.transAxes, color="white", fontsize=6,
                        va="top", ha="left")
                label = f"z = {levels[2]} mm" if p == 0 else f"y = {levels[1]} mm"
                ax.text(.975, .035, label, transform=ax.transAxes, color="white", fontsize=5.8,
                        va="bottom", ha="right",
                        bbox=dict(facecolor="#12171a", alpha=.85, pad=.8, edgecolor="none"))
            if m == 1:
                x0, y0 = h[-1] - 23, v[0] + 5
                ax.plot([x0, x0+20], [y0, y0], color="white", lw=1.2, solid_capstyle="butt")
    axes[0].set_ylabel(case, fontsize=8.2, labelpad=5, fontweight="bold")
    return dict(case=case, display_spacing_mm=DISPLAY_MM, axial_z_mm=int(levels[2]),
                coronal_y_mm=int(levels[1]), intensity_low=float(vmin), intensity_high=float(vmax),
                extent_axial_mm=[planes[0][0][0], planes[0][0][-1], planes[0][1][0], planes[0][1][-1]],
                extent_coronal_mm=[planes[1][0][0], planes[1][0][-1], planes[1][1][0], planes[1][1][-1]])


@numba.njit(parallel=True)
def occupied_counts(coords, pred, offsets):
    hits = np.zeros(len(coords), dtype=np.int64)
    for p in numba.prange(len(coords)):
        # The caller verifies all subpoints lie inside the prediction field.
        center = coords[p]
        for offset in offsets:
            i = int(np.floor(center[0] + offset[0] + .5))
            j = int(np.floor(center[1] + offset[1] + .5))
            k = int(np.floor(center[2] + offset[2] + .5))
            hits[p] += int(pred[i, j, k])
    return hits


def control(case, side, model, ref_mask, pred, ref_aff, pred_aff):
    voxel_to_voxel = np.linalg.solve(pred_aff, ref_aff)
    pred_indices = np.argwhere(pred)
    edge = corners(pred_indices.min(0)-.5, pred_indices.max(0)+.5)
    bounds = nib.affines.apply_affine(np.linalg.inv(voxel_to_voxel), edge)
    if (bounds.min(0) <= -.5).any() or (bounds.max(0) >= np.array(ref_mask.shape)-.5).any():
        raise ValueError("The reference field crops the transformed foreground bounding box")
    sampled = ndimage.affine_transform(pred, voxel_to_voxel, output_shape=ref_mask.shape,
                                       order=0, mode="grid-constant", prefilter=False)
    sampled_indices = np.argwhere(sampled)
    coords = nib.affines.apply_affine(voxel_to_voxel, sampled_indices)
    max_delta = .5 * np.abs(voxel_to_voxel[:3, :3]).sum(axis=1)
    if (coords.min(0)-max_delta <= -.5).any() or (coords.max(0)+max_delta >= np.array(pred.shape)-.5).any():
        raise ValueError("Out-of-field subpoint would require zero extension")
    ref_volume = abs(np.linalg.det(ref_aff[:3, :3]))
    pred_volume = abs(np.linalg.det(pred_aff[:3, :3]))
    row = dict(case=case, hemisphere=side, model=model, control_center_dice=1.0,
               original_volume_mm3=len(pred_indices)*pred_volume,
               center_sampled_volume_mm3=len(sampled_indices)*ref_volume)
    for name, aff, idx in (("reference", ref_aff, np.argwhere(ref_mask)),
                           ("native", pred_aff, pred_indices), ("center", ref_aff, sampled_indices)):
        for component, val in zip("ras", nib.affines.apply_affine(aff, idx.mean(0))):
            row[f"{name}_centroid_{component}_mm"] = float(val)
    denominator = row["original_volume_mm3"] + row["center_sampled_volume_mm3"]
    for n in (8, 16):
        fractional = np.indices((n,n,n)).reshape(3,-1).T
        offsets = ((fractional+.5)/n-.5) @ voxel_to_voxel[:3,:3].T
        hits = occupied_counts(coords, np.ascontiguousarray(pred), np.ascontiguousarray(offsets))
        row[f"control_geometric_dice_midpoint_{n}"] = 2*int(hits.sum())*ref_volume/(n**3 * denominator)
    row["control_geometric_dice_clip"] = clipped_dice(sampled, ref_aff, pred, pred_aff)
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=HERE)
    parser.add_argument("--threads", type=int, default=6)
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    numba.set_num_threads(args.threads)
    plt.rcParams.update({"font.family":"DejaVu Sans", "pdf.fonttype":42})
    fig, axes = plt.subplots(3, 4, figsize=(7.25, 6.65))
    fig.subplots_adjust(left=.055, right=.998, bottom=.047, top=.920, hspace=.05, wspace=.024)
    headers, checks, slices, controls = [], [], [], []
    with TemporaryDirectory() as folder:
        base = Path(folder)
        hashes = read_inputs(PROJECT, base)
        for r, case in enumerate(CASES):
            raw = f"Extra-18_volumes/{case}"
            paths = [f"{raw}/t1weighted.nii.gz", f"{raw}/labels.DKT31.manual.nii.gz",
                     *(f"{model}/{case}.nii.gz" for model in MODELS)]
            imgs = [nib.load(base / p) for p in paths]
            for role, img, path in zip(("T1","reference",*MODELS),imgs,paths):
                headers.append(header_entry(case, role, img, path, hashes[path]))
            t1, ref, synth, fast = imgs
            if not (t1.shape == ref.shape == synth.shape):
                raise ValueError("Unexpected T1, manual or SynthSeg shape")
            checks.append(dict(case=case, t1_manual_corner_mm=max_corner_error(t1.affine,ref.affine,t1.shape),
                               synth_manual_corner_mm=max_corner_error(synth.affine,ref.affine,ref.shape),
                               fast_conformed_corner_mm=raw_to_lia(t1,fast),
                               fast_manual_rotation_deg=float(np.degrees((relative_rotation(fast.affine).inv()
                                                               *relative_rotation(ref.affine)).magnitude()))))
            data = [check_values(img) for img in imgs[1:]]
            ref_sides = [np.isin(data[0], labels) for labels in (LEFT_CODES, RIGHT_CODES)]
            pred_sides = [[a == code for code in (3,42)] for a in data[1:]]
            slices.append(draw_case(axes[r], case, imgs, np.asarray(t1.dataobj,dtype=np.float32),
                                    ref_sides[0] | ref_sides[1], [a | b for a,b in pred_sides]))
            for k, side in enumerate(("left", "right")):
                for model, img, mask in zip(MODELS,imgs[2:],pred_sides):
                    controls.append(control(case,side,model,ref_sides[k],mask[k],ref.affine,img.affine))
            print(f"{case} complete", flush=True)
    for col, ax in enumerate(axes[0]):
        ax.set_title(("Axial" if col < 2 else "Coronal") + "\n" + MODEL_NAMES[col%2], fontsize=8.2)
    legend = [Line2D([],[],color=REF_COLOR,lw=1.4,ls=(0,(2,1.5)),label="Manual reference"),
              Line2D([],[],color=PRED_COLOR,lw=1.4,label="Model prediction")]
    fig.legend(handles=legend, loc="lower center", bbox_to_anchor=(.43,.001), ncol=2,
               frameon=True, facecolor="#12171a", edgecolor="none", framealpha=1.,
               labelcolor="white", fontsize=7.9)
    fig.text(.875,.018,"Scale bars  20 mm",fontsize=7.6,ha="right")
    fig.savefig(args.out/"oblique_overlays.pdf", dpi=350, bbox_inches="tight", pad_inches=.018)
    fig.savefig(args.out/"oblique_overlays.png", dpi=300, bbox_inches="tight", pad_inches=.018)
    plt.close(fig)
    (args.out/"header_audit.json").write_text(json.dumps(headers,indent=2)+"\n",encoding="utf-8")
    (args.out/"display_slices.json").write_text(json.dumps(slices,indent=2)+"\n",encoding="utf-8")
    write_csv(args.out/"frame_checks.csv", checks)
    write_csv(args.out/"self_sampling_control.csv", controls)


if __name__ == "__main__":
    main()
