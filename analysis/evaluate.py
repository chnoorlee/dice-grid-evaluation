"""Run the fixed cross-grid Dice study from locally cached source inputs."""

import argparse
import csv
import gzip
from itertools import groupby
import json
from pathlib import Path
import tarfile
from time import perf_counter
from zipfile import ZipFile

import nibabel as nib
import numpy as np
from PIL import Image

from geometry import Grid, bounds, center_dice, exact_dice, intersect_cells, margin_bounds, occupancy, sample


PHASES = (0.125, 0.375, 0.625, 0.875)
FAMILY_3D = {"2x": (2, 2, 2), "2x-2x-4x": (2, 2, 4)}
FAMILY_2D = {"8 px": (8, 8), "16 px": (16, 16)}
TOL = 1e-9
DEADBAND = 0.005


def crop(mask, spacing, origin=None):
    origin = np.zeros(mask.ndim) if origin is None else np.asarray(origin)
    if not mask.any():
        return Grid(np.zeros((1,) * mask.ndim, dtype=bool), origin, spacing)
    axes = range(mask.ndim)
    occupied = [np.flatnonzero(mask.any(axis=tuple(j for j in axes if j != i))) for i in axes]
    start = np.array([indices[0] for indices in occupied])
    slices = tuple(slice(indices[0], indices[-1] + 1) for indices in occupied)
    return Grid(np.ascontiguousarray(mask[slices]), origin + start * spacing, spacing)


def enclosing_grid(grids, step, phase, offset=0.0):
    starts = np.asarray([grid.origin for grid in grids])
    stops = np.asarray([grid.origin + np.asarray(grid.mask.shape) * grid.spacing for grid in grids])
    anchor = np.asarray(phase) * step + offset
    origin = anchor + np.floor((starts.min(axis=0) - anchor) / step) * step
    shape = np.ceil((stops.max(axis=0) - origin) / step).astype(int)
    return origin, tuple(shape)


def stress_pair(ref):
    spacing = np.asarray(ref.spacing)
    step = 1.7 * spacing
    displacement = 1.5 * spacing.min()
    offsets = np.eye(3)[[0, 2]] * displacement
    shifted = [Grid(ref.mask, np.asarray(ref.origin) + offset, spacing) for offset in offsets]
    origin, shape = enclosing_grid(shifted, step, 0.35)
    return tuple(Grid(sample(grid, origin, step, shape), origin, step) for grid in shifted)


def certify(interval, deadband=0.0):
    lo, hi = interval
    if lo > deadband + TOL:
        return 1
    if hi < -deadband - TOL:
        return -1
    return 0


def soft_dice(a, b):
    denom = a.sum() + b.sum()
    return 2.0 * np.minimum(a, b).sum() / denom if denom else 1.0


def compare(ref, a, b, dataset, case, label, eval_scale, families, grid_offset=0.0,
            *, sample_edge_tolerance_mm=0.0, report_sampled_reference_presence=False):
    grids = (ref, a, b)
    joint = None
    joint_grid = None
    if (a.shape, a.origin, a.spacing) == (b.shape, b.origin, b.spacing):
        joint_grid = Grid(a.mask & b.mask, a.origin, a.spacing)
        joint_mass = joint_grid.mask.sum() * np.prod(a.spacing)
    else:
        joint = intersect_cells(a, b)
        joint_mass = joint.mass
    expected_masses = np.array([*(g.mask.sum() * np.prod(g.spacing) for g in grids), joint_mass])
    exact_a, exact_b = exact_dice(ref, a), exact_dice(ref, b)
    exact_gap = exact_a - exact_b
    native_origin, native_shape = enclosing_grid(grids, ref.spacing, 0.0)
    sampled_ref, sampled_a, sampled_b = [
        sample(g, native_origin, ref.spacing, native_shape, edge_tolerance_mm=sample_edge_tolerance_mm)
        for g in grids
    ]
    native_a = center_dice(sampled_ref, sampled_a)
    native_b = center_dice(sampled_ref, sampled_b)
    for family, multipliers in families.items():
        step = eval_scale * multipliers
        for phase in PHASES:
            origin, shape = enclosing_grid(grids, step, phase, grid_offset)
            r_cov, a_cov, b_cov = [occupancy(g, origin, step, shape) for g in grids]
            ab_cov = (occupancy(joint_grid, origin, step, shape) if joint_grid is not None
                      else joint.occupancy(origin, step, shape))
            observed_masses = np.array([cov.sum() * np.prod(step) for cov in (r_cov, a_cov, b_cov, ab_cov)])
            if not np.allclose(expected_masses, observed_masses, rtol=1e-9, atol=1e-8):
                raise RuntimeError(f"Lost foreground mass for {case}, {label}, {family}, {phase}")
            low_a, high_a = bounds(r_cov, a_cov)
            low_b, high_b = bounds(r_cov, b_cov)
            marginal = (low_a - high_b, high_a - low_b)
            joint_interval = margin_bounds(r_cov, a_cov, b_cov, ab_cov)
            joint_lo, joint_hi = joint_interval
            if (joint_lo < marginal[0] - TOL or joint_hi > marginal[1] + TOL
                    or exact_gap < joint_lo - TOL or exact_gap > joint_hi + TOL):
                raise RuntimeError(f"Invalid margin interval for {case}, {label}, {family}, {phase}")
            if not (low_a - TOL <= exact_a <= high_a + TOL and low_b - TOL <= exact_b <= high_b + TOL):
                raise RuntimeError(f"Individual Dice out of bounds for {case}, {label}, {family}, {phase}")
            rr, aa, bb = [sample(g, origin, step, shape, edge_tolerance_mm=sample_edge_tolerance_mm)
                          for g in grids]
            sampling_context = {}
            if report_sampled_reference_presence:
                sampling_context = {"native_reference_present": bool(sampled_ref.any()),
                                    "coarse_reference_present": bool(rr.any())}
            yield dict(
                dataset=dataset, case=case, label=label, family=family, phase=phase,
                reference_mass=expected_masses[0], exact_a=exact_a, exact_b=exact_b,
                native_a=native_a, native_b=native_b,
                nn_a=center_dice(rr, aa), nn_b=center_dice(rr, bb),
                occ_a=soft_dice(r_cov, a_cov), occ_b=soft_dice(r_cov, b_cov),
                marg_lo=marginal[0], marg_hi=marginal[1],
                joint_lo=joint_interval[0], joint_hi=joint_interval[1],
                marg_cert=certify(marginal), joint_cert=certify(joint_interval),
                marg_cert_005=certify(marginal, DEADBAND), joint_cert_005=certify(joint_interval, DEADBAND),
                joint_only_cells=int(np.count_nonzero(ab_cov > TOL)), cells=int(np.prod(shape)),
                **sampling_context,
            )


def native_spacing(img):
    directions = img.affine[:3, :3]
    spacing = np.linalg.norm(directions, axis=0)
    if not np.isfinite(spacing).all() or np.any(spacing <= 0):
        raise ValueError("Image affine contains invalid spacing")
    unit = directions / spacing
    if not np.allclose(unit.T @ unit, np.eye(3), atol=1e-5):
        raise ValueError("Image affine has non-orthogonal axes")
    if img.header.get_xyzt_units()[0] not in {"mm", "unknown"}:
        raise ValueError("Unexpected spatial unit")
    return spacing


def kits_inputs(data):
    for index in range(210):
        case = f"case_{index:05d}"
        yield case, nib.load(data / "kits19" / f"{case}.nii.gz")


def hippocampus_inputs(data):
    archive = data / "Task04_Hippocampus.tar"
    with tarfile.open(archive) as tar:
        dataset = next(item for item in tar.getmembers() if Path(item.name).name == "dataset.json")
        metadata = json.load(tar.extractfile(dataset))
        cases = sorted(Path(item["label"]).name for item in metadata["training"])
        members = {Path(item.name).name: item for item in tar.getmembers() if "/labelsTr/" in item.name and item.isfile()}
        for case in cases:
            with tar.extractfile(members[case]) as stream:
                img = nib.Nifti1Image.from_bytes(gzip.decompress(stream.read()))
            yield case.removesuffix(".nii.gz"), img


def volume_cases(inputs, dataset, labels):
    for case, img in inputs:
        spacing = native_spacing(img)
        values = np.asanyarray(img.dataobj)
        for value, label in labels.items():
            reference = crop(values == value, spacing)
            if not reference.mask.any():
                yield dataset, case, label, None, None, None, None, None
                continue
            a, b = stress_pair(reference)
            yield dataset, case, label, reference, a, b, spacing, FAMILY_3D


def kvasir_cases(data):
    with ZipFile(data / "kvasir-seg.zip") as archive, ZipFile(data / "pranet-benchmark-map.zip") as maps:
        sources = {Path(name).stem: name for name in archive.namelist() if "/masks/" in name and name.endswith(".jpg")}
        predictions = [{Path(name).stem: name for name in maps.namelist()
                        if name.endswith(".png") and Path(name).parts[-3:-1] == (model, "Kvasir")}
                       for model in ("UNet", "UNet++")]
        if len(predictions[0]) != 100 or predictions[0].keys() != predictions[1].keys():
            raise ValueError("Unexpected number or mismatch of prediction maps")
        spacing = np.ones(2)
        for case in sorted(predictions[0]):
            r_mask = read_mask(archive, sources[case])
            a_mask, b_mask = [read_mask(maps, model[case]) for model in predictions]
            if r_mask.shape != a_mask.shape or r_mask.shape != b_mask.shape:
                raise ValueError(f"Mismatched map size for {case}")
            reference = crop(r_mask, spacing)
            a, b = shared_crop(a_mask, b_mask, spacing)
            yield "kvasir", case, "polyp", reference, a, b, spacing, FAMILY_2D


def read_mask(archive, name):
    with archive.open(name) as stream, Image.open(stream) as image:
        return np.asarray(image.convert("L")) >= 128


def shared_crop(a_mask, b_mask, spacing):
    union = crop(a_mask | b_mask, spacing)
    start = np.rint(np.asarray(union.origin) / spacing).astype(int)
    slices = tuple(slice(i, i + length) for i, length in zip(start, union.shape, strict=True))
    return (Grid(np.ascontiguousarray(mask[slices]), union.origin, spacing) for mask in (a_mask, b_mask))


def kits_prediction_cases(data):
    with ZipFile(data / "kits19-resunet-modified.zip") as resunet, ZipFile(data / "kits19-unet-modified.zip") as unet:
        archives = (resunet, unet)
        sources = [{Path(name).name: name for name in archive.namelist() if name.endswith(".nii.gz")}
                   for archive in archives]
        if len(sources[0]) != 206 or sources[0].keys() != sources[1].keys():
            raise ValueError("Unexpected number or mismatch of KiTS19 predictions")
        for filename in sorted(sources[0]):
            case = filename.removesuffix(".nii.gz")
            ref_img = nib.load(data / "kits19" / filename)
            spacing = native_spacing(ref_img)
            predictions = []
            for archive, source in zip(archives, sources, strict=True):
                img = nib.Nifti1Image.from_bytes(gzip.decompress(archive.read(source[filename])))
                if img.shape != ref_img.shape or not np.allclose(img.affine, ref_img.affine, rtol=0, atol=1e-5):
                    raise ValueError(f"Grid mismatch in model output for {case}")
                predictions.append(np.asanyarray(img.dataobj))
            ref_values = np.asanyarray(ref_img.dataobj)
            for value, label in ((1, "kidney"), (2, "tumor")):
                ref = crop(ref_values == value, spacing)
                if not ref.mask.any():
                    yield "kits_predictions", case, label, None, None, None, None, None
                    continue
                a, b = shared_crop(predictions[0] == value, predictions[1] == value, spacing)
                yield "kits_predictions", case, label, ref, a, b, spacing, FAMILY_3D


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=["kits19", "hippocampus", "kvasir", "kits_predictions"])
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--outputs", type=Path, default=Path("outputs"))
    parser.add_argument("--edge-sensitivity", action="store_true", help="Shift the Kvasir grids by -1e-7 pixels")
    args = parser.parse_args()
    if args.edge_sensitivity and args.dataset != "kvasir":
        parser.error("--edge-sensitivity is only defined for kvasir")
    if args.dataset == "kits19":
        cases = volume_cases(kits_inputs(args.data), args.dataset, {1: "kidney", 2: "tumor"})
    elif args.dataset == "hippocampus":
        cases = volume_cases(hippocampus_inputs(args.data), args.dataset, {1: "anterior", 2: "posterior"})
    elif args.dataset == "kits_predictions":
        cases = kits_prediction_cases(args.data)
    else:
        cases = kvasir_cases(args.data)
    args.outputs.mkdir(parents=True, exist_ok=True)
    run_name = "kvasir_edge" if args.edge_sensitivity else args.dataset
    grid_offset = -1e-7 if args.edge_sensitivity else 0.0
    target = args.outputs / f"{run_name}_scores.csv"
    staging = target.with_suffix(".csv.tmp")
    exclusions = []
    start = perf_counter()
    with staging.open("w", newline="", encoding="utf-8") as stream:
        writer = None
        for index, (case, group) in enumerate(groupby(cases, key=lambda item: item[1]), start=1):
            for _, _, label, ref, a, b, step, families in group:
                if ref is None:
                    exclusions.append((case, label, "empty reference"))
                    continue
                for row in compare(ref, a, b, run_name, case, label, step, families, grid_offset):
                    if writer is None:
                        writer = csv.DictWriter(stream, fieldnames=row)
                        writer.writeheader()
                    writer.writerow(row)
            if index % 20 == 0:
                print(f"{run_name} {index} cases in {perf_counter() - start:.1f}s", flush=True)
    if writer is None:
        raise RuntimeError("No evaluable rows")
    staging.replace(target)
    with target.with_name(f"{run_name}_exclusions.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(("case", "label", "reason"))
        writer.writerows(exclusions)
    print(f"{target}: {index} input cases, {len(exclusions)} empty references, {perf_counter() - start:.1f}s")


if __name__ == "__main__":
    main()
