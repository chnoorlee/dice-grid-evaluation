"""Score locked AMOS22 native-grid predictions and merge deterministic shards."""

import argparse
from collections import Counter, defaultdict
import csv
import json
from pathlib import Path
import re
from tempfile import NamedTemporaryFile

import nibabel as nib
import numpy as np

from evaluate import DEADBAND, FAMILY_3D, PHASES, TOL, compare, crop, native_spacing
from ultracortex import align_lattice, digest, reference_frame


SPLIT_COUNTS = {"training": 200, "validation": 100}
INPUT_FOLDERS = {
    ("training", "image"): "imagesTr",
    ("training", "label"): "labelsTr",
    ("validation", "image"): "imagesVa",
    ("validation", "label"): "labelsVa",
}
MODELS = ("totalseg", "swin")
MAX_LABEL = {"label": 15, "totalseg": 117, "swin": 13}
ROLE_ORDER = ("image", "label", *MODELS)
LABEL_ROLES = ROLE_ORDER[1:]
SPACING_THRESHOLD_MM = 0.005
SAMPLE_EDGE_TOLERANCE_MM = 1e-10
MARGIN_THRESHOLD = DEADBAND + TOL
BOOTSTRAP_DRAWS = 10_000
BOOTSTRAP_SEED = 20261203
STRUCTURES = {
    "spleen": (1, 1, 1),
    "right kidney": (2, 2, 2),
    "left kidney": (3, 3, 3),
    "gallbladder": (4, 4, 4),
    "esophagus": (5, 15, 5),
    "liver": (6, 5, 6),
    "stomach": (7, 6, 7),
    "aorta": (8, 52, 8),
    "inferior vena cava": (9, 63, 9),
    "pancreas": (10, 7, 11),
    "right adrenal gland": (11, 8, 12),
    "left adrenal gland": (12, 9, 13),
}
SCORE_FIELDS = (
    "dataset", "case", "label", "family", "phase", "reference_mass", "exact_a",
    "exact_b", "native_a", "native_b", "nn_a", "nn_b", "occ_a", "occ_b",
    "marg_lo", "marg_hi", "joint_lo", "joint_hi", "marg_cert", "joint_cert",
    "marg_cert_005", "joint_cert_005", "joint_only_cells", "cells", "split",
    "exact_eligible", "native_reversal", "native_neutral", "coarse_reversal",
    "coarse_neutral", "native_reference_present", "coarse_reference_present",
)


def checked_records(path):
    records = json.loads(path.read_bytes())
    if not isinstance(records, list) or any(not isinstance(row, dict) for row in records):
        raise ValueError(f"Expected an array of manifest records in {path}.")
    return records


def check_file_record(row, expected_path):
    if (row["path"] != expected_path or type(row["bytes"]) is not int
            or row["bytes"] <= 0 or not re.fullmatch(r"[0-9a-f]{64}", row["sha256"])):
        raise ValueError(f"Invalid file identity for {expected_path}.")


def load_inputs(manifest):
    """Validate membership and split counts before assigning cases to shards."""
    sources = {}
    for row in checked_records(manifest):
        case, split, role = row["case"], row["split"], row["role"]
        if not re.fullmatch(r"amos_\d{4}", case) or (split, role) not in INPUT_FOLDERS:
            raise ValueError(f"Unexpected case, split, or role in input manifest: {row}.")
        expected = f"amos22/{INPUT_FOLDERS[split, role]}/{case}.nii.gz"
        check_file_record(row, expected)
        files = sources.setdefault(case, {"split": split})
        if role in files or files["split"] != split:
            raise ValueError(f"Duplicate role or inconsistent split for {case}.")
        files[role] = row
    split_counts = Counter(files["split"] for files in sources.values())
    if split_counts != SPLIT_COUNTS or any(len(files) != 3 for files in sources.values()):
        raise ValueError(f"Expected a complete labelled split of {SPLIT_COUNTS}. Got {split_counts}.")
    return dict(sorted(sources.items()))


def load_predictions(manifest, sources, lock_sha256):
    predictions = {}
    for row in checked_records(manifest):
        case, model = row["case"], row["model"]
        if case not in sources or model not in MODELS or (case, model) in predictions:
            raise ValueError(f"Unexpected or duplicate prediction for {case}, {model}.")
        check_file_record(row, f"{model}/{case}.nii.gz")
        if row["image_sha256"] != sources[case]["image"]["sha256"]:
            raise ValueError(f"Prediction input hash disagrees for {case}, {model}.")
        if row["lock_sha256"] != lock_sha256:
            raise ValueError(f"Prediction study lock disagrees for {case}, {model}.")
        predictions[case, model] = row
    return predictions


def run_identity(args):
    """Bind the executable and inputs to the pre-inference lock."""
    locked = json.loads(args.lock.read_bytes())
    source = Path(__file__)
    required = {
        "scorer_sha256": source,
        "evaluator_sha256": source.with_name("evaluate.py"),
        "geometry_sha256": source.with_name("geometry.py"),
        "ultracortex_sha256": source.with_name("ultracortex.py"),
        "protocol_sha256": source.with_name("external_protocol_amos22.md"),
        "input_manifest_sha256": args.manifest,
    }
    hashes = {key: digest(path) for key, path in required.items()}
    for key, sha256 in hashes.items():
        if locked.get(key) != sha256:
            raise ValueError(f"Missing or mismatched study lock field {key}.")
    return {
        "lock_sha256": digest(args.lock),
        "input_manifest_sha256": hashes["input_manifest_sha256"],
        "prediction_manifest_sha256": digest(args.prediction_manifest),
    }


def inspect_volume(root, record, role):
    if record is None:
        return {"status": "manifest_entry_missing"}, None, None
    info = {"path": record["path"], "expected_sha256": record["sha256"],
            "expected_bytes": record["bytes"]}
    for key in ("zip_crc32", "image_sha256", "lock_sha256"):
        if key in record:
            info[key] = record[key]
    path = root / record["path"]
    try:
        if not path.is_file():
            return {**info, "status": "file_missing"}, None, None
        info["bytes"] = path.stat().st_size
        if info["bytes"] != record["bytes"]:
            return {**info, "status": "size_mismatch"}, None, None
        info["sha256"] = digest(path)
        if info["sha256"] != record["sha256"]:
            return {**info, "status": "sha256_mismatch"}, None, None
        image = nib.load(path)
        unit = image.header.get_xyzt_units()[0]
        if len(image.shape) != 3 or min(image.shape) == 0 or not np.isfinite(image.affine).all():
            raise ValueError("Expected a nonempty 3-D volume with a finite affine.")
        info.update(original_shape=image.shape, native_affine_mm=image.affine.tolist(),
                    axis_codes=nib.aff2axcodes(image.affine), header_spatial_unit=unit)
        native_spacing(image)
        values = np.asanyarray(image.dataobj)
        if values.dtype.kind not in "iuf" or (values.dtype.kind == "f" and not np.isfinite(values).all()):
            raise ValueError("Volume values must be finite real numbers.")
        if role in MAX_LABEL and (
            values.min() < 0 or values.max() > MAX_LABEL[role]
            or (values.dtype.kind == "f" and np.any(values != np.rint(values)))
        ):
            raise ValueError("Hard labels must be integers in the declared source map.")
        return {**info, "status": "valid"}, image, None if role == "image" else values
    except (OSError, EOFError, ValueError, nib.filebasedimages.ImageFileError,
            nib.spatialimages.HeaderDataError) as error:
        reason = str(error).replace(str(path), record["path"])
        return {**info, "status": "invalid_volume", "reason": reason}, None, None


def describe_lattice(info, basis, edge, lattice):
    values, origin, spacing, residual = lattice
    to_world = np.eye(4)
    to_world[:3, :3] = basis * spacing
    to_world[:3, 3] = edge + basis @ (origin + spacing / 2)
    info.update(
        aligned_shape=values.shape,
        aligned_affine_mm=to_world.tolist(),
        aligned_origin_mm=origin.tolist(),
        aligned_spacing_mm=spacing.tolist(),
        aligned_fov_upper_mm=(origin + spacing * values.shape).tolist(),
        affine_residual_mm=residual,
    )


def lattice_difference(first, second):
    first_values, first_origin, first_step, _ = first
    second_values, second_origin, second_step, _ = second
    offset = second_origin - first_origin
    same_step = np.allclose(first_step, second_step, atol=1e-6, rtol=0)
    # A translation by an integer number of cells preserves the infinite lattice.
    step_residual = offset - np.rint(offset / first_step) * first_step
    return {
        "spacing_difference_mm": (second_step - first_step).tolist(),
        "origin_translation_mm": offset.tolist(),
        "coincident_lattice": bool(same_step and np.max(np.abs(step_residual)) <= 1e-6),
        "coincident_finite_grid": bool(same_step and np.max(np.abs(offset)) <= 1e-6
                                       and first_values.shape == second_values.shape),
    }


def case_geometry(flow, images, values):
    if any(images[role] is None for role in ("image", "label")):
        return "input_qc_failure", None
    raw, reference = images["image"], images["label"]
    if raw.shape != reference.shape or not np.allclose(raw.affine, reference.affine, atol=1e-4, rtol=0):
        flow["geometry_reason"] = "Image and reference shapes or affines disagree."
        return "input_qc_failure", None

    basis, edge = reference_frame(reference)
    flow["basis"] = basis.tolist()
    flow["reference_edge_world_mm"] = edge.tolist()
    lattices = {}
    for role in LABEL_ROLES:
        if images[role] is None:
            continue
        try:
            image = images[role]
            # Align the already validated array without decompressing a second time.
            loaded = image.__class__(values[role], image.affine, image.header.copy())
            lattice = align_lattice(loaded, basis, edge)
            if role == "label":
                array, origin, spacing, residual = lattice
                if not np.allclose(origin, 0, atol=1e-10, rtol=0):
                    raise ValueError("Reference grid did not align to its own edge.")
                lattice = array, np.zeros(3), spacing, residual
            describe_lattice(flow["files"][role], basis, edge, lattice)
            lattices[role] = lattice
        except ValueError as error:
            flow["files"][role]["geometry_reason"] = str(error)
    if any(images[role] is None for role in MODELS):
        return "prediction_qc_failure", None
    if len(lattices) != 3:
        return "unsupported_geometry", None

    ref, a, b = (lattices[role] for role in LABEL_ROLES)
    flow["grid_difference"] = {
        "totalseg_minus_reference": lattice_difference(ref, a),
        "swin_minus_reference": lattice_difference(ref, b),
        "swin_minus_totalseg": lattice_difference(a, b),
    }
    if np.max(np.abs(a[2] - b[2])) <= SPACING_THRESHOLD_MM:
        return "same_spacing", None
    return "geometry_qualified", (ref, a, b)


def comparison_flags(row):
    exact = row["exact_a"] - row["exact_b"]
    eligible = bool(abs(exact) > MARGIN_THRESHOLD)
    fields = {"exact_eligible": eligible}
    for result, a, b in (("native", "native_a", "native_b"), ("coarse", "nn_a", "nn_b")):
        margin = row[a] - row[b]
        decisive = abs(margin) > MARGIN_THRESHOLD
        fields[f"{result}_reversal"] = bool(eligible and decisive and exact * margin < 0)
        fields[f"{result}_neutral"] = bool(eligible and not decisive)
    for certificate in ("marg_cert", "joint_cert", "marg_cert_005", "joint_cert_005"):
        if row[certificate] and row[certificate] != np.sign(exact):
            raise RuntimeError(f"Certificate conflicts with exact margin for {row['case']}, {row['label']}.")
    return fields


def score_case(case, source, prediction_records, inputs, predictions):
    files, images, values = {}, {}, {}
    for role in ROLE_ORDER:
        if role in MODELS:
            root, record = predictions, prediction_records.get((case, role))
        else:
            root, record = inputs, source[role]
        files[role], images[role], values[role] = inspect_volume(root, record, role)

    flow = {"case": case, "split": source["split"], "files": files, "organs": {}}
    flow["status"], lattices = case_geometry(flow, images, values)
    # Axis permutations/flips preserve presence. In a failed case, report presence
    # for each valid source or prediction independently.
    label_arrays = [item[0] for item in lattices] if lattices else [values[r] for r in LABEL_ROLES]
    rows = []
    for organ, codes in STRUCTURES.items():
        masks = [None if array is None else array == code for array, code in zip(label_arrays, codes, strict=True)]
        presence = {
            role: None if mask is None else bool(mask.any())
            for role, mask in zip(LABEL_ROLES, masks, strict=True)
        }
        scored = bool(lattices and presence["label"])
        flow["organs"][organ] = {"present": presence, "scored": scored}
        if scored:
            grids = [
                crop(mask, spacing, origin)
                for mask, (_, origin, spacing, _) in zip(masks, lattices, strict=True)
            ]
            for row in compare(*grids, "amos22", case, organ, lattices[0][2], FAMILY_3D,
                               sample_edge_tolerance_mm=SAMPLE_EDGE_TOLERANCE_MM,
                               report_sampled_reference_presence=True):
                rows.append({**row, "split": source["split"], **comparison_flags(row)})
    return {"flow": flow, "rows": rows}


def atomic_write(path, write):
    path.parent.mkdir(parents=True, exist_ok=True)
    stream = NamedTemporaryFile("w", encoding="utf-8", newline="", dir=path.parent, delete=False)
    staged = Path(stream.name)
    try:
        with stream:
            write(stream)
        staged.replace(path)
    finally:
        staged.unlink(missing_ok=True)


def write_json(path, value):
    atomic_write(path, lambda stream: json.dump(value, stream, allow_nan=False, indent=2))


def shard_path(outputs, index, count):
    return outputs / "shards" / f"shard-{index:03d}-of-{count:03d}.json"


def score_shard(args, sources, prediction_records, identity):
    cases = list(sources)[args.shard_index::args.shard_count]
    results = {}
    for case in cases:
        results[case] = score_case(case, sources[case], prediction_records, args.inputs, args.predictions)
        result = results[case]
        print(f"{case} {result['flow']['status']} {len(result['rows'])} coarse comparison rows", flush=True)
    write_json(shard_path(args.outputs, args.shard_index, args.shard_count),
               {"identity": identity, "cases": results})


def merge_shards(args, sources, identity):
    results = {}
    for index in range(args.shard_count):
        path = shard_path(args.outputs, index, args.shard_count)
        shard = json.loads(path.read_bytes())
        if shard["identity"] != identity or list(shard["cases"]) != list(sources)[index::args.shard_count]:
            raise ValueError(f"Shard provenance or case assignments disagree: {path}.")
        results.update(shard["cases"])

    flow, scores = [], []
    for case, source in sources.items():
        result = results[case]
        details = result["flow"]
        expected = [
            (case, source["split"], organ, family, phase)
            for organ, organ_flow in details["organs"].items() if organ_flow["scored"]
            for family in FAMILY_3D for phase in PHASES
        ]
        observed = [tuple(row[key] for key in ("case", "split", "label", "family", "phase"))
                    for row in result["rows"]]
        if (details["case"] != case or details["split"] != source["split"]
                or details["organs"].keys() != STRUCTURES.keys() or observed != expected):
            raise ValueError(f"Incomplete scoring or flow data for {case}.")
        scores.extend(result["rows"])
        flow.append(details)

    def write_scores(stream):
        writer = csv.DictWriter(stream, fieldnames=SCORE_FIELDS)
        writer.writeheader()
        writer.writerows(scores)

    score_path = args.outputs / "amos22_scores.csv"
    flow_path = args.outputs / "amos22_flow.json"
    atomic_write(score_path, write_scores)
    write_json(flow_path, flow)
    write_json(args.outputs / "amos22_merge_receipt.json", {
        "identity": identity,
        "counts": dict(Counter(item["status"] for item in flow)),
        "coarse_rows": len(scores),
        "sample_edge_tolerance_mm": SAMPLE_EDGE_TOLERANCE_MM,
        "outputs_sha256": {file.name: digest(file) for file in (score_path, flow_path)},
    })


def patient_metrics(rows):
    """Return numerator/denominator pairs within one patient and organ."""
    ref = rows[0]
    eligible = ref["exact_eligible"] == "True"
    pairs = {
        "reference_lattice:strict_reversal": (ref["native_reversal"] == "True", eligible),
        "reference_lattice:neutral": (ref["native_neutral"] == "True", eligible),
        "reference_lattice:reference_lost_on_sampling": (ref["native_reference_present"] == "False", 1),
    }
    for key in ("a", "b"):
        exact, native = (float(ref[f"{kind}_{key}"]) for kind in ("exact", "native"))
        pairs[f"reference_lattice:mean_absolute_dice_deviation_{key}"] = (abs(native - exact), 1)
        pairs[f"reference_lattice:mean_sampled_dice_{key}"] = (native, 1)
        pairs[f"reference_lattice:mean_exact_cell_dice_{key}"] = (exact, 1)
    for family in FAMILY_3D:
        phases = [row for row in rows if row["family"] == family]
        count = len(phases)
        reversals = sum(row["coarse_reversal"] == "True" for row in phases)
        neutral = sum(row["coarse_neutral"] == "True" for row in phases)
        metrics = {
            "strict_reversal": (reversals, count * eligible),
            "neutral": (neutral, count * eligible),
            "at_least_one_strict_reversal": (reversals > 0, eligible),
            "reference_lost_on_sampling": (sum(row["coarse_reference_present"] == "False" for row in phases), count),
            "reversal_with_lost_reference": (sum(row["coarse_reference_present"] == "False"
                                                  and row["coarse_reversal"] == "True" for row in phases), reversals),
        }
        for key in ("a", "b"):
            metrics[f"mean_absolute_dice_deviation_{key}"] = (
                sum(abs(float(row[f"nn_{key}"]) - float(row[f"exact_{key}"])) for row in phases), count,
            )
        for kind in ("marg", "joint"):
            width = sum(float(row[f"{kind}_hi"]) - float(row[f"{kind}_lo"]) for row in phases)
            certificates = [int(row[f"{kind}_cert_005"]) for row in phases]
            exact_sign = np.sign(float(ref["exact_a"]) - float(ref["exact_b"]))
            decisive = sum(cert != 0 for cert in certificates)
            errors = sum(cert != 0 and cert != exact_sign for cert in certificates)
            metrics[f"mean_{kind}_width"] = (width, count)
            metrics[f"{kind}_coverage"] = (decisive, count)
            metrics[f"{kind}_certificate_error"] = (errors, decisive)
        coverage_gain = metrics["joint_coverage"][0] - metrics["marg_coverage"][0]
        metrics["joint_minus_marg_coverage"] = (coverage_gain, count)
        pairs.update({f"{family}:{name}": pair for name, pair in metrics.items()})
    return pairs


def rates(pairs):
    top, bottom = pairs[..., 0], pairs[..., 1]
    return np.divide(top, bottom, out=np.full_like(top, np.nan), where=bottom > 0)


def percentile_summary(pair, draws):
    finite = draws[np.isfinite(draws)]
    numerator, denominator = pair
    return {
        "numerator": float(numerator), "denominator": int(denominator),
        "estimate": float(numerator / denominator) if denominator else None,
        "percentile_95": np.percentile(finite, (2.5, 97.5)).tolist() if finite.size else None,
        "undefined_bootstrap_draws": int(draws.size - finite.size),
    }


def paired_estimates(grouped, analysed):
    """Resample patients within split, sharing each draw across every organ and endpoint."""
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    organs = tuple(STRUCTURES)
    # The endpoint schema is fixed and must also survive a fully excluded cohort.
    zero = {field: "0" for field in SCORE_FIELDS}
    metrics = tuple(patient_metrics([{**zero, "family": family} for family in FAMILY_3D]))
    draw_shape = (BOOTSTRAP_DRAWS, len(organs), len(metrics), 2)
    pooled_obs = np.zeros(draw_shape[1:])
    pooled_draws = np.zeros(draw_shape)
    strata = {}
    for split, subjects in analysed.items():
        subjects = sorted(subjects)
        values = np.zeros((len(subjects), *draw_shape[1:]))
        for index, case in enumerate(subjects):
            for column, organ in enumerate(organs):
                rows = grouped.get((case, organ))
                if rows:
                    values[index, column] = list(patient_metrics(rows).values())
        observed = values.sum(axis=0)
        draws = np.zeros(draw_shape)
        if subjects:
            size = len(subjects)
            weights = rng.multinomial(size, np.full(size, 1 / size), size=BOOTSTRAP_DRAWS)
            draws = (weights @ values.reshape(size, -1)).reshape(draw_shape)
        strata[split] = observed, draws
        pooled_obs += observed
        pooled_draws += draws
    strata["pooled"] = pooled_obs, pooled_draws
    results = {}
    for stratum, (observed, draws) in strata.items():
        estimates = rates(observed)
        draw_rates = rates(draws)
        organ_counts = np.isfinite(estimates).sum(axis=0)
        macro_numerators = np.nansum(estimates, axis=0)
        macro_draws = rates(np.stack((np.nansum(draw_rates, axis=1),
                                     np.isfinite(draw_rates).sum(axis=1)), axis=-1))
        metrics_by_organ = {
            organ: {metric: percentile_summary(observed[i, j], draw_rates[:, i, j])
                    for j, metric in enumerate(metrics)}
            for i, organ in enumerate(organs)
        }
        macro = {metric: percentile_summary((macro_numerators[j], organ_counts[j]), macro_draws[:, j])
                 for j, metric in enumerate(metrics)}
        results[stratum] = {"by_organ": metrics_by_organ, "organ_macro_average": macro}
    return results


def population_context(flow, grouped):
    by_organ = {}
    for organ in STRUCTURES:
        presence = {role: Counter() for role in LABEL_ROLES}
        absent_reference = {role: Counter() for role in MODELS}
        dice = {f"{kind}_{key}": [] for kind in ("exact", "native") for key in ("a", "b")}
        for case in flow:
            present = case["organs"][organ]["present"]
            for role, value in present.items():
                status = {None: "unavailable", True: "positive", False: "empty"}[value]
                presence[role][status] += 1
                if present["label"] is False and role in MODELS:
                    absent_reference[role][status] += 1
            rows = grouped.get((case["case"], organ))
            if rows:
                for key in dice:
                    dice[key].append(float(rows[0][key]))
        by_organ[organ] = {
            "mask_presence": {role: {key: counts[key] for key in ("unavailable", "positive", "empty")}
                              for role, counts in presence.items()},
            "prediction_presence_when_reference_absent": {
                role: {key: counts[key] for key in ("unavailable", "positive", "empty")}
                for role, counts in absent_reference.items()
            },
            "dice_distributions": {key: {"count": len(values), "quantiles": np.percentile(
                values, (0, 25, 50, 75, 100)).tolist() if values else None} for key, values in dice.items()},
        }
    return by_organ


def geometry_context(flow):
    aligned = [case for case in flow if "grid_difference" in case]
    eligible = [case for case in aligned if case["status"] == "geometry_qualified"]
    native_spacing_quantiles = {}
    for role in LABEL_ROLES:
        spacing = [case["files"][role]["aligned_spacing_mm"] for case in eligible]
        native_spacing_quantiles[role] = np.percentile(
            spacing, (0, 25, 50, 75, 100), axis=0,
        ).tolist() if spacing else None
    grid_pair_summary = {}
    for key in ("totalseg_minus_reference", "swin_minus_reference", "swin_minus_totalseg"):
        records = [case["grid_difference"][key] for case in aligned]
        grid_pair_summary[key] = {
            "aligned_pairs": len(records),
            "coincident_lattice_pairs": sum(row["coincident_lattice"] for row in records),
            "coincident_finite_grid_pairs": sum(row["coincident_finite_grid"] for row in records),
        }
    return {
        "flow_status_counts": dict(Counter(case["status"] for case in flow)),
        "file_status_counts": {
            role: dict(Counter(case["files"][role]["status"] for case in flow)) for role in ROLE_ORDER
        },
        "geometry_qualified_spacing_mm_quantiles": native_spacing_quantiles,
        "grid_pair_summary": grid_pair_summary,
    }


def summarize_scores(args, identity):
    receipt = json.loads((args.outputs / "amos22_merge_receipt.json").read_bytes())
    scores = args.outputs / "amos22_scores.csv"
    flows = args.outputs / "amos22_flow.json"
    if receipt["identity"] != identity or any(
        receipt["outputs_sha256"][path.name] != digest(path) for path in (scores, flows)
    ):
        raise ValueError("Merged scores and flow do not match the study lock or output receipt.")
    flow = json.loads(flows.read_bytes())
    grouped = defaultdict(list)
    analysed = {split: set() for split in SPLIT_COUNTS}
    with scores.open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            grouped[row["case"], row["label"]].append(row)
            analysed[row["split"]].add(row["case"])
    report = paired_estimates(grouped, analysed)
    for stratum, results in report.items():
        cases = [case for case in flow if stratum == "pooled" or case["split"] == stratum]
        results["organ_mask_presence_and_dice"] = population_context(cases, grouped)
        results["cohort_flow_and_geometry"] = geometry_context(cases)
    write_json(args.outputs / "amos22_summary.json", {
        "identity": identity, "source_sha256": receipt["outputs_sha256"],
        "bootstrap_seed": BOOTSTRAP_SEED, "bootstrap_draws": BOOTSTRAP_DRAWS,
        "analysed_patients_by_split": {split: len(cases) for split, cases in analysed.items()},
        "dice_and_spacing_distribution_percentiles": [0, 25, 50, 75, 100],
        "certificate_coverage_denominator": "all scored coarse comparisons",
        "macro_denominator": "organs with a defined estimate for that metric in each draw",
        "model_a": MODELS[0], "model_b": MODELS[1], "strata": report,
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("score", "merge", "summarize"))
    parser.add_argument("--lock", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--prediction-manifest", type=Path, required=True)
    parser.add_argument("--inputs", type=Path)
    parser.add_argument("--predictions", type=Path)
    parser.add_argument("--outputs", type=Path, required=True)
    parser.add_argument("--shard-count", type=int, default=1)
    parser.add_argument("--shard-index", type=int, default=0)
    args = parser.parse_args()
    if not 0 <= args.shard_index < args.shard_count <= sum(SPLIT_COUNTS.values()):
        parser.error("Expected a zero-based shard index below the shard count and a nonempty shard.")
    if args.command == "score" and (args.inputs is None or args.predictions is None):
        parser.error("Scoring needs --inputs and --predictions.")

    identity = run_identity(args)
    sources = load_inputs(args.manifest)
    predictions = load_predictions(args.prediction_manifest, sources, identity["lock_sha256"])
    if args.command == "score":
        score_shard(args, sources, predictions, identity)
    elif args.command == "merge":
        merge_shards(args, sources, identity)
    else:
        summarize_scores(args, identity)


if __name__ == "__main__":
    main()
