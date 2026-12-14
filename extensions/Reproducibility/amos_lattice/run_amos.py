"""Recompute AMOS22 endpoints from frozen data and write one checked shard per scan."""

import argparse
import csv
from collections import defaultdict
from hashlib import sha256
import json
from multiprocessing import get_context
import os
from pathlib import Path
import sys
from time import monotonic

sys.dont_write_bytecode = True
for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[key] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import numpy as np

from lattice import (
    STEP, PHASES, TOL, DELTA, require, conditional_outer, integer_masses,
    verify_changes, changed_digest, aligned_extremes, run_extremes,
)

HASHES = {
    "analysis/geometry.py": "e86fe37fd18db8385b211fc30a69447a9871d3037c3efa4121ef73039702eb1e",
    "analysis/amos22.py": "f63c40ea1a41490bf4b8b3de887446b45f4e26eb59110ed1a209ae6d2f8d9347",
    "analysis/evaluate.py": "7db90c6150844c8e845d00fb734d1d238610aa862db2d16175b97395782ea3b1",
    "analysis/ultracortex.py": "11aadcf44ced8d75f841be41c886f1742f84c0d4a1d0ba67231310662e80f11d",
    "outputs/amos22_scores.csv": "5857a6bbfe518f8cda3a6d5d772e3bce367ae1dd61d72c414a57604ddade9e36",
    "amos22_inputs.json": "7029d28c26e7b4e266dd9aeaaaedd3097c3219eea5268912c064049b12ac5aae",
    "amos22_predictions.json": "d0640fe7795309c41baa5eb753cf3458f6818c530ac04d1b95b75c87b66181e3",
}
PROTOCOL_SHA = "ea3c10f112e7913d3caf734c7e14b615ace25cb3421c504e42c08344cc4051a6"
HERE = Path(__file__).resolve().parent
ROLES = ("label", "totalseg", "swin")
FAMILIES = ("fraction", "center", "center_aligned")


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def read_targets(ledger):
    items = defaultdict(dict)
    with ledger.open(encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            if row["family"] != "2x-2x-4x":
                continue
            gap = float(row["exact_a"]) - float(row["exact_b"])
            ref = float(row["native_a"]) - float(row["native_b"])
            coarse = float(row["nn_a"]) - float(row["nn_b"])
            sign = 1 if gap > 0 else -1
            eligible = abs(gap) > DELTA
            reversal = eligible and sign * coarse < -DELTA
            reference = eligible and sign * ref < -DELTA
            close = eligible and abs(gap) <= 0.02
            require(str(reversal) == row["coarse_reversal"] and
                    str(reference) == row["native_reversal"], "Flag mismatch")
            if not (reversal or reference or close):
                continue
            p = int(float(row["phase"]) * 8)
            lo, hi = float(row["joint_lo"]), float(row["joint_hi"])
            cert = int(row["joint_cert_005"])
            require(cert == (1 if lo > DELTA else -1 if hi < -DELTA else 0),
                    "Certificate mismatch")
            key = row["label"], p
            case = row["case"]
            require(p in PHASES and key not in items[case], "Unexpected/duplicate event")
            items[case][key] = dict(
                case=case, label=key[0], phase_eighths=p, reversal=reversal, close=close,
                reference=reference, exact_a=float(row["exact_a"]), exact_b=float(row["exact_b"]),
                gap=gap, reference_gap=ref, coarse_gap=coarse, joint_lo=lo, joint_hi=hi,
                joint_cert=cert, mass=float(row["reference_mass"]),
            )
    rows = [v for case in items.values() for v in case.values()]
    counts = (len(items), len(set((r["case"], r["label"]) for r in rows)), len(rows),
              *(sum(r[key] for r in rows) for key in ("reversal", "close", "reference")),
              sum(r["close"] and r["reversal"] for r in rows))
    require(counts == (233, 563, 1619, 451, 1336, 36, 168), f"Selection mismatch {counts}")
    return items


def read_volumes(root, records):
    import amos22

    lattices = []
    for role, record in zip(ROLES, records, strict=True):
        where = root / ("raw" if role == "label" else "predictions")
        info, image, values = amos22.inspect_volume(where, record, role)
        require(info["status"] == "valid", f"Integrity error for {record['path']}")
        if role == "label":
            basis, edge = amos22.reference_frame(image)
        loaded = image.__class__(values, image.affine, image.header.copy())
        array, origin, spacing, _ = amos22.align_lattice(loaded, basis, edge)
        if role == "label":
            require(np.max(np.abs(origin)) <= 1e-10, "Nonzero reference offset")
            origin = np.zeros(3)
        array.setflags(write=False)
        lattices.append((array, origin, spacing))
    return lattices


def mass(grid):
    return np.prod(grid.spacing) * np.count_nonzero(grid.mask)


def evaluate_label(lattices, name, events):
    import amos22
    import evaluate
    from geometry import exact_dice, occupancy

    codes = amos22.STRUCTURES[name]
    r, a, b = [evaluate.crop(array == code, sp, ori)
               for (array, ori, sp), code in zip(lattices, codes, strict=True)]
    for grid in (r, a, b):
        grid.mask.setflags(write=False)
    spacing = np.array(r.spacing)
    exact_a, exact_b = exact_dice(r, a), exact_dice(r, b)
    gap = exact_a - exact_b
    raw_error = max(max(abs(exact_a - row["exact_a"]), abs(exact_b - row["exact_b"]))
                    for row in events)
    require(raw_error <= TOL and all(abs(row["mass"] - mass(r)) <= TOL for row in events),
            "Native cut or reference volume mismatch")
    lo = np.rint(np.array(r.origin) / spacing).astype(int)
    hi = lo + r.mask.shape
    start = (lo // STEP - 1) * STEP
    stop = ((hi + STEP - 1) // STEP + 1) * STEP
    low, high = -start, np.array(lattices[0][0].shape) - start
    ref = np.zeros(stop - start, dtype=bool)
    ref[tuple(slice(i, j) for i, j in zip(lo - start, hi - start))] = r.mask
    ref.setflags(write=False)
    origin = start * spacing

    def cost(grid):
        scale = 2 * np.prod(spacing) / (mass(r) + mass(grid))
        return scale * occupancy(grid, origin, spacing, ref.shape)

    scores = cost(a) - cost(b)
    linear_error = float(abs(scores[ref].sum() - gap))
    require(linear_error <= TOL, "Native linear objective mismatch")

    def endpoint(mask, family, phase):
        idx, checksum = changed_digest(ref, mask, start)
        verify_changes(ref, mask, idx, low, high, phase,
                       family in ("center", "center_aligned"),
                       family in ("aligned", "center_aligned"))
        new_r = evaluate.crop(mask, spacing, origin)
        if phase is not None:
            require(new_r.shape == r.shape and np.max(np.abs(np.subtract(new_r.origin, r.origin))) <= TOL,
                    "Changed shifted-record bounding box")
        score_a, score_b = exact_dice(new_r, a), exact_dice(new_r, b)
        margin = score_a - score_b
        error = float(abs(scores[mask].sum() - margin))
        require(error <= TOL, "Endpoint linear objective mismatch")
        return dict(gap=margin, a=score_a, b=score_b, n_changed=len(idx),
                    sha256=checksum, error=error)

    aligned = {side: endpoint(mask, "aligned", None)
               for side, mask in aligned_extremes(ref, scores, low, high)}
    amin, amax = aligned["low"]["gap"], aligned["high"]["gap"]
    require(amin - TOL <= gap <= amax + TOL, "Aligned containment failure")
    aligned_row = dict(case=events[0]["case"], label=name, gap=gap, raw_error=raw_error,
                       linear_error=linear_error, endpoints=aligned)
    for row in events:
        p = row["phase_eighths"]
        u, v, active, left = conditional_outer(ref, scores, low, high, p)
        volumes, _ = integer_masses(ref, p)
        fractions = occupancy(r, (start + (p / 8) * STEP) * spacing, STEP * spacing, volumes.shape)
        fraction_error = float(np.max(np.abs(fractions - volumes / 512)))
        require(fraction_error <= TOL, "Mismatch between integer archive and physical occupancy")
        lower, upper = max(u, row["joint_lo"]), min(v, row["joint_hi"])
        require(lower - TOL <= gap <= upper + TOL, "Native gap outside conditional bounds")
        row.update(dual_lo=u, dual_hi=v, outer_lo=lower, outer_hi=upper,
                   fraction_error=fraction_error, active_initial=active, active_final=left)
        endpoints = {key: {} for key in FAMILIES}
        for key, side, mask in run_extremes(ref, scores, p, lo[2] - start[2], hi[2] - 1 - start[2]):
            endpoints[key][side] = endpoint(mask, key, p)
        for key in FAMILIES:
            x = endpoints[key]["low"]["gap"]
            y = endpoints[key]["high"]["gap"]
            if key == "center_aligned":
                lower, upper = max(lower, amin), min(upper, amax)
            require(lower - TOL <= x <= gap + TOL and gap - TOL <= y <= upper + TOL,
                    f"Containment failure for {key}")
            lower, upper = x, y
        row["endpoints"] = endpoints
    return aligned_row


def work(task):
    root, case, records, rows, directory, identity = task
    target = directory / f"{case}.json"
    if target.exists():
        record = json.loads(target.read_bytes())
        require(record["identity"] == identity and record["case"] == case, "Stale shard")
        return case, len(rows)
    try:
        lattices = read_volumes(root, records)
        by_label = defaultdict(list)
        for row in rows:
            by_label[row["label"]].append(row)
        aligned = [evaluate_label(lattices, name, events) for name, events in by_label.items()]
        data = dict(case=case, identity=identity, inputs={role: item["sha256"]
                    for role, item in zip(ROLES, records)}, shifted=rows, aligned=aligned)
        temp = target.with_suffix(".tmp")
        temp.write_text(json.dumps(data, allow_nan=False, indent=1), encoding="utf8")
        temp.replace(target)
        return case, len(rows)
    except Exception as exc:
        raise RuntimeError(f"Failure in {case}") from exc


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--workers", type=int, choices=range(1, 7), default=6)
    parser.add_argument("--limit", type=int, help="Number of scans for a pilot only")
    parser.add_argument("--output", type=Path, default=HERE / "shards")
    args = parser.parse_args()
    root = args.archive.resolve()
    require(digest(HERE / "PROTOCOL.md") == PROTOCOL_SHA, "Protocol changed")
    for path, expected in HASHES.items():
        require(digest(root / path) == expected, f"Digest mismatch for {path}")
    sys.path.insert(0, str(root / "analysis"))
    import nibabel
    import scipy
    info = dict(input_hashes=HASHES, protocol=PROTOCOL_SHA, python=sys.version.split()[0],
                numpy=np.__version__, scipy=scipy.__version__, nibabel=nibabel.__version__,
                scripts={name: digest(HERE / name) for name in ("run_amos.py", "lattice.py")})
    identity = sha256(json.dumps(info, sort_keys=True).encode("utf8")).hexdigest()
    args.output.mkdir(exist_ok=True, parents=True)
    manifest = args.output / "run.json"
    if manifest.exists():
        require(json.loads(manifest.read_text())["identity"] == identity, "Use fresh output path")
    manifest.write_text(json.dumps(dict(identity=identity, **info), indent=2))
    files = {(r["case"], r["role"]): r for r in json.loads((root / "amos22_inputs.json").read_bytes())}
    files.update({(r["case"], r["model"]): r for r in json.loads((root / "amos22_predictions.json").read_bytes())})
    items = read_targets(root / "outputs/amos22_scores.csv")
    tasks = [(root, c, [files[c, role] for role in ROLES], [items[c][k] for k in sorted(items[c])],
              args.output, identity) for c in sorted(items)[:args.limit]]
    print(f"{identity}, {len(tasks)} scans with {args.workers} workers", flush=True)
    started = monotonic()
    with get_context("fork").Pool(args.workers) as pool:
        for i, (c, n) in enumerate(pool.imap_unordered(work, tasks), 1):
            print(f"{i:3d} {c} {n:2d} events {monotonic() - started:.1f}s elapsed", flush=True)
    print("Complete", flush=True)


if __name__ == "__main__":
    main()
