"""Compute independent SOOP scores in the locked QC order. See PROTOCOL.md."""

import csv
import itertools
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
RES = HERE / "results"
OLD = ROOT.parent / "advance_20261212"
OUT = ROOT / "private/predictions"
sys.path.insert(0, str(HERE / "geometry"))
from sample import MODELS, sha
from score import classification, count_hits, counts, dice, midpoint, unpack, write, RULES
from polyhedron import clipped_dice


def eligible():
    with (ROOT / "soopdata/qc.csv").open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    if len(set(r["case"] for r in rows)) != len(rows) or len(rows) > 256:
        raise ValueError("Unexpected cohort size or duplicate rows")
    return [r["case"] for r in rows if r["eligible"] == "1"], len(rows) == 256


def old_cases():
    audit = OLD / "geometry/results/input_audit.json"
    checks = json.loads((OLD / "private/testout/hashes.json").read_text())
    old = [r for r in json.loads(audit.read_text()) if r["center"] == 2]
    if len(old) != 52 or set(checks) != {r["case"] for r in old}:
        raise ValueError("Invalid development set")
    for m in old:
        path = OLD / "private/testout" / (m["case"] + ".npz")
        if sha(path) != checks[m["case"]]:
            raise ValueError(path.name)
        yield m, path


def external(case):
    record = json.loads((OUT / (case + ".json")).read_text())
    path = OUT / (case + ".npz")
    if record["meta"]["case"] != case or sha(path) != record["sha256"]:
        raise ValueError(case)
    return record["meta"], path


def evaluate(meta, bundle):
    ref = unpack(bundle, "ref", meta["Nshape"])
    size = int(ref.sum())
    n, w = np.array(meta["N"]), np.array(meta["W"])
    transform = np.linalg.inv(w) @ n
    centers = np.ascontiguousarray(np.argwhere(ref) @ transform[:3, :3].T + transform[:3, 3])
    rows, masks = {}, {}
    for name in MODELS:
        key = name + "_avg"
        is_w = name.endswith("W")
        pred = unpack(bundle, key, meta[name[1] + "shape"])
        masks[name] = pred
        g = w if is_w else n
        phys = clipped_dice(pred, g, ref, n)
        back = clipped_dice(ref, n, pred, g)
        if not (0 <= phys <= 1 + 1e-9 and abs(phys - back) <= 1e-7):
            raise ArithmeticError((meta["case"], name, phys, back))
        row = dict(
            case=meta["case"],
            model=name,
            angle=meta["angle"],
            ref_ml=meta["ml"],
            ref_count=size,
            pred_count=np.count_nonzero(pred),
            pred_ml=np.count_nonzero(pred) * abs(np.linalg.det(g[:3, :3])) / 1000,
            physical=phys,
            reverse=back,
        )
        native_pts = None if is_w else np.argwhere(pred)
        for k in RULES:
            pts = bundle[key + "_" + k] if is_w else native_pts
            m, h, out = counts(pts, ref)
            row.update({k: dice(size, m, h), k + "_count": m, k + "_hit": h, k + "_outside": out})
        if is_w:
            if count_hits(centers, np.zeros((1, 3)), pred) != row["near_hit"]:
                raise ArithmeticError("Independent center hit mismatch")
        elif not all(row[k] == phys for k in RULES):
            raise ArithmeticError("Native grid mismatch")
        row["mid8"] = midpoint(ref, n, pred, w, 8) if is_w else phys
        row["mid16"] = ""
        rows[name] = row
    refine = {k for k, v in rows.items() if abs(v["mid8"] - v["physical"]) > 0.001}
    for a, b in itertools.combinations(MODELS, 2):
        if classification(rows[a]["physical"] - rows[b]["physical"]) != classification(
            rows[a]["mid8"] - rows[b]["mid8"]
        ):
            refine.update([a, b])
    for k in refine:
        if k.endswith("W"):
            rows[k]["mid16"] = midpoint(ref, n, masks[k], w, 16)
    return list(rows.values())


def run():
    done = {}
    while True:
        cases, complete = eligible()
        if not set(done).issubset(cases):
            raise ValueError("Changed eligibility")
        for case in cases:
            if case in done or not (OUT / (case + ".json")).exists():
                continue
            try:
                meta, path = external(case)
            except json.JSONDecodeError:
                time.sleep(1)
                meta, path = external(case)
            with np.load(path) as bundle:
                done[case] = evaluate(meta, bundle)
            print("Scored", len(done), case, flush=True)
        if complete and len(done) == len(cases):
            break
        time.sleep(2)
    write(RES / "scores.csv", [row for case in cases for row in done[case]])
    (RES / "prediction_hashes.json").write_text(
        json.dumps({s: sha(OUT / (s + ".npz")) for s in cases}, indent=2)
    )


if __name__ == "__main__":
    run()
