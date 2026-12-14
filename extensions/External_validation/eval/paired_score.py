"""Score cached primary-pair masks, checking all paired inputs against the final QC."""

import csv
import itertools
import json
import time

import numpy as np
from audit import RES, ROOT, unpack, write, sha, clipped_dice, count_hits, dice
from decision import compare
from enclose import decide
from scipy.ndimage import affine_transform

SRC = ROOT / "private/pairs"
EXTRA = ROOT / "soop_extra"


def nearest(a, w, r, n):
    # Calculate foreground on the infinite N lattice, restricting work to the covering box.
    corners = np.array(list(itertools.product(*[(-0.5, d - 0.5) for d in a.shape])))
    m = np.linalg.solve(n, w)
    limits = corners @ m[:3, :3].T + m[:3, 3]
    low = np.floor(limits.min(0)).astype(int)
    high = np.ceil(limits.max(0)).astype(int)
    m = np.linalg.solve(w, n)
    shift = m[:3, 3] + m[:3, :3] @ low
    out = affine_transform(
        a,
        m[:3, :3],
        offset=shift,
        output_shape=tuple(high - low + 1),
        order=0,
        mode="grid-constant",
    )
    size = np.count_nonzero(out)
    centers = np.argwhere(r)
    loc = centers - low
    valid = ((loc >= 0) & (loc < out.shape)).all(axis=1)
    hits = out[tuple(loc[valid].T)].sum()
    if (
        count_hits(np.ascontiguousarray(centers @ m[:3, :3].T + m[:3, 3]), np.zeros((1, 3)), a)
        != hits
    ):
        raise ArithmeticError("Independent center count")
    return dice(len(centers), size, hits)


def evaluate(meta, z):
    r = unpack(z, "ref", meta["Nshape"])
    brain = unpack(z, "brain", meta["Nshape"])
    n, w = np.array(meta["N"]), np.array(meta["W"])
    vn, vw = [abs(np.linalg.det(g[:3, :3])) / 1000 for g in (n, w)]
    rows = []
    for mode in ("raw", "brain"):
        a = unpack(z, mode + "_UW", meta["Wshape"])
        b = unpack(z, mode + "_PN", meta["Nshape"])
        p = clipped_dice(a, w, r, n)
        q = clipped_dice(b, n, r, n)
        reverse = clipped_dice(r, n, a, w)
        if not abs(p - reverse) <= 1e-7:
            raise ArithmeticError("Clipping disagreement")
        sampled = nearest(a, w, r, n)
        gap, fallback = compare(r, n, a, w, b, "hybrid")
        interval = decide(r, n, a, w, b)
        rows.append(
            dict(
                case=meta["case"],
                mode=mode,
                ref_ml=vn * r.sum(),
                brain_ml=vn * brain.sum(),
                UW_ml=vw * a.sum(),
                PN_ml=vn * b.sum(),
                UW=p,
                PN=q,
                reverse=reverse,
                sampled_UW=sampled,
                physical=p - q,
                near=sampled - q,
                hybrid=gap,
                fallback=int(fallback),
                bound_low=interval["low"],
                bound_high=interval["high"],
                bound_decision=interval["decision"],
                bound_fallback=interval["fallback"],
            )
        )
    return rows


def run():
    rows = []
    done = {}
    digests = {}
    while True:
        with (EXTRA / "qc.csv").open(newline="") as f:
            qc = list(csv.DictReader(f))
        subjects = [r["case"] for r in qc if r["eligible"] == "1"]
        for case in subjects:
            marker = SRC / (case + ".json")
            if case in done or not marker.exists():
                continue
            record = json.loads(marker.read_text())
            path = SRC / (case + ".npz")
            if record["meta"]["case"] != case or sha(path) != record["digest"]:
                raise ValueError(case)
            with np.load(path) as z:
                rows.extend(evaluate(record["meta"], z))
            done[case] = record["meta"]
            digests[case] = record["digest"]
            print(len(done), case, flush=True)
        if (
            len(qc) == 96
            and len(done) == len(subjects)
            and (RES / "paired_hashes.json").exists()
            and (EXTRA / "input_audit.json").exists()
        ):
            if digests != json.loads((RES / "paired_hashes.json").read_text()):
                raise ValueError("Inconsistent prediction hashes")
            if subjects != list(done) or list(done.values()) != json.loads(
                (EXTRA / "input_audit.json").read_text()
            ):
                raise ValueError("Mismatched inputs")
            break
        time.sleep(3)
    write(RES / "paired.csv", rows)


if __name__ == "__main__":
    run()
