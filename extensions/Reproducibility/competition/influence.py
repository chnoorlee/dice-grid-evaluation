"""Additional post hoc diagnostics on duplicated entries and leave-one-out stability."""
import csv
import io
import json
import zipfile
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image

from analyze import CUT, GROUP, STRESS_IDS, TOL, decisions, top_names, winners
from masks import COUNTS, GRIDS, INPUT, OUT, ROOT, file_hash, write_csv
from robustness import CLINIC, comparison, digest

TOP_SET = "CVC-300"


def decoded_hashes():
    with (OUT / "image_hashes.csv").open(encoding="utf8", newline="") as fh:
        indexed = {(r["set"], r["case"]): r for r in csv.DictReader(fh)}
    with zipfile.ZipFile(INPUT / "TestDataset.zip") as z:
        for name in z.namelist():
            f = Path(name)
            if (len(f.parts) != 4 or f.parts[0] != "TestDataset" or f.parts[2] != "images"
                    or f.name.startswith(".") or f.suffix.lower() not in (".png", ".jpg", ".jpeg")):
                continue
            key = (f.parts[1], f.stem.lower())
            r = indexed[key]
            data = z.read(name)
            if digest(data) != r["image"]:
                raise ValueError("Image SHA mismatch")
            with Image.open(io.BytesIO(data)) as im:
                r["decoded_rgb"] = digest(str(im.size).encode("ascii") + im.convert("RGB").tobytes())
    if not all(r.get("decoded_rgb") for r in indexed.values()):
        raise ValueError("Failed to match image")
    write_csv("image_groups.csv", list(indexed.values()))
    print("Distinct image files and decoded images")
    for dataset in [*sorted(COUNTS), "all"]:
        group = [r for (d, _), r in indexed.items() if d == dataset or dataset == "all"]
        print(dataset, len({r["image"] for r in group}), len({r["decoded_rgb"] for r in group}))
    return indexed


def individual(dataset, scores, cases, models, den, counts):
    cols = GROUP["stride_16"]
    all_cols = np.r_[0, cols]
    data = scores[:, :, all_cols]
    n = data.shape[0]
    i, j = np.triu_indices(len(models), k=1)
    orig = data.mean(axis=0).T
    d = orig[:, i] - orig[:, j]
    ranks = winners(orig)
    strict = (d[0] > CUT) & (d[1:] < -CUT) | (d[0] < -CUT) & (d[1:] > CUT)
    sw = np.any(ranks[1:] != ranks[:1], axis=1)
    hits, wins = np.zeros_like(strict, dtype=int), np.zeros_like(sw, dtype=int)
    leave = []
    for ix, case in enumerate(cases):
        means = np.delete(data, ix, axis=0).mean(axis=0).T
        m = means[:, i] - means[:, j]
        top = winners(means)
        new = (m[0] > CUT) & (m[1:] < -CUT) | (m[0] < -CUT) & (m[1:] > CUT)
        same = strict & new & (np.sign(m[:1]) == np.sign(d[:1]))
        changed = np.any(top[1:] != top[:1], axis=1)
        exact_top = sw & np.all(top[1:] == ranks[1:], axis=1) & np.array_equal(top[0], ranks[0])
        hits += same
        wins += exact_top
        leave.append(dict(set=dataset, omitted=case, n=n-1, strict_total=new.sum(),
                          strict_held=same.sum(), strict_other=new.sum()-same.sum(),
                          top_total=changed.sum(), top_held=exact_top.sum(),
                          top_other=changed.sum()-exact_top.sum()))
    events = []
    for x, y in np.argwhere(strict):
        g = cols[x]
        events.append(dict(set=dataset, type="strict", grid=g, row=GRIDS[g][1], col=GRIDS[g][2],
                           a=models[i[y]], b=models[j[y]], native=d[0, y], sampled=d[1+x, y],
                           held=hits[x, y], deletions=n))
    for x in np.flatnonzero(sw):
        g = cols[x]
        a, b = top_names(ranks[0], models), top_names(ranks[1+x], models)
        events.append(dict(set=dataset, type="top", grid=g, row=GRIDS[g][1], col=GRIDS[g][2],
                           a=a, b=b, native="", sampled="", held=wins[x], deletions=n))
    if dataset == CLINIC:
        results = []
        for convention, sample in [
            ("one", data),
            ("zero", np.where(den[:, :, all_cols] == 0, 0, data)),
            ("omit_offset", data[:, :, (counts[:, all_cols] > 0).all(axis=0)])
        ]:
            mu = sample.mean(axis=0).T
            margin = mu[:, i] - mu[:, j]
            results.append(dict(rule=convention, grids=len(margin)-1,
                                **decisions(margin[0], margin[1:], axis=None)))
        write_csv("empty_rule.csv", results)
    return leave, events


def equal_weight_detail(dataset, scores, models):
    i, j = np.triu_indices(len(models), k=1)
    means = scores.mean(axis=0)
    origin = means[i, 0] - means[j, 0]
    rows = []
    for kind in STRESS_IDS:
        avg = means[:, GROUP[kind]].mean(axis=1)
        d = avg[i] - avg[j]
        rev = ((d > TOL) & (origin < -TOL)) | ((d < -TOL) & (origin > TOL))
        for p, (u, v) in enumerate(zip(i, j, strict=True)):
            rows.append(dict(set=dataset, family=kind, a=models[u], b=models[v],
                             native=origin[p], mean=d[p], raw=int(rev[p]), error=abs(d[p]-origin[p])))
    return rows


def run():
    lock = json.loads((ROOT / "INFLUENCE_LOCK.json").read_text(encoding="utf8"))
    if file_hash(ROOT / "INFLUENCE.md") != lock["sha256"].lower():
        raise ValueError("Post hoc plan changed")
    groups = decoded_hashes()
    image_checks, native_checks, by_frame, unique, equal = [], [], [], [], []
    for dataset in sorted(COUNTS):
        with np.load(OUT / f"{dataset}.npz", allow_pickle=False) as f:
            cases, models, scores = f["cases"], f["methods"], f["scores"]
            frame_groups = defaultdict(list)
            for ix, case in enumerate(cases):
                frame_groups[groups[(dataset, case)]["image"]].append(ix)
            reduced = np.stack([scores[idx].mean(axis=0) for idx in frame_groups.values()])
            summary, native = comparison(dataset, models, scores, reduced)
            image_checks.extend(summary)
            native_checks.extend(native)
            if dataset in (CLINIC, TOP_SET):
                leave, events = individual(dataset, scores, cases, models, f["den"], f["counts"])
                by_frame.extend(leave)
                unique.extend(events)
            equal.extend(equal_weight_detail(dataset, scores, models))
    write_csv("image_weight.csv", image_checks)
    write_csv("image_native.csv", native_checks)
    write_csv("influence.csv", by_frame)
    write_csv("events.csv", unique)
    write_csv("equal.csv", equal)


if __name__ == "__main__":
    run()

