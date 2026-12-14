"""Recompute paired hard-mask Dice over all publicly released endoscopy maps."""
from __future__ import annotations

import csv
import hashlib
import io
import json
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent
INPUT = ROOT / "Inputs"
PRED = INPUT / "compared_results"
OUT = ROOT / "results"
COUNTS = {"CVC-300": 60, "CVC-ClinicDB": 62, "CVC-ColonDB": 380,
          "ETIS-LaribPolypDB": 196, "Kvasir": 100}
SQUARE = (352, 256, 512)
STRIDES = (2, 4, 8, 16)
GRIDS = [("native", -1, -1), *((f"square_{s}", -1, -1) for s in SQUARE)]
GRIDS += [(f"stride_{k}", i, j) for k in STRIDES for i in range(k) for j in range(k)]


def write_csv(name, rows):
    """Write the results only after validation of all rows."""
    with (OUT / name).open("w", encoding="utf8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def file_hash(file):
    with file.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def binary(b):
    with Image.open(io.BytesIO(b)) as image:
        if image.mode == "1":
            return np.array(image, dtype=bool)
        if image.mode in ("RGB", "RGBA", "P"):
            rgb = np.array(image.convert("RGBA"))
            if not (np.array_equal(rgb[:, :, 0], rgb[:, :, 1])
                    and np.array_equal(rgb[:, :, 0], rgb[:, :, 2])
                    and np.all(rgb[:, :, 3] == 255)):
                raise ValueError("Not opaque grayscale")
            a = rgb[:, :, 0]
        elif image.mode == "L":
            a = np.asarray(image)
        else:
            raise ValueError(f"Unsupported image mode {image.mode}")
        # Explicit 0/1 storage only. A constant value of 1 alone is ambiguous.
        return (a == 1) if a.max() == 1 and a.min() == 0 else (a >= 128)


def reference_names(archive, dataset):
    names = {}
    for entry in archive.namelist():
        p = Path(entry)
        if (p.parts[:-1] == ("TestDataset", dataset, "masks")
                and not p.name.startswith(".") and p.suffix.lower() == ".png"):
            if p.stem.lower() in names:
                raise ValueError("Ambiguous reference ID")
            names[p.stem.lower()] = entry
    if len(names) != COUNTS[dataset]:
        raise ValueError(f"Unexpected number of references for {dataset} = {len(names)}")
    return names


def model_paths(dataset):
    sources = {}
    for method in sorted(p for p in PRED.iterdir() if p.is_dir()):
        names = {}
        for p in sorted((method / dataset).glob("*.png")):
            if p.stem.lower() in names:
                raise ValueError(f"Ambiguous ID within {method.name}")
            names[p.stem.lower()] = p
        sources[method.name] = names
    if "GT" not in sources or len(sources) < 3:
        raise ValueError("Missing comparison folders")
    return sources


def lattice_counts(a):
    """Each pair of index residues is exactly one distinct center pattern."""
    if a.dtype != bool:
        raise TypeError("Expected a binary mask")
    rows, cols = a.shape
    # Pad once with zeros, then sum the stride-16 counts modulo successively smaller strides.
    k = STRIDES[-1]
    padded = np.pad(a, ((0, (-rows) % k), (0, (-cols) % k)))
    residues = padded.reshape(padded.shape[0] // k, k, -1, k).sum((0, 2), dtype=np.int64)
    out = [np.array([residues.sum()])]
    for side in SQUARE:
        centers = 2 * np.arange(side) + 1
        i = (centers * rows) // (2 * side)
        j = (centers * cols) // (2 * side)
        out.append(np.array([np.count_nonzero(a[np.ix_(i, j)])]))
    for step in STRIDES:
        out.append(residues.reshape(k // step, step, k // step, step).sum((0, 2)).ravel())
    return np.concatenate(out)


def decode_one(archive, references, sources, case, dataset, log, problems):
    raw = archive.read(references[case])
    ref = binary(raw)
    a = lattice_counts(ref)
    if not a[0]:
        raise ValueError("Empty native reference")
    metadata = {"set": dataset, "id": case, "height": ref.shape[0], "width": ref.shape[1],
                "reference_sha256": hashlib.sha256(raw).hexdigest()}
    scores = {}
    for method, names in sources.items():
        if case not in names:
            continue
        data = names[case].read_bytes()
        metadata[method + "_sha256"] = hashlib.sha256(data).hexdigest()
        try:
            mask = binary(data)
            if mask.shape != ref.shape:
                raise ValueError(f"Size mismatch {mask.shape} versus {ref.shape}")
        except ValueError as exc:
            problems[method].append(f"{case} {exc}")
            continue
        if method == "GT":
            metadata["gt_changed_pixels"] = np.count_nonzero(ref != mask)
            continue
        d = a + lattice_counts(mask)
        both = lattice_counts(ref & mask)
        s = np.divide(2 * both, d, out=np.ones(len(d)), where=d != 0)
        if not (np.all((s >= 0) & (s <= 1)) and s[0] ==
                2 * np.count_nonzero(ref & mask) / (ref.sum() + mask.sum())):
            raise ValueError("Dice validation failed")
        scores[method] = (s, d, both)
    log.append(metadata)
    return a, scores


def compute():
    lock = json.loads((ROOT / "LOCK.json").read_text(encoding="utf8"))
    if file_hash(ROOT / "PROTOCOL.md") != lock["sha256"].lower():
        raise ValueError("Protocol digest mismatch")
    OUT.mkdir(exist_ok=True)
    receipt = {"inputs": {n: file_hash(INPUT / n) for n in ("TestDataset.zip", "compared_results.rar")},
               "datasets": {}, "protocol": lock}
    input_manifest = json.loads((ROOT / "SOURCES.json").read_text(encoding="utf8"))
    if receipt["inputs"] != {k: v["sha256"] for k, v in input_manifest.items()}:
        raise ValueError("Input file digest mismatch")
    write_csv("grids.csv", [dict(index=n, kind=g[0], row=g[1], col=g[2]) for n, g in enumerate(GRIDS)])
    with zipfile.ZipFile(INPUT / "TestDataset.zip") as archive:
        for dataset in sorted(COUNTS):
            reference = reference_names(archive, dataset)
            sources = model_paths(dataset)
            cases = sorted(reference)
            problems = defaultdict(list)
            for method, names in sources.items():
                if names.keys() != reference.keys():
                    problems[method].append({"extra": sorted(names.keys() - reference.keys()),
                                             "missing": sorted(reference.keys() - names.keys())})
            rows, counts, score_dicts = [], [], []
            for case in cases:
                a, scores = decode_one(archive, reference, sources, case, dataset, rows, problems)
                counts.append(a)
                score_dicts.append(scores)
            valid = sorted(set(sources) - {"GT"} - problems.keys())
            if len(valid) < 2:
                raise ValueError(f"Insufficient complete methods in {dataset}. {problems}")
            out = np.array([[s[m][0] for m in valid] for s in score_dicts])
            den = np.array([[s[m][1] for m in valid] for s in score_dicts])
            intersections = np.array([[s[m][2] for m in valid] for s in score_dicts])
            if out.shape != (len(cases), len(valid), len(GRIDS)):
                raise ValueError(f"Unexpected shape {out.shape}")
            hashes = Counter(r["reference_sha256"] for r in rows)
            identical = [(a, b) for a in valid for b in valid if a < b
                         and all(r[a+"_sha256"] == r[b+"_sha256"] for r in rows)]
            if identical:
                raise ValueError(f"Identical methods, investigate before scoring {identical}")
            changed = [r["gt_changed_pixels"] for r in rows if r.get("gt_changed_pixels")]
            receipt["datasets"][dataset] = dict(
                methods=valid, frames=len(cases), exclusions=problems,
                duplicate_reference_files=sum(n - 1 for n in hashes.values()), identical_methods=identical,
                reference_differences=len(changed), changed_pixels=int(sum(changed)))
            keys = sorted(set().union(*(r.keys() for r in rows)))
            write_csv(f"{dataset}_inputs.csv", [dict.fromkeys(keys, "") | r for r in rows])
            np.savez_compressed(OUT / f"{dataset}.npz", cases=cases, methods=valid,
                                scores=out, counts=counts, den=den, intersections=intersections)
            print(dataset, receipt["datasets"][dataset], flush=True)
    (OUT / "receipt.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf8")


if __name__ == "__main__":
    compute()
