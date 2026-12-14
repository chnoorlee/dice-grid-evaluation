"""Check file and canonical intensity identities for study CT images."""
import csv
import hashlib
import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import nibabel as nib
import numpy as np

AMOS = Path(os.getenv("AMOS_ROOT", "../media_amos2022"))
PRIVATE = Path("private")
RESULTS = Path("results")
AMOS_LOCK = "9cdbf50f0cf33c3b7b449a82f1c87afa086067f84c1844f4a00e4a8057a1e6bf"


def digest(path, name="sha256"):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, name).hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def json_text(data):
    return json.dumps(data, indent=2, sort_keys=True, allow_nan=False) + "\n"


def amos_lock():
    lock = AMOS / "amos22_lock.json"
    require(digest(lock) == AMOS_LOCK, "Unexpected upstream AMOS22 lock")
    return json.loads(lock.read_text())


def fingerprint(path):
    image = nib.as_closest_canonical(nib.load(path))
    x = np.ascontiguousarray(image.dataobj, dtype="<f4")
    require(x.ndim == 3 and np.isfinite(x).all(), f"Invalid CT data in {path.name}")
    x[x == 0] = 0  # Normalize IEEE signed zeros.
    h = hashlib.sha256(np.asarray(x.shape, dtype="<i8").tobytes())
    h.update(memoryview(x).cast("B"))
    return {"ras_shape": "x".join(map(str, x.shape)), "ras_float32_sha256": h.hexdigest()}


def process_amos(row):
    p = AMOS / "raw" / row["path"]
    require(digest(p) == row["sha256"], f"Changed CT {row['case']}")
    return dict(case=row["case"], sha256=row["sha256"], **fingerprint(p))


def amos_manifest():
    manifest = AMOS / "amos22_inputs.json"
    require(amos_lock()["input_manifest_sha256"] == digest(manifest), "Changed AMOS22 manifest")
    images = sorted((r for r in json.loads(manifest.read_text()) if r["role"] == "image"), key=lambda r: r["case"])
    require(len(images) == len({r["case"] for r in images}) == 300, "Incomplete AMOS22 manifest")
    return images


def crosscheck(flare):
    with (RESULTS / "amos.csv").open() as f:
        amos = list(csv.DictReader(f))
    require([(r["case"], r["sha256"]) for r in amos] == [(r["case"], r["sha256"]) for r in amos_manifest()],
            "Incomplete or changed AMOS22 fingerprints")
    report = {}
    for k in ("sha256", "ras_float32_sha256"):
        a, b = ({x[k] for x in rows} for rows in (amos, flare))
        report[k] = dict(amos_unique=len(a), flare_unique=len(b), cross_matches=sorted(a & b))
        require(len(b) == len(flare) and not (a & b), f"Investigate match {k} before proceeding")
    (RESULTS / "overlap.json").write_text(json_text(report))
    return report


if __name__ == "__main__":
    RESULTS.mkdir(exist_ok=True)
    with ProcessPoolExecutor(max_workers=6) as pool, (RESULTS / "amos.csv").open("w") as f:
        writer = csv.DictWriter(f, fieldnames=["case", "sha256", "ras_shape", "ras_float32_sha256"])
        writer.writeheader()
        for i, row in enumerate(pool.map(process_amos, amos_manifest()), 1):
            writer.writerow(row)
            if i % 25 == 0:
                f.flush()
                print(i, "AMOS22 CTs verified", flush=True)
