"""Identify the fixed SOOP sample without fetching any image data."""

import csv
from hashlib import sha256
from io import BytesIO, StringIO
import json
from pathlib import Path
import re
import tarfile

import requests

HERE = Path(__file__).resolve().parent
PREFIX = "SOOP-20261213/"
REV = "a62344db73f18f384a95b452f4a1a423087e059b"
URL = f"https://codeload.github.com/OpenNeuroDatasets/ds004889/tar.gz/{REV}"
SIZE = 256


def write_csv(name, rows):
    stream = StringIO(newline="")
    w = csv.DictWriter(stream, fieldnames=rows[0], lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
    write_once(name, stream.getvalue().encode("utf8"))


def write_once(name, raw):
    path = HERE / name
    if path.exists() and path.read_bytes() != raw:
        raise ValueError(f"Inconsistent with existing {name}")
    if not path.exists():
        path.write_bytes(raw)


def sample():
    response = requests.get(URL, timeout=(15, 90))
    response.raise_for_status()
    records = {}
    with tarfile.open(fileobj=BytesIO(response.content), mode="r:gz") as source:
        if source.pax_headers.get("comment") != REV:
            raise ValueError("Unexpected release tree")
        for entry in source:
            if not entry.issym():
                continue
            path = entry.name.split("/", 1)[-1]
            case = path.split("/")[-1].split("_")[0]
            if not re.fullmatch(r"sub-\d+", case):
                continue
            paths = {
                f"{case}/dwi/{case}_rec-TRACE_dwi.nii.gz": "TRACE",
                f"{case}/dwi/{case}_rec-ADC_dwi.nii.gz": "ADC",
                f"derivatives/lesion_masks/{case}/dwi/{case}_space-TRACE_desc-lesionAcute_mask.nii.gz": "mask",
            }
            if path not in paths:
                continue
            info = re.fullmatch(
                r"SHA256E-s(\d+)--([a-f0-9]{64})\.nii\.gz", entry.linkname.split("/")[-1]
            )
            if info is None:
                raise ValueError(f"Unrecognized annex key in {path}")
            role = paths[path]
            record = records.setdefault(case, {})
            if role in record:
                raise ValueError(f"Duplicate entry in {case}")
            record[role] = dict(case=case, role=role, path=path, size=int(info[1]), sha256=info[2])

    order = sorted(
        (sha256((PREFIX + k).encode()).hexdigest(), k) for k, v in records.items() if len(v) == 3
    )
    if len(order) != 1451:
        raise ValueError(f"Unexpected count {len(order)}")
    cohort = [dict(rank=i, case=k, key=h) for i, (h, k) in enumerate(order, start=1)]
    manifest = [records[k][r] for _, k in order[:SIZE] for r in ("TRACE", "ADC", "mask")]
    write_csv("cohort.csv", cohort)
    write_csv("selection.csv", cohort[:SIZE])
    write_csv("manifest.csv", manifest)
    files = ("PROTOCOL.md", "select_cases.py", "cohort.csv", "selection.csv", "manifest.csv")
    lock = {f: sha256((HERE / f).read_bytes()).hexdigest() for f in files}
    write_once("LOCK.json", json.dumps(dict(revision=REV, sha256=lock), indent=2).encode())
    print(len(manifest), sum(r["size"] for r in manifest))


if __name__ == "__main__":
    sample()
