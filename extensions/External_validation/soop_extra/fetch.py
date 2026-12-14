"""Resume the frozen S3 transfer. A verified file appears atomically."""

import csv
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
import re
import threading
import time

import requests

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent / "private" / "soop_extra"
URL = "https://s3.amazonaws.com/openneuro.org/ds004889/"
LOCAL = threading.local()


def fetch(row):
    case, role = row["case"], row["role"]
    if not re.fullmatch(r"sub-\d+", case) or role not in {"ADC", "TRACE", "mask"}:
        raise ValueError("Unknown file")
    out = ROOT / case / f"{role}.nii.gz"
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists() and sha256(out.read_bytes()).hexdigest() == row["sha256"]:
        return True
    if not hasattr(LOCAL, "session"):
        LOCAL.session = requests.Session()
    for attempt in range(6):
        try:
            response = LOCAL.session.get(URL + row["path"], timeout=(10, 60))
            response.raise_for_status()
            raw = response.content
            if len(raw) != int(row["size"]) or sha256(raw).hexdigest() != row["sha256"]:
                raise ValueError(f"Unexpected annex size/hash: {len(raw)}")
            temp = out.with_suffix(".part")
            temp.write_bytes(raw)
            temp.replace(out)
            return True
        except (requests.RequestException, ValueError) as exc:
            print(case, role, attempt + 1, type(exc).__name__, flush=True)
            time.sleep(min(2**attempt, 16))
    return False


def main():
    for name, expected in json.loads((HERE / "LOCK.json").read_text())["sha256"].items():
        if sha256((HERE / name).read_bytes()).hexdigest() != expected:
            raise ValueError(f"Lock mismatch on {name}")
    with (HERE / "manifest.csv").open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    failures = []
    with ThreadPoolExecutor(max_workers=14) as pool:
        for i, ok in enumerate(pool.map(fetch, rows), start=1):
            if not ok:
                failures.append(rows[i - 1]["path"])
            if i % 24 == 0:
                print(i, len(rows), len(failures), "failed", flush=True)
    if failures:
        raise RuntimeError(failures)


if __name__ == "__main__":
    main()
