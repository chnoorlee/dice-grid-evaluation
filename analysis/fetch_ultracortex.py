"""Retrieve and hash-check the frozen UltraCortex inputs from OpenNeuro."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
from hashlib import file_digest
from pathlib import Path
from time import sleep
from urllib.request import Request, urlopen


MANIFEST = Path(__file__).resolve().parents[1] / "data" / "ultracortex_inputs.csv"
CHUNK = 4 * 1024 * 1024


def verified(path, size, sha256):
    if not path.is_file() or path.stat().st_size != size:
        return False
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest() == sha256


def fetch_range(url, start, end, size):
    request = Request(url, headers={"Range": f"bytes={start}-{end}",
                                    "User-Agent": "UltraCortex-reproducibility"})
    for attempt in range(4):
        try:
            with urlopen(request, timeout=45) as response:
                if response.status != 206 or response.headers.get("Content-Range") != f"bytes {start}-{end}/{size}":
                    raise OSError(f"Incorrect range response for {url}, {start}-{end}.")
                data = response.read()
            if len(data) != end - start + 1:
                raise OSError(f"Truncated range for {url}, {start}-{end}.")
            return data
        except OSError:
            if attempt == 3:
                raise
            sleep(2 ** attempt)


def fetch(root, row):
    target = root / row["relative_path"]
    size, sha256 = int(row["size_bytes"]), row["sha256"]
    if verified(target, size, sha256):
        return target
    target.parent.mkdir(parents=True, exist_ok=True)
    staged = target.with_suffix(".nii.part")
    with staged.open("wb") as stream:
        for start in range(0, size, CHUNK):
            stream.write(fetch_range(row["source_url"], start, min(size, start + CHUNK) - 1, size))
    if not verified(staged, size, sha256):
        raise OSError(f"OpenNeuro checksum or file size failed for {target}.")
    staged.replace(target)
    return target


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("build/external-data"))
    parser.add_argument("--role", choices=("both", "image", "expert"), default="both")
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    with MANIFEST.open(newline="", encoding="utf-8") as stream:
        rows = [row for row in csv.DictReader(stream) if args.role in ("both", row["role"])]
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for target in pool.map(lambda row: fetch(args.root, row), rows):
            print(f"Verified {target}", flush=True)


if __name__ == "__main__":
    main()
