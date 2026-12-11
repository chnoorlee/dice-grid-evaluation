"""Retrieve and hash-check the pinned Mindboggle-101 volumetric snapshot."""

import argparse
import csv
from concurrent.futures import ThreadPoolExecutor
from hashlib import file_digest
from pathlib import Path
from time import sleep
from urllib.request import Request, urlopen


REVISION = "d7f19a94c8d93488d345bd36a3fa41ef39f8c589"
BASE = f"https://huggingface.co/datasets/MedOtter/Mindboggle-101/resolve/{REVISION}/"
MANIFEST = Path(__file__).resolve().parents[1] / "data" / "mindboggle_inputs.csv"
CHUNK = 4 * 1024 * 1024


def verified(path, size, sha256):
    """Return True when the file already matches its pinned size and digest."""
    if not path.is_file() or path.stat().st_size != size:
        return False
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest() == sha256


def fetch(root, row):
    """Download one manifest entry with retries and verify it before replacing the target."""
    target = root / row["relative_path"]
    size, sha256 = int(row["size_bytes"]), row["sha256"]
    if verified(target, size, sha256):
        return target
    target.parent.mkdir(parents=True, exist_ok=True)
    staged = target.with_suffix(target.suffix + ".part")
    for attempt in range(6):
        try:
            request = Request(BASE + row["relative_path"], headers={"User-Agent": "Mindboggle-grid-study"})
            with urlopen(request, timeout=120) as response, staged.open("wb") as stream:
                while True:
                    block = response.read(CHUNK)
                    if not block:
                        break
                    stream.write(block)
            if verified(staged, size, sha256):
                staged.replace(target)
                return target
            raise OSError(f"Checksum or size mismatch for {target}.")
        except OSError:
            if staged.exists():
                staged.unlink()
            if attempt == 5:
                raise
            sleep(2 ** attempt)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", default=Path("mindboggle/raw"), type=Path)
    parser.add_argument("--workers", default=8, type=int)
    args = parser.parse_args()
    with MANIFEST.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for target in pool.map(lambda row: fetch(args.root, row), rows):
            print(f"Verified {target}", flush=True)


if __name__ == "__main__":
    main()
