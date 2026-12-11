"""Recover the selected public inputs and archived hard predictions, verifying SHA-256."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
import struct
import tarfile
from urllib.request import Request, urlopen
import zlib

PROJECT = Path(__file__).resolve().parents[2]
LEDGERS = PROJECT / "outputs/amos22_run"
TARGETS = ["amos_" + n for n in "0011 0014 0030 0043 0132 0142 0157 0167 0398".split()]
URL = "https://zenodo.org/records/7262581/files/amos22.zip"
ARCHIVE_SIZE = 24234336519
WEIGHT_URLS = {
    "totalseg": "https://github.com/wasserth/TotalSegmentator/releases/download/v2.0.0-weights/Dataset297_TotalSegmentator_total_3mm_1559subj.zip",
    "swin": "https://github.com/Project-MONAI/MONAI-extra-test-data/releases/download/0.8.1/swin_unetr.small_5000ep_f24_lr2e-4_pretrained.pt",
}


def fetch_weights(cache, lock):
    for model, url in WEIGHT_URLS.items():
        dest = cache / "weights" / url.rsplit("/", 1)[-1]
        expected = lock[model + "_checkpoint_sha256"]
        if dest.is_file() and sha256(dest.read_bytes()).hexdigest() == expected:
            continue
        req = Request(url, headers={"User-Agent": "AMOS22-replay"})
        with urlopen(req, timeout=120) as response:
            data = response.read()
        if sha256(data).hexdigest() != expected:
            raise ValueError(f"Checkpoint differs from frozen {model} asset")
        dest.parent.mkdir(parents=True, exist_ok=True)
        tmp = dest.with_suffix(".partial")
        tmp.write_bytes(data)
        tmp.replace(dest)


def persist(path, data, record):
    if len(data) != record["bytes"] or sha256(data).hexdigest() != record["sha256"]:
        raise ValueError(f"Frozen source mismatch for {path.name}")
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".partial")
    temporary.write_bytes(data)
    temporary.replace(path)


def fetch_input(root, record, entry, end):
    path = root / "raw" / record["path"]
    if path.exists() and sha256(path.read_bytes()).hexdigest() == record["sha256"]:
        return
    start = entry["offset"]
    for part in range(3):
        try:
            req = Request(
                f"{URL}?download=1&member={start}&attempt={part}",
                headers={"Range": f"bytes={start}-{end - 1}", "Accept-Encoding": "identity"},
            )
            with urlopen(req, timeout=120) as response:
                if (
                    response.status != 206
                    or response.headers.get("Content-Range") != f"bytes {start}-{end - 1}/{ARCHIVE_SIZE}"
                ):
                    raise ValueError(f"Server did not provide the requested archive interval for {path.name}")
                raw = response.read(end - start + 1)
            if len(raw) != end - start or raw[:4] != b"PK\x03\x04":
                raise ValueError("Truncated archive range or invalid local file header")
            namesize, extra = struct.unpack_from("<HH", raw, 26)
            if raw[30 : 30 + namesize].decode() != entry["path"]:
                raise ValueError("Unexpected archive member")
            off = 30 + namesize + extra
            packed = raw[off : off + entry["compressed"]]
            data = zlib.decompress(packed, -15) if entry["method"] == 8 else packed
            if zlib.crc32(data) != entry["crc"]:
                raise ValueError("ZIP CRC mismatch")
            persist(path, data, record)
            print("verified", path.name, record["role"], flush=True)
            return
        except (OSError, ValueError) as error:
            print(record["case"], record["role"], repr(error), flush=True)
            if part == 2:
                raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("--cases", nargs="+", default=TARGETS)
    parser.add_argument(
        "--weights", action="store_true", help="Fetch and verify both public release checkpoints."
    )
    args = parser.parse_args()
    cases = set(args.cases)
    source_hashes = {
        "amos22_lock.json": "9cdbf50f0cf33c3b7b449a82f1c87afa086067f84c1844f4a00e4a8057a1e6bf",
        "amos22_inputs.json": "7029d28c26e7b4e266dd9aeaaaedd3097c3219eea5268912c064049b12ac5aae",
        "amos22_predictions.json": "d0640fe7795309c41baa5eb753cf3458f6818c530ac04d1b95b75c87b66181e3",
        "amos22_scores.csv": "5857a6bbfe518f8cda3a6d5d772e3bce367ae1dd61d72c414a57604ddade9e36",
    }
    for name, checksum in source_hashes.items():
        if sha256((LEDGERS / name).read_bytes()).hexdigest() != checksum:
            raise ValueError(f"Archived project artifact changed: {name}")
    lock = json.loads((LEDGERS / "amos22_lock.json").read_bytes())
    if args.weights:
        fetch_weights(args.cache, lock)
    records = json.loads((LEDGERS / "amos22_inputs.json").read_bytes())
    if cases.difference(r["case"] for r in records):
        parser.error("Unknown case requested")
    predictions = {
        "predictions/" + r["path"]: r
        for r in json.loads((LEDGERS / "amos22_predictions.json").read_bytes())
        if r["case"] in cases
    }
    with tarfile.open(PROJECT / "submission/AMOS22_native_predictions.tar.gz", "r:gz") as tar:
        for member in tar:
            if member.name in predictions:
                persist(
                    args.cache / member.name, tar.extractfile(member).read(), predictions.pop(member.name)
                )
    if predictions:
        raise ValueError("Archive is missing selected predictions")
    idx = json.loads((LEDGERS / "official_zip_index.json").read_bytes())
    ranges = {e["path"]: (e, n["offset"]) for e, n in zip(idx, idx[1:])}
    tasks = sorted((r for r in records if r["case"] in cases), key=lambda r: (r["case"], r["role"]))
    with ThreadPoolExecutor(max_workers=4) as executor:
        futures = [executor.submit(fetch_input, args.cache, r, *ranges[r["path"]]) for r in tasks]
        for future in futures:
            future.result()


if __name__ == "__main__":
    main()
