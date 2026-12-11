"""Fetch official segmentation references and author-released model predictions."""

import argparse
import csv
import gzip
import hashlib
import struct
import tarfile
import tempfile
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from urllib.request import Request, urlopen


ROOT = Path(__file__).resolve().parents[1]
KITS_COMMIT = "456b293435b25303bbc7995f094f83a0afdff0eb"
KITS_BASE = f"https://raw.githubusercontent.com/neheller/kits19/{KITS_COMMIT}/data"
KITS_LICENSE = "https://kits19.grand-challenge.org/data/"
KITS_PREDICTIONS = "https://github.com/neheller/kits19/issues/21"
KITS_ATTACHMENTS = "https://github.com/neheller/kits19/files"
KVASIR_RELEASE = "https://datasets.simula.no/downloads/kvasir-seg.zip"
KVASIR_TERMS = "https://datasets.simula.no/kvasir-seg/"
PRANET_ARCHIVE = "https://drive.usercontent.google.com/download?id=1CJ6CTUdenumgiKXieuKXFohefRJwyFPY&export=download&confirm=t"
PRANET_SOURCE = "https://github.com/DengPingFan/PraNet#33-pre-computed-maps"
PRANET_MODELS = ("PraNet", "SFA", "UNet", "UNet++")
MSD_TASK04 = "https://msd-for-monai.s3-us-west-2.amazonaws.com/Task04_Hippocampus.tar"
MSD_LICENSE = "https://registry.opendata.aws/msd/"
MANIFEST = Path("data/inputs.csv")
FIELDS = ("path", "source_url", "terms_url", "bytes", "sha256")
PREDICTION_HASHES = {
    "data/kits19-resunet-modified.zip": "b86019a2096ff8fd7d988813b2325185a99f72772a5f604a62c240add1fadc91",
    "data/kits19-unet-modified.zip": "79bea8ec1705abf1e88e41943bce85bae5ccb42861a8a76e167e39cdde713e03",
    "data/kits19-unet-original.zip": "d106cf8ade8965bfaa4eadda7fda5d0e1705d710db9bb8d051ab65dba1bae232",
    "data/pranet-benchmark-map.zip": "25e76114c97a1e8325cd0f111eb0c90ba0b7890d9e0fc433c6c8d6cb3c0a8230",
}


def sources() -> list[tuple[str, str, str]]:
    """Start archive transfers before individual mask files."""
    return [
        ("data/kvasir-seg.zip", KVASIR_RELEASE, KVASIR_TERMS),
        ("data/Task04_Hippocampus.tar", MSD_TASK04, MSD_LICENSE),
        ("data/pranet-benchmark-map.zip", PRANET_ARCHIVE, PRANET_SOURCE),
        ("data/kits19-resunet-modified.zip",
         f"{KITS_ATTACHMENTS}/3545016/ResUNet_modified_dataset.zip", KITS_PREDICTIONS),
        ("data/kits19-unet-modified.zip",
         f"{KITS_ATTACHMENTS}/3545017/UNet_Baseline_modified_dataset.zip", KITS_PREDICTIONS),
        ("data/kits19-unet-original.zip",
         f"{KITS_ATTACHMENTS}/3545018/UNet_Baseline_original_dataset.zip", KITS_PREDICTIONS),
        *(
            (f"data/kits19/case_{index:05d}.nii.gz",
             f"{KITS_BASE}/case_{index:05d}/segmentation.nii.gz", KITS_LICENSE)
            for index in range(210)
        ),
    ]


def validate_format(path: Path, reference_path: str) -> None:
    """Reject wrong payloads before accepting content as a source input."""
    if reference_path.endswith(".nii.gz"):
        with gzip.open(path, "rb") as raw:
            header = raw.read(348)
        if len(header) != 348 or header[344:348] != b"n+1\0":
            raise ValueError("expected a single-file NIfTI-1 header")
        if 348 not in (struct.unpack_from("<i", header)[0], struct.unpack_from(">i", header)[0]):
            raise ValueError("invalid NIfTI-1 header size")
    elif reference_path.endswith(".zip"):
        validate_zip(path, reference_path)
    else:
        with tarfile.open(path, "r:") as archive:
            labels = [
                member for member in archive if member.isfile()
                and Path(member.name).parent.name == "labelsTr"
                and Path(member.name).name.startswith("hippocampus_")
                and member.name.endswith(".nii.gz")
            ]
        if len(labels) != 260:
            raise ValueError(f"expected 260 labeled hippocampus volumes, received {len(labels)}")


def validate_zip(path: Path, reference_path: str) -> None:
    with zipfile.ZipFile(path) as archive:
        names = archive.namelist()
        if reference_path == "data/kvasir-seg.zip":
            masks = {
                Path(name).name for name in names
                if Path(name).parent.name == "masks" and name.lower().endswith(".jpg")
            }
            images = {
                Path(name).name for name in names
                if Path(name).parent.name == "images" and name.lower().endswith(".jpg")
            }
            if len(masks) != 1000 or images != masks:
                raise ValueError(f"expected 1,000 matching JPEG pairs, received {len(images)} and {len(masks)}")
        elif reference_path == "data/pranet-benchmark-map.zip":
            model_ids = [
                {Path(name).stem for name in names if name.startswith(f"{model}/Kvasir/") and name.endswith(".png")}
                for model in PRANET_MODELS
            ]
            if len(model_ids[0]) != 100 or any(ids != model_ids[0] for ids in model_ids[1:]):
                raise ValueError("expected 100 shared Kvasir test IDs across four prediction models")
        else:
            modified = reference_path.endswith("-modified.zip")
            prefix = "crossval_niftis" if modified else "cv_niftis"
            excluded = {23, 68, 125, 133} if modified else set()
            expected_names = {f"{prefix}/case_{index:05d}.nii.gz" for index in range(210) if index not in excluded}
            nifti_names = [name for name in names if name.endswith(".nii.gz")]
            if len(nifti_names) != len(expected_names) or set(nifti_names) != expected_names:
                raise ValueError(f"unexpected KiTS19 cross-validation IDs in {reference_path}")
        corrupt_member = archive.testzip()
        if corrupt_member:
            raise ValueError(f"ZIP checksum failed for {corrupt_member}")


def read_previous_manifest(root: Path) -> dict[str, dict[str, str]]:
    if not (root / MANIFEST).is_file():
        return {}
    with (root / MANIFEST).open(newline="", encoding="utf-8") as stream:
        return {row["path"]: row for row in csv.DictReader(stream)}


def checksum(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def fetch(root: Path, source: tuple[str, str, str], previous: dict[str, dict[str, str]]) -> dict:
    relative, url, terms_url = source
    target = root / relative
    target.parent.mkdir(parents=True, exist_ok=True)
    prior = previous.get(relative)
    expected = PREDICTION_HASHES.get(relative)
    if prior and prior["source_url"] == url:
        if expected and expected != prior["sha256"]:
            raise RuntimeError(f"{relative}: recorded SHA-256 differs from the pinned digest")
        expected = prior["sha256"]
    if expected and target.is_file() and expected == checksum(target):
        return {"path": relative, "source_url": url, "terms_url": terms_url,
                "bytes": target.stat().st_size, "sha256": expected}
    request = Request(url, headers={"User-Agent": "medical-segmentation-study/1.0"})
    for attempt in range(4):
        temporary = None
        try:
            digest = hashlib.sha256()
            size = 0
            with urlopen(request, timeout=40) as response, tempfile.NamedTemporaryFile(
                dir=target.parent, prefix=target.name + ".", suffix=".part", delete=False
            ) as stream:
                temporary = Path(stream.name)
                content_length = response.headers.get("Content-Length")
                while chunk := response.read(1024 * 1024):
                    stream.write(chunk)
                    digest.update(chunk)
                    size += len(chunk)
            if content_length is not None and size != int(content_length):
                raise ValueError(f"received {size} of {content_length} bytes")
            validate_format(temporary, relative)
            sha256 = digest.hexdigest()
            if expected and expected != sha256:
                raise ValueError(f"published input digest changed from {expected} to {sha256}")
            temporary.replace(target)
            return {"path": relative, "source_url": url, "terms_url": terms_url, "bytes": size, "sha256": sha256}
        except (OSError, ValueError, EOFError, tarfile.TarError, zipfile.BadZipFile) as error:
            if attempt == 3:
                raise RuntimeError(f"{relative} from {url}: {error}") from error
            time.sleep(2 ** attempt)
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)
    raise RuntimeError(f"Retry loop did not resolve {url}")


def write_manifest(root: Path, rows: list[dict]) -> None:
    target = root / MANIFEST
    with tempfile.NamedTemporaryFile(
        mode="w", dir=target.parent, prefix="inputs.", suffix=".part", newline="", encoding="utf-8", delete=False
    ) as stream:
        temporary = Path(stream.name)
        writer = csv.DictWriter(stream, fieldnames=FIELDS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(sorted(rows, key=lambda row: row["path"]))
    temporary.replace(target)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--workers", type=int, default=12)
    options = parser.parse_args()
    previous = read_previous_manifest(options.root)
    inputs = sources()
    rows = []
    failures = []
    with ThreadPoolExecutor(max_workers=options.workers) as executor:
        jobs = [executor.submit(fetch, options.root, source, previous) for source in inputs]
        for index, job in enumerate(as_completed(jobs), 1):
            try:
                rows.append(job.result())
            except RuntimeError as error:
                failures.append(str(error))
            if index % 25 == 0 or index == len(inputs):
                print(f"Checked {index}/{len(inputs)} inputs ({len(failures)} failures)", flush=True)
    if failures:
        raise SystemExit("Input acquisition failed:\n" + "\n".join(failures))
    write_manifest(options.root, rows)
    print(f"Verified {len(rows)} inputs and wrote {options.root / MANIFEST}")


if __name__ == "__main__":
    main()
