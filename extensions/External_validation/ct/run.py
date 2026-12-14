"""Prepare the independent CT cohort, then invoke the unmodified predictors."""
import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import nibabel as nib
import numpy as np

from audit import (AMOS, AMOS_LOCK, PRIVATE, RESULTS, amos_lock, crosscheck,
                   digest, fingerprint, json_text, require)

sys.path.insert(0, str(Path("original").resolve()))
from evaluate import native_spacing

TOTAL = AMOS / "weights/Dataset297_TotalSegmentator_total_3mm_1559subj.zip"
SWIN = AMOS / "weights/swin-small.pt"
LOCK = RESULTS / "run_lock.json"
CASES = RESULTS / "cases.json"
N = 50
MD5 = "f6b1a257deb8ad98eb901328b0762cc4"
CHECKED = {
    "swin_checkpoint_sha256": SWIN,
    "totalseg_checkpoint_sha256": TOTAL,
    "swin_runner_sha256": Path("original/run_amos_swin.py"),
    "totalseg_runner_sha256": Path("original/run_amos_totalseg.py"),
    "geometry_sha256": Path("original/geometry.py"),
    "ultracortex_sha256": Path("original/ultracortex.py"),
    "evaluator_sha256": Path("original/evaluate.py"),
}


def identity():
    prior = amos_lock()
    hashes = {k: digest(p) for k, p in CHECKED.items()}
    for k, h in hashes.items():
        require(prior[k] == h, f"Mismatch against upstream lock in {k}")
    protocol = json.loads(Path("PROTOCOL.lock.json").read_text())
    require(digest(Path("PROTOCOL.md")) == protocol["protocol_sha256"], "Protocol changed")
    packages = {k: version(k) for k in ("monai", "torch", "TotalSegmentator", "nibabel", "numpy", "scipy")}
    require(packages["TotalSegmentator"] == "2.15.0", "Unexpected TotalSegmentator version")
    common = [Path("audit.py"), Path("run.py"), CASES, RESULTS / "amos.csv", RESULTS / "overlap.json"]
    return dict(amos22_lock_sha256=AMOS_LOCK, **hashes, **protocol, packages=packages,
                extra_sha256={p.name: digest(p) for p in common}, flare_zip_md5=MD5)


def members(i):
    case = f"FLARE22_Tr_{i:04d}"
    return case, f"FLARE22Train/images/{case}_0000.nii.gz", f"FLARE22Train/labels/{case}.nii.gz"


def validate(item):
    case, image, labels = item
    ip, lp = PRIVATE / image, PRIVATE / labels
    ct, ref = nib.load(ip), nib.load(lp)
    require(ct.shape == ref.shape and np.allclose(ct.affine, ref.affine, rtol=0, atol=1e-4),
            f"Grid mismatch in {case}")
    spacing = native_spacing(ct)
    native_spacing(ref)
    y = np.asanyarray(ref.dataobj)
    require(np.isfinite(y).all() and y.min() >= 0 and y.max() <= 13 and np.array_equal(y, np.rint(y)),
            f"Unexpected labels in {case}")
    counts = np.bincount(y.ravel().astype(np.uint8), minlength=14)
    return dict(case=case, path=image, bytes=ip.stat().st_size, sha256=digest(ip),
                label_path=labels, label_sha256=digest(lp), shape=ct.shape, spacing=spacing.tolist(),
                xyzt_units=ct.header.get_xyzt_units(), label_counts=counts.tolist(), **fingerprint(ip))


def prepare(archive):
    require(digest(archive, "md5") == MD5, "FLARE22 archive MD5 differs from Zenodo")
    collection = [members(i) for i in range(1, N + 1)]
    expected = [s for item in collection for s in item[1:]]
    with ZipFile(archive) as z:
        names = [s for s in z.namelist() if s.endswith(".nii.gz")]
        require(sorted(names) == sorted(expected), "Unexpected NIfTI inventory")
        for member in expected:
            z.extract(member, PRIVATE)
    print("FLARE22 archive and CRCs checked", flush=True)
    with ProcessPoolExecutor(max_workers=6) as pool:
        cases = list(pool.map(validate, collection))
    print(crosscheck(cases), flush=True)
    if CASES.exists():
        require(CASES.read_text() == json_text(cases), "Changed input manifest")
    else:
        CASES.write_text(json_text(cases))
    lock = identity()
    if LOCK.exists():
        require(LOCK.read_text() == json_text(lock), "Changed run lock")
    else:
        LOCK.write_text(json_text(lock))
    print("All 50 inputs passed. Run lock SHA256", digest(LOCK), flush=True)


def checked_cases():
    require(LOCK.read_text() == json_text(identity()), "Lock mismatch")
    return json.loads(CASES.read_text()), digest(LOCK)


def predict(model, start, stop):
    require(0 <= start < stop <= N, "Invalid slice")
    rows, lock = checked_cases()
    cases = rows[start:stop]
    output = PRIVATE / model
    output.mkdir(exist_ok=True)
    import torch
    import run_amos_swin as sw

    print(model, "start", start, "stop", stop, torch.cuda.get_device_name(0), "lock", lock, flush=True)
    if model == "totalseg":
        from run_amos_totalseg import predict_cases
        args = argparse.Namespace(data_root=PRIVATE, weights=TOTAL, output=output, device="gpu:0", resume=True)
        with TemporaryDirectory(dir=PRIVATE.resolve()) as temp:
            predict_cases(cases, args, lock, Path(temp))
        return
    device = torch.device("cuda:0")
    net = sw.build_model(SWIN, device)
    transform = sw.image_transform()
    for row in cases:
        case = row["case"]
        path, receipt = output / f"{case}.nii.gz", output / f"{case}.json"
        provenance = {"case": case, "input_sha256": row["sha256"], "lock_sha256": lock}
        if sw.valid_receipt(path, receipt, provenance):
            print(case, "verified", flush=True)
            continue
        image = PRIVATE / row["path"]
        require(digest(image) == row["sha256"], "Input bytes differ from locked image")
        labels, affine = sw.predict(net, transform, image, device)
        sw.save_native(path, labels, affine)
        sw.write_receipt(receipt, path, provenance)
        print(case, "completed", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["prepare", "totalseg", "swin"])
    parser.add_argument("--archive", type=Path, default=PRIVATE / "FLARE22Train.zip")
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--stop", type=int, default=N)
    args = parser.parse_args()
    if args.mode == "prepare":
        prepare(args.archive)
    else:
        predict(args.mode, args.start, args.stop)
