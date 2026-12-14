"""Verified SOOP inputs in exactly the frozen stroke model's two input frames."""

import csv
import gzip
from hashlib import sha256
import importlib.util
import json
from pathlib import Path

import nibabel as nib
import numpy as np
from scipy.ndimage import affine_transform

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent / "private" / "soop_extra"
GEOMETRY = HERE.parent / "eval" / "geometry"
SPEC = importlib.util.spec_from_file_location("stroke_prepare", GEOMETRY / "prepare.py")
prep = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(prep)
ROLES = {"TRACE": "dwi", "ADC": "adc", "mask": "msk"}


def expected_hashes():
    file = HERE / "manifest.csv"
    if (
        sha256(file.read_bytes()).hexdigest()
        != json.loads((HERE / "LOCK.json").read_text())["sha256"]["manifest.csv"]
    ):
        raise ValueError("Manifest hash changed")
    with file.open(newline="") as stream:
        return {(r["case"], r["role"]): r["sha256"] for r in csv.DictReader(stream)}


HASHES = expected_hashes()


def native_inputs(case):
    """Return metadata, normalized XYZ channels and the independent reference."""
    audit = {}
    arrays = {}
    transforms = {}
    for role, kind in ROLES.items():
        expected = HASHES[case, role]
        data = (ROOT / case / (role + ".nii.gz")).read_bytes()
        if sha256(data).hexdigest() != expected:
            raise ValueError(f"{role}: checksum")
        original = nib.Nifti1Image.from_bytes(gzip.decompress(data))
        img = nib.squeeze_image(original)
        if len(img.shape) != 3 or not np.all(np.isfinite(img.affine)):
            raise ValueError(f"{role}: shape or affine")
        if img.header.get_xyzt_units()[0] != "mm" or abs(np.linalg.det(img.affine[:3, :3])) < 1e-10:
            raise ValueError(f"{role}: units or determinant")
        q = img.get_qform(coded=True)[0]
        s = img.get_sform(coded=True)[0]
        can = nib.as_closest_canonical(img)
        x = can.get_fdata(dtype=np.float32)
        if not np.isfinite(x).all():
            raise ValueError(f"{role}: nonfinite")
        audit[kind] = dict(
            sha256=expected,
            shape=list(map(int, original.shape)),
            units="mm",
            affine=img.affine.tolist(),
            q_s_mm=None if q is None or s is None else prep.corner_error(q, s, img.shape),
        )
        if kind in ("dwi", "adc"):
            audit[kind]["array_sha256"] = sha256(x.tobytes()).hexdigest()
        transforms[kind] = can.affine
        arrays[kind] = x
    aff = transforms["msk"]
    values = arrays["msk"]
    ref = values > 0
    shape = ref.shape
    for kind in arrays:
        if arrays[kind].shape != shape:
            raise ValueError(f"{kind}: shape mismatch")
        error = prep.corner_error(aff, transforms[kind], shape)
        if not np.isfinite(error) or error > 0.005:
            raise ValueError(f"{kind}: corner discrepancy {error:.8g} mm")
        audit[kind]["ref_error_mm"] = error
    r, _, vt = np.linalg.svd(aff[:3, :3])
    rot = r @ vt
    if np.linalg.det(rot) < 0:
        raise ValueError("Improper canonical orientation")
    angle = float(np.rad2deg(np.arccos(np.clip((rot.trace() - 1) / 2, -1, 1))))
    wshape, w = prep.world_grid(shape, aff)
    info = dict(
        case=case,
        inputs=audit,
        Nshape=shape,
        Wshape=wshape,
        N=aff.tolist(),
        W=w.tolist(),
        angle=angle,
        ml=float(ref.sum() * abs(np.linalg.det(aff[:3, :3])) / 1000),
        nonbinary=bool(np.any((values != 0) & (values != 1))),
        mask_min=float(np.min(values)),
        mask_max=float(np.max(values)),
    )
    channels = [prep.standardize(arrays[k]) for k in ("dwi", "adc")]
    return info, channels, ref


def load_case(case):
    """Return metadata, native CZYX, world CZYX and bool XYZ acute lesion."""
    info, channels, ref = native_inputs(case)
    matrix = np.linalg.solve(info["N"], info["W"])
    world = [
        affine_transform(a, matrix, output_shape=info["Wshape"], order=1, mode="grid-constant")
        for a in channels
    ]

    def pack(parts):
        return np.ascontiguousarray(np.stack(parts).transpose(0, 3, 2, 1), dtype=np.float16)

    return info, pack(channels), pack(world), ref
