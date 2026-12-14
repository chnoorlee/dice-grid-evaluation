"""Verify release, inventory affines and prepare independent model frames."""
import csv
import gzip
import hashlib
import itertools
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from zipfile import ZipFile

import nibabel as nib
import numpy as np
from scipy.ndimage import affine_transform

HERE = Path(__file__).resolve().parent
DATA = HERE.parent
ARCHIVE = DATA / "ISLES-2022.zip"


def records():
    with (HERE / "sites.csv").open(newline="") as stream:
        return list(csv.DictReader(stream))


def corner_error(a, b, shape):
    corners = np.array(list(itertools.product(*[(-0.5, n-0.5) for n in shape])))
    return float(np.max(np.linalg.norm(nib.affines.apply_affine(a-b, corners), axis=1)))


def world_grid(shape, aff):
    step = np.array([1.5, 1.5, 2.])
    center = nib.affines.apply_affine(aff, (np.array(shape)-1)/2)
    size = np.ceil((np.abs(aff[:3, :3]) @ shape)/step).astype(int)
    world = np.diag([*step, 1.])
    world[:3, 3] = center - step*(size-1)/2
    return tuple(map(int, size)), world


def standardize(x):
    keep = x != 0
    if not np.isfinite(x).all() or not keep.any():
        raise ValueError("Invalid image")
    values = x[keep].astype(np.float64)
    winsor = np.clip(values, *np.percentile(values, [0.5, 99.5]))
    if winsor.std() == 0:
        raise ValueError("Constant image")
    y = np.zeros_like(x, dtype=np.float32)
    y[keep] = np.clip((values - winsor.mean()) / winsor.std(), -5, 6)
    return y


def load_images(z, case):
    imgs, audit = {}, {}
    for role in ("dwi", "adc", "msk"):
        folder = "derivatives/" if role == "msk" else ""
        tag = "" if role == "msk" else "dwi/"
        name = f"ISLES-2022/{folder}{case}/ses-0001/{tag}{case}_ses-0001_{role}.nii.gz"
        data = z.read(name)
        img = nib.Nifti1Image.from_bytes(gzip.decompress(data))
        if len(img.shape) != 3 or not np.isfinite(img.affine).all():
            raise ValueError(f"{name} has invalid dimensions/affine")
        q, s = img.get_qform(coded=True)[0], img.get_sform(coded=True)[0]
        imgs[role] = nib.as_closest_canonical(img)
        audit[role] = dict(path=name, sha256=hashlib.sha256(data).hexdigest(),
                           shape=img.shape, affine=img.affine.tolist(),
                           units=img.header.get_xyzt_units()[0],
                           q_s_mm=None if q is None or s is None else corner_error(q, s, img.shape))
    return imgs, audit


def prepare(row):
    case, site = row["case"], int(row["center"])
    with ZipFile(ARCHIVE) as z:
        imgs, audit = load_images(z, case)
    aff, shape = imgs["msk"].affine, imgs["msk"].shape
    for role, img in imgs.items():
        if img.shape != shape:
            raise ValueError(f"{case} {role} shape mismatch")
        diff = corner_error(aff, img.affine, shape)
        audit[role]["ref_error_mm"] = diff
        if diff > 0.005:
            raise ValueError(f"{case} {role} displacement {diff:.6g} mm")
    rot, _, vt = np.linalg.svd(aff[:3, :3])
    ortho = rot @ vt
    if np.linalg.det(ortho) < 0:
        raise ValueError(f"Unexpected orientation {case}")
    angle = np.rad2deg(np.arccos(np.clip((ortho.trace()-1)/2, -1, 1)))
    nmask = imgs["msk"].get_fdata(dtype=np.float32)
    if not np.isin(nmask, [0, 1]).all():
        raise ValueError(f"Nonbinary {case}")
    x = np.stack([imgs[r].get_fdata(dtype=np.float32) for r in ("dwi", "adc")])
    for r, arr in zip(("dwi", "adc"), x):
        audit[r]["array_sha256"] = hashlib.sha256(arr.tobytes()).hexdigest()
    x = np.stack([standardize(arr) for arr in x])
    wshape, world = world_grid(shape, aff)
    result = dict(case=case, center=site, inputs=audit, angle=float(angle),
                  N=aff.tolist(), W=world.tolist(), Nshape=shape, Wshape=wshape,
                  ml=float(nmask.sum()*abs(np.linalg.det(aff[:3,:3]))/1000))
    out = DATA / "cache" / case
    out.mkdir(exist_ok=True, parents=True)
    for frame in ("N", "W"):
        if frame == "N":
            channels, mask = x, nmask
        else:
            m = np.linalg.solve(aff, world)
            channels = [affine_transform(a, m, output_shape=wshape, order=1, mode="grid-constant")
                        for a in x]
            mask = (affine_transform(nmask, m, output_shape=wshape, order=0, mode="grid-constant")
                    if site == 1 else None)
        # Both held-out image caches have only DWI and ADC.
        arr = np.stack([*channels, mask] if site == 1 else channels)
        np.save(out / frame, np.ascontiguousarray(arr.transpose(0,3,2,1), dtype=np.float16))
        if site == 1:
            np.save(out / (frame+"_pos"), np.argwhere(mask.T > 0).astype(np.int32))
    if site == 2:
        np.save(out / "ref", nmask.astype(bool))
    (out / "meta.json").write_text(json.dumps(result, default=int))
    return result


def run():
    for path, target in [(ARCHIVE, "302ee280373cdd5c190ab763d72a7a50"),
                         (DATA / "center_ids.xlsx", "173438275ea63e1df62793940feaa638")]:
        with path.open("rb") as stream:
            if hashlib.file_digest(stream,"md5").hexdigest() != target:
                raise ValueError(f"Bad digest {path}")
    rows = records()
    if (len(rows) != 250 or len({r["case"] for r in rows}) != 250
            or [sum(r["center"]==k for r in rows) for k in ("1","2")] != [198,52]):
        raise ValueError("Invalid split")
    with ProcessPoolExecutor(max_workers=5) as pool:
        meta = list(pool.map(prepare, rows))
    for role in ("dwi", "adc"):
        keys = [r["inputs"][role]["array_sha256"] for r in meta]
        duplicates = [(rows[i]["case"],rows[j]["case"],rows[i]["center"],rows[j]["center"])
                      for i,k in enumerate(keys) for j in range(i+1,len(keys)) if keys[j]==k]
        if duplicates != [("sub-strokecase0090","sub-strokecase0169","1","1")]:
            raise ValueError(f"Duplicate {role} arrays, audit before training")
    (DATA/"input_audit.json").write_text(json.dumps(meta, indent=2, default=int))
    print("Verified inputs", len(meta), flush=True)


if __name__ == "__main__":
    run()
