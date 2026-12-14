"""Produce small private binary replay files after independent inference."""
import hashlib
import itertools
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy.ndimage import map_coordinates
from scipy.special import expit

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
SEEDS = ("20261212","20261213")
MODELS = ("UW","PN","UN","PW")


def sha(path):
    with path.open("rb") as h:
        return hashlib.file_digest(h, "sha256").hexdigest()


def sample_fields(logits, probs, native, world):
    """All positive sites of the sampled fields, including outside the stored native array."""
    hard = logits >= 0.
    support = np.argwhere(hard | (probs >= .5))
    if not len(support):
        return {k: np.empty((0,3), np.int32) for k in ("near","prob","logit")}
    # A positive trilinear output requires at least one positive corner.
    corners = np.array(list(itertools.product(*zip(support.min(0)-1, support.max(0)+1))))
    inv = np.linalg.solve(native,world)
    nc = corners @ inv[:3,:3].T + inv[:3,3]
    low, high = np.floor(nc.min(0)).astype(int), np.ceil(nc.max(0)).astype(int)
    m = np.linalg.solve(world,native)
    hits = {k: [] for k in ("near","prob","logit")}
    yz = np.mgrid[low[1]:high[1]+1,low[2]:high[2]+1].reshape(2,-1).T
    for i in range(low[0], high[0]+1, 8):
        xs = np.arange(i, min(i+8,high[0]+1))
        pts = np.column_stack([np.repeat(xs,len(yz)),np.tile(yz,(len(xs),1))])
        uv = pts @ m[:3,:3].T + m[:3,3]
        keep = ((uv >= -.5) & (uv < np.asarray(hard.shape)-.5)).all(1)
        uv, pts = uv[keep], pts[keep]
        nearest = np.floor(uv+.5).astype(int)
        hits["near"].append(pts[hard[tuple(nearest.T)]])
        for k,arr,t in [("prob",probs,.5),("logit",logits,0.)]:
            y = map_coordinates(arr,uv.T,order=1,mode="nearest",prefilter=False)
            hits[k].append(pts[y>=t])
    return {k: np.concatenate(v).astype(np.int32) for k,v in hits.items()}


def pack(row):
    case = row["case"]
    ref = np.load(ROOT/"cache"/case/"ref.npy")
    if not (list(ref.shape) == row["Nshape"]):
        raise ValueError('Check failed: list(ref.shape) == row["Nshape"]')
    bundle = {"ref": np.packbits(ref)}
    for model in MODELS:
        arrays = []
        for seed in SEEDS:
            folder = ROOT/"jobs"/(model+"-"+seed)
            f = folder/(case+".npy")
            if not (sha(f) == json.loads((folder/"complete.json").read_text())["logits"][case]):
                raise ValueError('Check failed: sha(f) == json.loads((folder/"complete.json").read_text())["logits"][case]')
            a = np.load(f).astype(np.float64)
            if not (np.isfinite(a).all() and list(a.shape) == row[model[1]+"shape"]):
                raise ValueError('Check failed: np.isfinite(a).all() and list(a.shape) == row[model[1]+"shape"]')
            arrays.append(a)
        for seed, values in zip((*SEEDS,"avg"),[*arrays,(arrays[0]+arrays[1])/2]):
            key = model+"_"+seed
            bundle[key] = np.packbits(values>=0)
            if model[1]=="W":
                probs = ((expit(arrays[0])+expit(arrays[1]))/2 if seed=="avg" else expit(values))
                samples = sample_fields(values,probs,np.array(row["N"]),np.array(row["W"]))
                bundle.update({key+"_"+rule: v for rule,v in samples.items()})
            else:
                # Monotonicity and sigmoid(-x)=1-sigmoid(x) give the same sign for
                # the two-seed average at an unresampled site, including equality.
                if not (len(SEEDS)==2):
                    raise ValueError('Check failed: len(SEEDS)==2')
    path = ROOT/"testout"/(case+".npz")
    np.savez_compressed(path,**bundle)
    return case,sha(path)


def run():
    manifest = ROOT/"input_audit.json"
    rows = [r for r in json.loads(manifest.read_text()) if r["center"]==2]
    if not (len(rows)==52):
        raise ValueError('Check failed: len(rows)==52')
    receipts = {}
    for model,seed in itertools.product(MODELS,SEEDS):
        folder = ROOT/"jobs"/(model+"-"+seed)
        info = json.loads((folder/"complete.json").read_text())
        if not ((info["model"],str(info["seed"]))==(model,seed)):
            raise ValueError('Check failed: (info["model"],str(info["seed"]))==(model,seed)')
        if not (sha(folder/"weights.pt")==info["weights"] and info["inputs"]==sha(manifest)):
            raise ValueError('Check failed: sha(folder/"weights.pt")==info["weights"] and info["inputs"]==sha(manifest)')
        if not (info["code"]==json.loads((HERE/"fit_lock.json").read_text())):
            raise ValueError('Check failed: info["code"]==json.loads((HERE/"fit_lock.json").read_text())')
        info.pop("device",None)
        losses = np.loadtxt(folder/"losses.csv")
        if losses.shape!=(4000,) or not np.isfinite(losses).all():
            raise ValueError("Invalid training ledger")
        info["losses_sha256"] = sha(folder/"losses.csv")
        info["final100_mean"] = float(losses[-100:].mean())
        receipts[folder.name] = info
    out = ROOT/"testout"
    out.mkdir(exist_ok=True)
    (out/"training.json").write_text(json.dumps(receipts,indent=2))
    with ProcessPoolExecutor(max_workers=5) as pool:
        hashes = dict(pool.map(pack,rows))
    (out/"hashes.json").write_text(json.dumps(hashes,indent=2))
    print("Packed",len(hashes))


if __name__=="__main__":
    run()
