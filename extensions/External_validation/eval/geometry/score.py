"""Evaluate held-out hard masks with clipping, midpoint checks and self-controls."""
import argparse
import csv
import itertools
import json
import platform
from pathlib import Path

import numba as nb
import numpy as np
import scipy

from polyhedron import clipped_dice
from sample import HERE, MODELS, SEEDS, sha

RULES = ("near","prob","logit")
BAND = .005 + 1e-9
DEST = HERE / "results"


def dice(a,b,c):
    return 2*c/(a+b) if a+b else 1.


def classification(x):
    return 1 if x>BAND else -1 if x < -BAND else 0


def strict(x,y):
    return (x>BAND and y < -BAND) or (x < -BAND and y>BAND)


@nb.njit(parallel=True, cache=True)
def count_hits(centers, offsets, pred):
    total = 0
    for i in nb.prange(len(centers)):
        x,y,z = centers[i]
        for a,b,c in offsets:
            u = int(np.floor(x+a+.5))
            v = int(np.floor(y+b+.5))
            w = int(np.floor(z+c+.5))
            if 0<=u<pred.shape[0] and 0<=v<pred.shape[1] and 0<=w<pred.shape[2]:
                total += int(pred[u,v,w])
    return total


def midpoint(ref,native,pred,world,k):
    affine = np.linalg.inv(world) @ native
    centers = np.argwhere(ref) @ affine[:3,:3].T + affine[:3,3]
    unit = (np.arange(k)+.5)/k-.5
    offsets = np.array(list(itertools.product(unit,repeat=3))) @ affine[:3,:3].T
    v = abs(np.linalg.det(world[:3,:3])/np.linalg.det(native[:3,:3]))
    hits = count_hits(np.ascontiguousarray(centers),np.ascontiguousarray(offsets),pred)
    return dice(len(centers),np.count_nonzero(pred)*v,hits/k**3)


def counts(pts,ref):
    inside = ((pts>=0) & (pts<ref.shape)).all(1)
    return len(pts), int(ref[tuple(pts[inside].T)].sum()), int((~inside).sum())


def as_mask(pts,aff):
    if len(pts)==0:
        return np.zeros((1,1,1),bool), aff
    lo = pts.min(0)
    out = np.zeros(pts.max(0)-lo+1,bool)
    out[tuple((pts-lo).T)] = True
    grid = aff.copy()
    grid[:3,3] += grid[:3,:3] @ lo
    return out,grid


def unpack(bundle,key,shape):
    return np.unpackbits(bundle[key],count=int(np.prod(shape))).reshape(shape).astype(bool)


def evaluate(meta,bundle):
    ref = unpack(bundle,"ref",meta["Nshape"])
    n,w = np.array(meta["N"]), np.array(meta["W"])
    size = np.count_nonzero(ref)
    result = []
    for seed in ("avg",*SEEDS):
        rows, masks = {}, {}
        for name in MODELS:
            key = name+"_"+seed
            is_w = name.endswith("W")
            pred = unpack(bundle,key,meta[name[1]+"shape"])
            masks[name] = pred
            g = w if is_w else n
            phys = clipped_dice(pred,g,ref,n)
            back = clipped_dice(ref,n,pred,g)
            if abs(phys-back)>1e-7:
                raise ArithmeticError((meta["case"],key,phys,back))
            row = dict(case=meta["case"],seed=seed,model=name,angle=meta["angle"],
                       ref_ml=meta["ml"],ref_count=size,pred_count=np.count_nonzero(pred),
                       pred_ml=np.count_nonzero(pred)*abs(np.linalg.det(g[:3,:3]))/1000,
                       physical=phys,reverse=back)
            for k in RULES:
                pts = bundle[key+"_"+k] if is_w else np.argwhere(pred)
                m,inter,outside = counts(pts,ref)
                row[k] = dice(size,m,inter)
                row[k+"_count"] = m
                row[k+"_hit"] = inter
                row[k+"_outside"] = outside
            if is_w:
                copy,grid = as_mask(bundle[key+"_near"],n)
                row["self"] = clipped_dice(pred,w,copy,grid)
                row["self_reverse"] = clipped_dice(copy,grid,pred,w)
                if abs(row["self"]-row["self_reverse"])>1e-7:
                    raise ArithmeticError("Self control")
                row["mid8"] = midpoint(ref,n,pred,w,8)
                m = np.linalg.inv(w) @ n
                centers = np.argwhere(ref) @ m[:3,:3].T + m[:3,3]
                hits = count_hits(np.ascontiguousarray(centers),np.zeros((1,3)),pred)
                if hits != row["near_hit"]:
                    raise ArithmeticError("Center check")
            else:
                row["self"] = row["self_reverse"] = 1.
                row["mid8"] = phys
                if not all(row[k]==phys for k in RULES):
                    raise ArithmeticError("Same-grid check")
            row["mid16"] = ""
            rows[name] = row
        refine = {k for k,v in rows.items() if abs(v["mid8"]-v["physical"])>.001}
        for a,b in itertools.combinations(MODELS,2):
            gaps = {k: rows[a][k]-rows[b][k] for k in ("physical","mid8",*RULES)}
            if classification(gaps["physical"])!=classification(gaps["mid8"]):
                refine.update([a,b])
        for k in refine:
            if k.endswith("W"):
                rows[k]["mid16"] = midpoint(ref,n,masks[k],w,16)
        result.extend(rows.values())
    return result


def write(path,rows):
    with path.open("w",newline="") as h:
        writer = csv.DictWriter(h,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def run():
    p = argparse.ArgumentParser()
    p.add_argument("directory",type=Path)
    p.add_argument("audit",type=Path)
    args = p.parse_args()
    hashes = json.loads((args.directory/"hashes.json").read_text())
    meta = [r for r in json.loads(args.audit.read_text()) if r["center"]==2]
    if not (len(meta)==len(hashes)==52):
        raise ValueError('Check failed: len(meta)==len(hashes)==52')
    receipts = json.loads((args.directory/"training.json").read_text())
    if set(receipts) != {m+"-"+s for m,s in itertools.product(MODELS,SEEDS)}:
        raise ValueError("Incomplete training")
    for rec in receipts.values():
        if rec["inputs"]!=sha(args.audit) or set(rec["logits"])!=set(hashes):
            raise ValueError("Input provenance check")
        if rec["code"]!=json.loads((HERE/"fit_lock.json").read_text()):
            raise ValueError("Lock provenance check")
    rows = []
    DEST.mkdir(exist_ok=True)
    for m in meta:
        file = args.directory/(m["case"]+".npz")
        if not (sha(file)==hashes[m["case"]]):
            raise ValueError('Check failed: sha(file)==hashes[m["case"]]')
        with np.load(file) as bundle:
            rows.extend(evaluate(m,bundle))
        print(m["case"],len(rows),flush=True)
    if not (len(rows)==624):
        raise ValueError('Check failed: len(rows)==624')
    write(DEST/"scores.csv",rows)
    details = dict(python=platform.python_version(),numba=nb.__version__,
                   numpy=np.__version__,scipy=scipy.__version__,audit=sha(args.audit),
                   code={x.name:sha(x) for x in HERE.glob("*.py")})
    (DEST/"score_run.json").write_text(json.dumps(details,indent=2))


if __name__=="__main__":
    run()
