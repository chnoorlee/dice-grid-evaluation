"""Test the universal three-way decision bound and a conditional enumerative code."""
import argparse
import csv
import gzip
import hashlib
import json
import math
import platform
import tarfile
import zlib
from itertools import combinations, product
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
TAR_SHA = "282d808a3e84e5a52f090d9dd4c0b0057b94a6bd51ad41569aef5ff303287771"
SPLIT_SHA = "8416e161450275b37a242d115603a962f96f18d9163a72d492b8cae140dc19e4"


def check(condition, text):
    if not condition:
        raise ValueError(text)


def rank(bits):
    return sum(math.comb(int(i), j) for j,i in enumerate(np.flatnonzero(bits), 1))


def unrank(n, k, code):
    check(0 <= k <= n and 0 <= code < math.comb(n,k), "out of range")
    both = np.zeros(n, dtype=bool)
    i = n-1
    for j in range(k,0,-1):
        while math.comb(i,j) > code:
            i -= 1
        code -= math.comb(i,j)
        both[i] = True
        i -= 1
    check(code == 0, "bad remainder")
    return both


def exhaustive():
    checks = rows = separated = merged = witnesses = 0
    for n in range(1,9):
        for k in range(n+1):
            sets = list(combinations(range(n),k))
            mat = np.zeros((len(sets),n),dtype=np.int16)
            for i, sites in enumerate(sets):
                mat[i,list(sites)] = 1
                check(np.array_equal(unrank(n,k,rank(mat[i])),mat[i]),"code")
            if k == 0:
                continue
            hits = mat @ mat.T
            gap = hits[:,:,None] - hits[:,None,:]
            for m in range(k+1):
                sign = (gap > m).astype(np.int8) - (gap < -m).astype(np.int8)
                classes = len({row.tobytes() for row in sign})
                checks += sign.size
                rows += 1
                if min(k,n-k) <= m:
                    check(classes == 1 and not sign.any(), "non-neutral")
                    merged += 1
                    continue
                separated += 1
                check(classes == len(mat), "indistinguishable")
                for a,b in combinations(map(set,sets),2):
                    q = len(a-b)
                    if q > m:
                        other = b
                    else:
                        common = sorted(a & b)[:k-m-1]
                        outside = sorted(set(range(n))-(a|b))[:m+1-q]
                        other = (b-a) | set(common) | set(outside)
                    check(len(other)==k and k-len(a&other)>m and
                          len(b&a)-len(b&other)<=m, "separation failed")
                    witnesses += 1
    return dict(answers=checks, configurations=rows, distinct=separated,
                all_neutral=merged, explicit_separators=witnesses)


def blocks(shape):
    for start in product(*(range(0,n,4) for n in shape)):
        yield tuple(slice(a,min(a+4,b)) for a,b in zip(start,shape))


def encode(mask):
    counts = bytearray()
    code = 0
    size = 1
    for at in blocks(mask.shape):
        block = mask[at]
        n,k = block.size,int(block.sum())
        counts.append(k)
        if 0 < k < n:
            capacity = math.comb(n,k)
            code += rank(block)*size
            size *= capacity
    bits = (size-1).bit_length()
    header = zlib.compress(bytes(counts),9)
    return header+code.to_bytes((bits+7)//8,"big"), bits, len(header)


def decode(data,shape):
    z = zlib.decompressobj()
    count = z.decompress(data)
    check(z.eof, "bad count stream")
    code = int.from_bytes(z.unused_data,"big")
    target = np.empty(shape,dtype=bool)
    for at,k in zip(blocks(shape), count, strict=True):
        block = target[at]
        n = block.size
        check(k <= n, "bad count")
        if k in (0,n):
            block[:] = k > 0
        else:
            code,r = divmod(code,math.comb(n,k))
            block[:] = unrank(n,k,r).reshape(block.shape)
    check(code == 0, "bad high bits")
    return target


def evaluate(mask):
    k,n = int(mask.sum()), mask.size
    m = k*5000001//1000000000
    check(m < min(n-k,k),"outside separation regime")
    stream = np.packbits(mask).tobytes()
    native = zlib.compress(stream,9)
    ref = np.unpackbits(np.frombuffer(zlib.decompress(native),np.uint8),count=n)
    check(np.array_equal(mask,ref.reshape(mask.shape)), "packed reference")
    packed,bits,h = encode(mask)
    check(np.array_equal(mask,decode(packed,mask.shape)), "conditional reference")
    return dict(n=n,k=k,m=m,conditional_bits=bits,count_bytes=h,total_bytes=len(packed),
                raw_bytes=len(stream),zlib_bytes=len(native))


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def study(archive,split):
    import nibabel as nib
    check(digest(archive)==TAR_SHA and digest(split)==SPLIT_SHA,"input digest")
    with split.open(newline="") as f:
        ids = [row["id"] for row in csv.DictReader(f) if row["role"]=="score"]
    check(len(ids)==len(set(ids))==100,"test split")
    with tarfile.open(archive) as tar:
        for case in ids:
            with tar.extractfile("Task04_Hippocampus/labelsTr/"+case) as f:
                x = np.asarray(nib.Nifti1Image.from_bytes(gzip.decompress(f.read())).dataobj)
            check(x.ndim==3 and np.isin(x,[0,1,2]).all(),"bad labels")
            for label in [1,2]:
                yield dict(case=case,label=label,**evaluate(x==label))


def summarize(rows):
    check(len(rows)==len({(r["case"],r["label"]) for r in rows})==200,"test size")
    for r in rows:
        check(int(r["total_bytes"])==int(r["count_bytes"])+(int(r["conditional_bits"])+7)//8,
              "inconsistent byte counts")
        check(int(r["m"])<min(int(r["k"]),int(r["n"])-int(r["k"])),"counts")
    smaller = [int(r["total_bytes"])-int(r["zlib_bytes"]) for r in rows]
    values = {key:sum(int(r[key]) for r in rows)
              for key in ("conditional_bits","count_bytes","total_bytes","raw_bytes","zlib_bytes")}
    values.update(wins=smaller and sum(x<0 for x in smaller),ties=sum(x==0 for x in smaller),
                  median_bits=float(np.median([int(r["conditional_bits"]) for r in rows])))
    return values


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--archive",type=Path)
    parser.add_argument("--split",type=Path)
    args = parser.parse_args()
    small = exhaustive()
    path = HERE / "sizes.csv"
    if args.archive and args.split:
        results = list(study(args.archive,args.split))
        with path.open("w",newline="") as h:
            writer = csv.DictWriter(h,fieldnames=list(results[0]))
            writer.writeheader()
            writer.writerows(results)
        receipt = dict(python=platform.python_version(),numpy=np.__version__,
                       zlib=zlib.ZLIB_RUNTIME_VERSION,code=digest(Path(__file__)),
                       plan=digest(HERE/"DESIGN.md"),ledger=digest(path),
                       small=small,storage=summarize(results))
        (HERE/"receipt.json").write_text(json.dumps(receipt,indent=2))
    elif args.archive or args.split:
        parser.error("Provide both input paths or neither.")
    else:
        receipt=json.loads((HERE/"receipt.json").read_bytes())
        with path.open(newline="") as h:
            results=list(csv.DictReader(h))
        check(receipt["small"]==small and receipt["storage"]==summarize(results)
              and receipt["ledger"]==digest(path) and receipt["code"]==digest(Path(__file__))
              and receipt["plan"]==digest(HERE/"DESIGN.md"),"replay mismatch")
    print(small,summarize(results))

