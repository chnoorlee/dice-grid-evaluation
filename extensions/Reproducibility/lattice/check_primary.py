"""Independently recover both historical primary witnesses from the source masks."""
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256

import run
import numpy as np

import audit_follow
from audit_follow import check, raster
from summarize import read


def reconstruct(r, phase):
    # Native voxel z occupies two half-steps. Map each to its coarse cell.
    z = np.arange(2*r.shape[2])
    cells = np.where(z < phase, 0, 1 + (z-phase)//8).reshape(-1, 2)
    keys = np.r_[0, np.any(cells[1:] != cells[:-1], axis=1).cumsum()]
    groups = np.arange(r.shape[0]*r.shape[1])[:, None]*(1+keys[-1]) + keys
    groups = groups.ravel()
    counts = np.bincount(groups[r.ravel()], minlength=groups[-1]+1)
    sites = np.flatnonzero(counts[groups])
    ids = groups[sites]
    # Within each consecutively ordered group, select its reference count.
    rank = np.arange(len(ids)) - np.repeat(np.flatnonzero(np.r_[True, np.diff(ids) != 0]),
                                           np.bincount(ids, minlength=counts.size)[counts > 0])
    return sites, ids, rank < counts[ids], raster(r, phase)


def replay(payload):
    case, raw, records = payload
    seen = 0
    cache = {}
    for row in records:
        check(row['case'] == case, 'case ordering')
        label, phase = int(row['label']), int(float(row['phase'])*8)
        r = raw[0] == label
        a = raw[1+run.MODELS.index(row['A'])] == label
        b = raw[1+run.MODELS.index(row['B'])] == label
        if (label, phase) not in cache:
            cache[label, phase] = reconstruct(r, phase)
        sites, ids, keep, target = cache[label, phase]
        rr, aa, bb = int(r.sum()), int(a.sum()), int(b.sum())
        check((rr+aa)*(rr+bb) == int(row['denominator']), 'denominator')
        ca, cb = 2*(rr+bb), 2*(rr+aa)
        score = ca*a.ravel()[sites]-cb*b.ravel()[sites]
        check(ca*int((r & a).sum())-cb*int((r & b).sum()) == int(row['gap_num']), 'source')
        for direction, sign in [('lo', 1), ('hi', -1)]:
            order = np.lexsort((sites, sign*score, ids))
            chosen = sites[order[keep]]
            commitment = sha256(np.sort(chosen).astype('<i8').tobytes()).hexdigest()
            check(commitment == row['witness_'+direction], 'primary witness digest')
            witness = np.zeros_like(r, order='C')
            witness.ravel()[chosen] = True
            check(np.array_equal(raster(witness, phase), target), 'primary archive mismatch')
            num = ca*int((witness & a).sum())-cb*int((witness & b).sum())
            check(num == int(row['inner_num_'+direction]), 'primary score mismatch')
            seen += 1
    return seen


def main():
    run.verify_lock()
    audit_follow.check_plan()
    rows = read(run.HERE/'results')
    tasks = ((case, raw, rows[120*k:120*k+120]) for k, (case, raw, _) in enumerate(run.cases()))
    with ProcessPoolExecutor(max_workers=3) as pool:
        n = sum(pool.map(replay, tasks, buffersize=6))
    check(n == 24000, 'coverage')
    print('PASS. Primary examples recovered and independently checked by rasterization', n)


if __name__ == '__main__':
    main()

