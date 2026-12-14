"""Standalone finite-field control on every locked archive, with no integer prior."""
import argparse
import csv
import json
import time
from pathlib import Path

import run
import summarize
import numpy as np


def control(grid, R, A, B, J):
    def frechet(S):
        return (int(np.maximum(0, R+S-grid.total).sum()), int(np.minimum(R, S).sum()))
    return run.margin_bounds(*(int(x.sum()//run.SCALE) for x in (R, A, B)),
                             frechet(A-J), frechet(B-J), frechet(A), frechet(B))


def generate(rows):
    index = 0
    for case, raw, _ in run.cases():
        grids = [run.Lattice(raw.shape[1:], phase) for phase in run.PHASES]
        for label in (1, 2):
            masks = raw == label
            for g in grids:
                vectors = [g.archive(q) for q in masks]
                for i, j in run.PAIRS:
                    row = rows[index]
                    key = (case, str(label), str(g.phase/8), run.MODELS[i-1], run.MODELS[j-1])
                    run.require(key == tuple(row[k] for k in ('case', 'label', 'phase', 'A', 'B')),
                                'index mismatch')
                    archive = vectors[0], vectors[i], vectors[j], g.archive(masks[i] & masks[j])
                    lo0, hi0 = run.continuous(*archive)
                    run.require((lo0, hi0) == (int(row['continuous_num_lo']), int(row['continuous_num_hi'])),
                                'baseline mismatch')
                    lo, hi = control(g, *archive)
                    den = run.SCALE*int(row['denominator'])
                    run.require(lo0 <= lo <= run.SCALE*int(row['outer_num_lo']) <=
                                run.SCALE*int(row['outer_num_hi']) <= hi <= hi0, 'non-nesting')
                    sign = run.decision(lo, hi, den)
                    run.require(not sign or sign == int(row['strict_native']), 'contradiction')
                    yield dict(index=index, case=case, label=label, phase=g.phase/8,
                               A=key[3], B=key[4], numerator_lo=lo, numerator_hi=hi,
                               denominator=den, strict=sign, original_strict=int(row['strict_cont']),
                               changed=int((lo0, hi0) != (lo, hi)),
                               width_reduction=(hi0-lo0-hi+lo)/den)
                    index += 1


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', type=Path, default=run.HERE/'fov')
    args = parser.parse_args()
    start = time.perf_counter()
    run.verify_lock()
    rows = summarize.read(run.HERE/'results')
    result = list(generate(rows))
    run.require(len(result) == 12000, 'incomplete control')
    args.out.mkdir(exist_ok=True, parents=True)
    path = args.out/'events.csv'
    with path.open('x', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(result[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(result)
    stats = dict(events=len(result), changed=sum(x['changed'] for x in result),
                 original_strict=sum(bool(x['original_strict']) for x in result),
                 fov_strict=sum(bool(x['strict']) for x in result),
                 max_width_reduction=max(x['width_reduction'] for x in result),
                 mean_width_reduction=sum(x['width_reduction'] for x in result)/len(result),
                 elapsed_s=time.perf_counter()-start, ledger_sha256=run.digest(path),
                 inputs_lock=run.digest(run.HERE/'LOCK.sha256'),
                 code={x: run.digest(run.HERE/x) for x in ('lattice.py', 'run.py', 'fov.py')})
    (args.out/'receipt.json').write_text(json.dumps(stats, indent=2)+'\n')
    print(stats)


if __name__ == '__main__':
    main()

