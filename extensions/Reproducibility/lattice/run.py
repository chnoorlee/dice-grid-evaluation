"""Full Task04 comparison ledger. Run from this directory with Python 3.14."""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import gzip
import hashlib
import io
import json
import os
import platform
import sys
import tarfile
import time
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack
from itertools import combinations
from pathlib import Path

for variable in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[variable] = '1'

import nibabel as nib
import numpy as np
import scipy

from lattice import (Lattice, PHASES, SCALE, continuous, decision, margin_bounds,
                     overlap, require, strict, witness)

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
ORIGINAL = ROOT / 'revision_20261208'
BASE = ROOT / 'release_20261211/dice-grid-evaluation/revision_20261208/results/MRI_rows.csv.gz'
ARCHIVE = ROOT / 'data' / 'Task04_Hippocampus.tar'
MODELS = ['plain', 'residual', 'dense', 'gated', 'dilated', 'se']
PAIRS = list(combinations(range(1, 7), 2))


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def verify_lock():
    lines = (HERE/'LOCK.sha256').read_text().splitlines()
    files = {}
    for line in lines:
        checksum, path = line.split('  ')
        require(digest(HERE/path) == checksum, f'input changed: {path}')
        files[path] = checksum
    require(len(files) == 10, 'incomplete lock')
    return files


def cases():
    with (ORIGINAL/'split.csv').open(newline='') as f:
        split = list(csv.DictReader(f))
    ids = [row['id'] for row in split[160:]]
    require(len(ids) == len(set(ids)) == 100 and
            all(row['role'] == 'score' for row in split[160:]) and
            not (set(ids) & {row['id'] for row in split[:160]}), 'split problem')
    with gzip.open(BASE, 'rt', newline='') as f:
        baseline = [x for x in csv.DictReader(f) if x['family'] == '2x2x4']
    require(len(baseline) == 12000, 'unexpected baseline size')
    with ExitStack() as stack:
        tar = stack.enter_context(tarfile.open(ARCHIVE))
        models = [stack.enter_context(np.load(ORIGINAL/'predictions'/(name+'.npz')))
                  for name in MODELS]
        require(all(set(pred.files) == set(ids) for pred in models), 'prediction IDs')
        for k, case in enumerate(ids):
            with tar.extractfile('Task04_Hippocampus/labelsTr/'+case) as stream:
                img = nib.Nifti1Image.from_bytes(gzip.decompress(stream.read()))
            require(np.allclose(img.affine[:3, :3], np.eye(3), rtol=0, atol=1e-7),
                    f'non-unit grid {case}')
            masks = np.stack([np.asarray(img.dataobj)] + [pred[case] for pred in models])
            require(np.isin(masks, [0, 1, 2]).all(), f'invalid labels {case}')
            yield case, masks.astype(np.uint8), baseline[120*k:120*(k+1)]


def scores(masks):
    total = masks.reshape(7, -1).sum(axis=1)
    inter = (masks & masks[0]).reshape(7, -1).sum(axis=1)
    return np.divide(2*inter, total[0]+total, where=(total[0]+total) > 0, out=np.ones(7))


def evaluate(args):
    case, raw, baseline = args
    grids = [Lattice(raw.shape[1:], ph) for ph in PHASES]
    rows = []
    start = time.perf_counter()
    for label in (1, 2):
        masks = raw == label
        n = [int(x.sum()) for x in masks]
        require(n[0] > 0, 'reference absent')
        exact = scores(masks)
        for g in grids:
            slices = tuple(slice((d*(g.phase+4)//8) % d, None, d) for d in (2, 2, 4))
            nn = scores(masks[(slice(None),) + slices])
            archives = [g.archive(x) for x in masks]
            totals = [int(y.sum()//SCALE) for y in archives]
            require(n == totals, 'inconsistent native totals')
            support = [g.solve(x) for x in archives]
            caps = [None] + [overlap(g, support[0], s) for s in support[1:]]
            for i, j in PAIRS:
                base = baseline[len(rows)]
                key = (case, str(label), str(g.phase/8), MODELS[i-1], MODELS[j-1])
                require(key == tuple(base[k] for k in ['case', 'label', 'phase', 'A', 'B']),
                        f'key mismatch {key}')
                r, a, b = masks[0], masks[i], masks[j]
                R, A, B, J = archives[0], archives[i], archives[j], g.archive(a & b)
                den = (totals[0]+totals[i]) * (totals[0]+totals[j])
                cl, ch = continuous(R, A, B, J)
                check = [exact[i], exact[j], nn[i], nn[j], cl/(SCALE*den), ch/(SCALE*den)]
                fields = ['exact_a', 'exact_b', 'nn_a', 'nn_b', 'joint_lo', 'joint_hi']
                err = max(abs(num-float(base[field])) for num, field in zip(check, fields))
                require(err < 1e-12, f'baseline mismatch {key} {err}')
                ol, oh = margin_bounds(totals[0], totals[i], totals[j],
                                       overlap(g, support[0], g.solve(A-J)),
                                       overlap(g, support[0], g.solve(B-J)), caps[i], caps[j])
                il, ih, h1, h2 = witness(g, r, a, b, R)
                gap = (2*int((r & a).sum())*(n[0]+n[j])
                       - 2*int((r & b).sum())*(n[0]+n[i]))
                require(cl <= SCALE*ol <= SCALE*il <= SCALE*gap
                        <= SCALE*ih <= SCALE*oh <= ch, f'enclosure violation {key}')
                native = strict(gap, den)
                sampled = int(nn[i]-nn[j] > .005000001) - int(nn[i]-nn[j] < -.005000001)
                # Native masks enter here only to audit decisions and construct witnesses.
                initial = decision(cl, ch, SCALE*den)
                new = decision(ol, oh, den)
                attained = decision(il, ih, den)
                require((not initial or initial == new) and (not new or new == attained)
                        and (not attained or attained == native), f'contradiction {key}')
                status = ('baseline' if initial else 'added' if new else
                          'no_strict' if attained == 0 else 'unresolved')
                opposite = strict(il, den) == -1 and strict(ih, den) == 1
                near = bool(native and abs(gap)*1_000_000_000 <= den*20_000_001)
                row = dict(zip(('case', 'label', 'phase', 'A', 'B'), key))
                row.update(native=gap/den, sampled=nn[i]-nn[j], eligible=int(bool(native)),
                           near=int(near), reversal=int(sampled*native == -1),
                           neutral=int(not native), continuous_lo=cl/(SCALE*den),
                           continuous_hi=ch/(SCALE*den), outer_lo=ol/den, outer_hi=oh/den,
                           inner_lo=il/den, inner_hi=ih/den, status=status, both=int(opposite),
                           strict_native=native, strict_cont=initial, strict_outer=new,
                           denominator=den, gap_num=gap, continuous_num_lo=cl,
                           continuous_num_hi=ch, outer_num_lo=ol, outer_num_hi=oh,
                           inner_num_lo=il, inner_num_hi=ih, witness_lo=h1, witness_hi=h2,
                           max_release_error=err)
                rows.append(row)
    return rows, time.perf_counter()-start


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--workers', type=int, choices=(1, 2, 3, 4, 5, 6), default=4)
    parser.add_argument('--out', type=Path, default=HERE/'results')
    args = parser.parse_args()
    before = time.perf_counter()
    meta = {'started': dt.datetime.now().astimezone().isoformat(), 'inputs': verify_lock(),
            'code': {x: digest(HERE/x) for x in ('lattice.py', 'run.py')},
            'lock_sha256': digest(HERE/'LOCK.sha256'),
            'workers': args.workers, 'python': sys.version, 'platform': platform.platform(),
            'numpy': np.__version__, 'scipy': scipy.__version__, 'nibabel': nib.__version__}
    args.out.mkdir(exist_ok=True, parents=True)
    dest = args.out/'ledger.csv.gz'
    tmp = dest.with_suffix('.partial')
    require(not dest.exists() and not tmp.exists(), 'use a new output directory')
    timings = []
    with tmp.open('xb') as file, gzip.GzipFile(filename='', fileobj=file, mode='wb', mtime=0) as gz, \
            io.TextIOWrapper(gz, encoding='utf-8', newline='') as f, \
            ProcessPoolExecutor(max_workers=args.workers) as pool:
        for k, (rows, elapsed) in enumerate(pool.map(evaluate, cases(), buffersize=2*args.workers), 1):
            if k == 1:
                writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator='\n')
                writer.writeheader()
            require(len(rows) == 120, 'wrong event count')
            writer.writerows(rows)
            timings.append(elapsed)
            if k == 1 or k % 5 == 0:
                print(k, rows[0]['case'], f'{elapsed:.2f}s/case',
                      f'{time.perf_counter()-before:.1f}s elapsed', flush=True)
    require(len(timings) == 100, 'missing volumes')
    tmp.replace(dest)
    meta.update(volumes=len(timings), comparisons=12000, failures=0,
                ended=dt.datetime.now().astimezone().isoformat(),
                elapsed_s=time.perf_counter()-before, worker_s=sum(timings),
                ledger_sha256=digest(dest))
    (args.out/'receipt.json').write_text(json.dumps(meta, indent=2)+'\n', encoding='utf-8')


if __name__ == '__main__':
    main()

