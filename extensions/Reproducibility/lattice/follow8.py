"""Unresolved archive follow-up. Keep private witness masks local."""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import hashlib
import json
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import run
import summarize
import construct3 as exact
import numpy as np
import ortools

HERE = run.HERE


def requests(rows, selected):
    for k, (case, raw, _) in enumerate(run.cases()):
        for index in range(120*k, 120*(k+1)):
            if index not in selected:
                continue
            row = rows[index]
            run.require(case == row['case'], 'case order')
            r, a, b = (raw == int(row['label']))[[0, 1+run.MODELS.index(row['A']),
                                                 1+run.MODELS.index(row['B'])]]
            grid = run.Lattice(r.shape, int(float(row['phase'])*8))
            archive = [grid.archive(m) for m in (r, a, b, a & b)]
            yield index, row, grid.shape, grid.phase, archive


def one(request):
    (index, row, shape, phase, archive), budget, seed, opposite = request
    sign, den = int(row['strict_native']), int(row['denominator'])
    grid = run.Lattice(shape, phase)
    result, masks, num, used = exact.test_feasible(grid, archive, sign, budget, opposite, seed=seed)
    payload, digest = None, ''
    both, num_actual = 0, ''
    if result == 'attained':
        num_actual = sign*num
        run.require(int(row['outer_num_lo']) <= num_actual <= int(row['outer_num_hi']),
                    'counterexample outside primary enclosure')
        both = int(run.strict(num_actual, den) == -sign)
        payload = np.packbits(masks, axis=1).tobytes()
        digest = hashlib.sha256(payload).hexdigest()
    out = {key: row[key] for key in ('case', 'label', 'A', 'B', 'phase', 'strict_native',
                                      'denominator', 'reversal', 'near')}
    out.update(index=index, result=result, alternate_num=num_actual, both=both,
               deterministic_time=used, mask_sha256=digest)
    return out, payload


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--workers', type=int, choices=range(1, 7), default=5)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--budget', type=float, default=2.0)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--after', type=Path)
    parser.add_argument('--opposite', action='store_true')
    args = parser.parse_args()
    start = time.perf_counter()
    for line in (HERE/'FOLLOWUP.sha256').read_text().splitlines():
        checksum, path = line.split('  ')
        run.require(run.digest(HERE/path) == checksum, path)
    run.verify_lock()
    rows = summarize.read(HERE/'results')
    selected = {i for i, row in enumerate(rows) if row['status'] == 'unresolved'}
    run.require(len(selected) == 799, 'follow-up target')
    if args.after:
        with (args.after/'events.csv').open(newline='') as f:
            previous = list(csv.DictReader(f))
        subset = {int(row['index']) for row in previous if row['result'] == 'unknown'}
        run.require(subset <= selected, 'unanticipated selection')
        selected = subset
    args.out.mkdir(parents=True, exist_ok=True)
    private = HERE/'private'/args.out.name
    private.mkdir(parents=True, exist_ok=True)
    meta = {'started': dt.datetime.now().astimezone().isoformat(), 'plan': run.digest(HERE/'FOLLOWUP.sha256'),
            'code': {x: run.digest(HERE/x) for x in ('compact.py', 'exact.py', 'construct3.py', 'follow8.py')},
            'workers': args.workers, 'budget_unit': 'HiGHS wall seconds per event, no deterministic CP time', 'budget': args.budget, 'seed': args.seed,
            'after': args.after.name if args.after else '', 'opposite': args.opposite,
            'ortools': ortools.__version__}
    counts = Counter()
    jobs = ((item, args.budget, args.seed, args.opposite) for item in requests(rows, selected))
    with (args.out/'events.csv').open('x', newline='') as f, \
            ProcessPoolExecutor(max_workers=args.workers) as pool:
        for k, (result, payload) in enumerate(pool.map(one, jobs, buffersize=3*args.workers), 1):
            if k == 1:
                writer = csv.DictWriter(f, fieldnames=list(result), lineterminator='\n')
                writer.writeheader()
            writer.writerow(result)
            if payload:
                (private/f"{result['index']:05d}.bin").write_bytes(payload)
            counts[result['result']] += 1
            if k % 25 == 0 or k == len(selected):
                f.flush()
                print(k, counts, round(time.perf_counter()-start, 2), flush=True)
    run.require(sum(counts.values()) == len(selected), 'incomplete run')
    meta.update(ended=dt.datetime.now().astimezone().isoformat(),
                elapsed_s=time.perf_counter()-start, cases=len(selected), counts=counts,
                events_sha256=run.digest(args.out/'events.csv'))
    (args.out/'receipt.json').write_text(json.dumps(meta, indent=2)+'\n')


if __name__ == '__main__':
    main()

