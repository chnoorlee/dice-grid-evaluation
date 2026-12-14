"""Search for both strict orders wherever the primary intervals leave it open."""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import run
import summarize
import follow13 as follow2
import ortools

HERE = run.HERE


def target(rows):
    selected = {}
    for i, row in enumerate(rows):
        den = int(row['denominator'])
        def has_sign(name, sign):
            side = 'lo' if sign == -1 else 'hi'
            return run.strict(int(row[name+'_num_'+side]), den) == sign
        known = [sign for sign in (-1, 1) if has_sign('inner', sign)]
        run.require(known, 'no strict attained sign')
        if len(known) == 1 and has_sign('outer', -known[0]):
            selected[i] = known[0]
    run.require(len(selected) == 1880, 'unexpected scope')
    return selected


def jobs(rows, selected, args):
    for item in follow2.requests(rows, selected):
        i, row, shape, phase, archive = item
        # The known strict sign can differ from the original (neutral) label.
        query = (i, dict(row, strict_native=selected[i]), shape, phase, archive)
        yield query, args.budget, args.seed, True


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--workers', type=int, choices=range(1, 7), default=5)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--budget', type=float, default=1.5)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--after', type=Path)
    args = parser.parse_args()
    start = time.perf_counter()
    for fname in ('FOLLOWUP.sha256', 'ORDERS.sha256'):
        for line in (HERE/fname).read_text().splitlines():
            checksum, path = line.split('  ')
            run.require(run.digest(HERE/path) == checksum, path)
    run.verify_lock()
    rows = summarize.read(HERE/'results')
    selected = target(rows)
    if args.after:
        with (args.after/'events.csv').open(newline='') as f:
            previous = list(csv.DictReader(f))
        selected = {int(x['index']): selected[int(x['index'])] for x in previous
                    if x['result'] == 'unknown'}
    args.out.mkdir(parents=True, exist_ok=True)
    private = HERE/'private'/args.out.name
    private.mkdir(parents=True, exist_ok=True)
    meta = {'started': dt.datetime.now().astimezone().isoformat(), 'plan': run.digest(HERE/'ORDERS.sha256'),
            'code': {x: run.digest(HERE/x) for x in ('compact.py', 'exact.py', 'consistency.py', 'cuts.py', 'follow13.py', 'orders_cuts.py')},
            'workers': args.workers, 'budget': args.budget, 'seed': args.seed,
            'after': args.after.name if args.after else '', 'opposite': True,
            'ortools': ortools.__version__}
    counts = Counter()
    with (args.out/'events.csv').open('x', newline='') as f, \
            ProcessPoolExecutor(max_workers=args.workers) as pool:
        for k, (result, payload) in enumerate(
                pool.map(follow2.one, jobs(rows, selected, args), buffersize=3*args.workers), 1):
            result['known_sign'] = result.pop('strict_native')
            if k == 1:
                writer = csv.DictWriter(f, fieldnames=list(result), lineterminator='\n')
                writer.writeheader()
            writer.writerow(result)
            if payload:
                (private/f"{result['index']:05d}.bin").write_bytes(payload)
            counts[result['result']] += 1
            if k % 50 == 0 or k == len(selected):
                f.flush()
                print(k, counts, round(time.perf_counter()-start, 2), flush=True)
    run.require(sum(counts.values()) == len(selected), 'incomplete run')
    meta.update(ended=dt.datetime.now().astimezone().isoformat(),
                elapsed_s=time.perf_counter()-start, cases=len(selected), counts=counts,
                events_sha256=run.digest(args.out/'events.csv'))
    (args.out/'receipt.json').write_text(json.dumps(meta, indent=2)+'\n')


if __name__ == '__main__':
    main()

