"""Try to construct a binary counterexample. Never certify with mask hints."""
import argparse
import csv
import datetime as dt
import hashlib
import json
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor

import run
import summarize
import compact
import numpy as np
import ortools

HERE = run.HERE
cp = compact.cp


def solve(request):
    i, row, masks, budget, opposite, sign = request
    g = run.Lattice(masks.shape[1:], int(8*float(row['phase'])))
    r, a, b = masks
    archive = [g.archive(q) for q in (r, a, b, a & b)]
    model, fixed, variables, ca, cb, target = compact.build(g, archive, sign, opposite)
    if sign == -1:
        a, b = b, a
    for indexes, bits in zip(variables, (r, a & ~b, b & ~a, a & b), strict=True):
        counts = np.add.reduceat(bits.ravel().astype(int), g.starts)
        for group, variable in indexes.items():
            if indexes is not variables[0]:
                model.add(variable == int(counts[group]))
    # Find a nearby feasible point and prefer the original counts where possible.
    solver = cp.CpSolver()
    params = solver.parameters
    params.num_workers = 1
    params.random_seed = 0
    params.linearization_level = 2
    params.use_exact_lp_reason = True
    params.max_deterministic_time = float(budget)
    params.repair_hint = False
    params.hint_conflict_limit = 25000
    status = solver.solve(model)
    used = solver.response_proto.deterministic_time
    result, payload, digest, num, both = 'unknown', None, '', '', 0
    run.require(status != cp.MODEL_INVALID, 'invalid search')
    if status in (cp.FEASIBLE, cp.OPTIMAL):
        for d in range(4):
            for group, var in variables[d].items():
                fixed[group, d] = solver.value(var)
        alt = compact.realize(g, fixed, ca, cb, 1)
        if sign == -1:
            alt = alt[[0, 2, 1]]
            ca, cb = cb, ca
        num = compact.check_example(g, archive, alt, ca, cb, 1)
        run.require(sign*num <= target and int(row['outer_num_lo']) <= num <= int(row['outer_num_hi']),
                    'invalid counterexample')
        both = int(run.strict(num, int(row['denominator'])) == -sign)
        payload = np.packbits(alt, axis=1).tobytes()
        digest = hashlib.sha256(payload).hexdigest()
        result = 'attained'
    out = {key: row[key] for key in ('case', 'label', 'A', 'B', 'phase', 'strict_native',
                                      'denominator', 'reversal', 'near')}
    out.update(index=i, result=result, alternate_num=num, both=both,
               deterministic_time=used, mask_sha256=digest, known_sign=sign)
    return out, payload


def jobs(rows, selected, budget, opposite):
    for k, (case, raw, _) in enumerate(run.cases()):
        for i in range(120*k, 120*k+120):
            if i not in selected:
                continue
            row = rows[i]
            run.require(case == row['case'], 'case order')
            masks = (raw == int(row['label']))[[0, 1+run.MODELS.index(row['A']),
                                                 1+run.MODELS.index(row['B'])]]
            yield i, row, masks, budget, opposite, selected[i]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--workers', type=int, choices=range(1, 7), default=5)
    parser.add_argument('--out', type=run.Path, required=True)
    parser.add_argument('--budget', type=float, default=2.0)
    parser.add_argument('--after', type=run.Path, required=True)
    args = parser.parse_args()
    start = time.perf_counter()
    for line in (HERE/'FOLLOWUP.sha256').read_text().splitlines():
        checksum, path = line.split('  ')
        run.require(run.digest(HERE/path) == checksum, path)
    run.verify_lock()
    rows = summarize.read(HERE/'results')
    with (args.after/'events.csv').open(newline='') as f:
        previous = list(csv.DictReader(f))
    selected = {int(x['index']): int(x['strict_native']) for x in previous if x['result'] == 'unknown'}
    run.require(all(rows[i]['status'] == 'unresolved' for i in selected), 'scope')
    args.out.mkdir(parents=True, exist_ok=True)
    private = HERE/'private'/args.out.name
    private.mkdir(parents=True, exist_ok=True)
    meta = {'started': dt.datetime.now().astimezone().isoformat(), 'plan': run.digest(HERE/'FOLLOWUP.sha256'),
            'code': {x: run.digest(HERE/x) for x in ('compact.py', 'exact.py', 'restricted.py')},
            'workers': args.workers, 'budget': args.budget, 'seed': 0, 'hints': False, 'fixed_candidate_counts': True,
            'after': args.after.name, 'opposite': False, 'ortools': ortools.__version__}
    counts = Counter()
    with (args.out/'events.csv').open('x', newline='') as f, \
            ProcessPoolExecutor(max_workers=args.workers) as pool:
        for k, (result, payload) in enumerate(
                pool.map(solve, jobs(rows, selected, args.budget, False), buffersize=3*args.workers), 1):
            if k == 1:
                writer = csv.DictWriter(f, fieldnames=list(result), lineterminator='\n')
                writer.writeheader()
            writer.writerow(result)
            if payload:
                (private/f"{result['index']:05d}.bin").write_bytes(payload)
            counts[result['result']] += 1
            print(k, counts, round(time.perf_counter()-start, 2), flush=True)
    run.require(sum(counts.values()) == len(selected), 'incomplete run')
    meta.update(ended=dt.datetime.now().astimezone().isoformat(),
                elapsed_s=time.perf_counter()-start, cases=len(selected), counts=counts,
                events_sha256=run.digest(args.out/'events.csv'))
    (args.out/'receipt.json').write_text(json.dumps(meta, indent=2)+'\n')


if __name__ == '__main__':
    main()

