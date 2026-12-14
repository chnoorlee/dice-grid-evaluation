"""Audit every follow-up event and assemble the disjoint final classification."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

import summarize

HERE = Path(__file__).resolve().parent
check = summarize.check
STATUSES = ('attained', 'unknown', 'infeasible', 'lower_bound')


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def passes(prefix):
    names = [p.parent.name for p in HERE.glob(prefix+'[0-9]*/receipt.json')
             if p.parent.name[len(prefix):].isdigit()]
    expected = [prefix+str(n) for n in range(1, len(names)+1)]
    check(names and set(names) == set(expected), prefix+' receipt sequence')
    return expected


def check_plan():
    for line in (HERE/'FOLLOWUP.sha256').read_text().splitlines():
        checksum, path = line.split('  ')
        check(digest(HERE/path) == checksum, f'changed {path}')
    primary = json.loads((HERE/'results/receipt.json').read_text())
    check(primary['lock_sha256'] == digest(HERE/'LOCK.sha256'), 'primary lock')
    for line in (HERE/'LOCK.sha256').read_text().splitlines():
        checksum, path = line.split('  ')
        check(primary['inputs'][path] == checksum, f'changed source digest for {path}')
        if path == 'PROTOCOL.md':
            check(digest(HERE/path) == checksum, 'changed primary protocol')


def read_pass(name, selected, rows):
    meta = json.loads((HERE/name/'receipt.json').read_text())
    events = HERE/name/'events.csv'
    check(digest(events) == meta['events_sha256'], name+' hash')
    check(meta['plan'] == digest(HERE/'FOLLOWUP.sha256'), name+' plan')
    check(not meta['opposite'] and 1 <= meta['workers'] <= 6 and meta['budget'] > 0, name+' params')
    for path, checksum in meta['code'].items():
        check(digest(HERE/path) == checksum, f'{name} changed {path}')
    with events.open(newline='') as f:
        data = list(csv.DictReader(f))
    check([int(x['index']) for x in data] == sorted(selected), name+' selection')
    counts = Counter(x['result'] for x in data)
    check(meta['cases'] == len(data) and meta['counts'] == dict(counts), name+' totals')
    for x in data:
        row = rows[int(x['index'])]
        for field in ('case', 'label', 'A', 'B', 'phase', 'strict_native', 'denominator',
                      'reversal', 'near'):
            check(x[field] == row[field], name+' mismatch '+field)
        check(row['status'] == 'unresolved' and row['eligible'] == '1', name+' scope')
        check(x['result'] in STATUSES and float(x['deterministic_time']) >= 0, name+' status')
        if meta.get('hints') or meta.get('fixed_candidate_counts') or 'HiGHS' in meta.get('budget_unit',''):
            check(x['result'] in ('attained', 'unknown'), name+' use of witness-only search')
        if x['result'] == 'attained':
            check(len(bytes.fromhex(x['mask_sha256'])) == 32, name+' witness hash')
            num, den = int(x['alternate_num']), int(x['denominator'])
            check(int(row['outer_num_lo']) <= num <= int(row['outer_num_hi']), name+' enclosure')
            band = den*5_000_001//10**9
            directed = num*int(x['strict_native'])
            check(directed <= band, name+' insufficient counterexample')
            check(int(x['both']) == (directed < -band), name+' two-order flag')
        else:
            check(not x['alternate_num'] and not x['mask_sha256'] and x['both'] == '0',
                  name+' unexpected witness')
    print(name, len(data), dict(counts))
    return data, meta


def raster(mask, phase):
    """Independent replication and binning of 4 x 4 x 2 subvoxels."""
    import numpy as np
    x = mask.astype(np.int64)
    for axis, scale in enumerate((4, 4, 2)):
        x = x.repeat(scale, axis=axis)
        starts = np.r_[0, np.arange(phase, x.shape[axis], 8)]
        x = np.add.reduceat(x, starts, axis=axis)
    return x


def direct(mask_set, phase):
    import numpy as np
    r, a, b = mask_set
    archive = np.stack([raster(m, phase) for m in (r, a, b, a & b)])
    rr, aa, bb = (int(m.sum()) for m in (r, a, b))
    num = 2*int((r & a).sum())*(rr+bb)-2*int((r & b).sum())*(rr+aa)
    return archive, num, (rr+aa)*(rr+bb)


def verify_witnesses(by_index, rows):
    import run
    import numpy as np
    run.verify_lock()
    replayed = 0
    for k, (case, raw, _) in enumerate(run.cases()):
        for i in range(120*k, 120*k+120):
            if i not in by_index:
                continue
            row = rows[i]
            check(row['case'] == case, 'case order')
            original = (raw == int(row['label']))[[0, run.MODELS.index(row['A'])+1,
                                                   run.MODELS.index(row['B'])+1]]
            phase = int(8*float(row['phase']))
            target, gap, den = direct(original, phase)
            check(gap == int(row['gap_num']) and den == int(row['denominator']), 'source score')
            n = original[0].size
            for name, x in by_index[i]:
                if x['result'] != 'attained':
                    continue
                path = HERE/'private'/name/f'{i:05d}.bin'
                check(digest(path) == x['mask_sha256'], 'private hash '+str(i))
                blob = np.frombuffer(path.read_bytes(), dtype=np.uint8).reshape((3, (n+7)//8))
                bits = np.unpackbits(blob, axis=1)
                check(not bits[:, n:].any(), 'nonzero padding')
                masks = bits[:, :n].reshape(original.shape).astype(bool)
                archive, num, denom = direct(masks, phase)
                check(np.array_equal(target, archive) and denom == den, 'archive '+str(i))
                check(num == int(x['alternate_num']), 'alternate margin '+str(i))
                replayed += 1
    print('Independent raster replays', replayed)
    return replayed


def write_csv(path, data):
    with path.open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(data[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(data)


def classify(rows, names):
    target = {k for k, row in enumerate(rows) if row['status'] == 'unresolved'}
    check(len(target) == 799, 'wrong target')
    by_index = defaultdict(list)
    unknown = {}
    for name in names:
        previous = json.loads((HERE/name/'receipt.json').read_text())['after']
        selected = unknown[previous] if previous else target
        data, _ = read_pass(name, selected, rows)
        unknown[name] = {int(x['index']) for x in data if x['result'] == 'unknown'}
        for x in data:
            by_index[int(x['index'])].append((name, x))
    check(set(by_index) == target, 'coverage')
    final = [dict(x) for x in rows]
    follow = []
    for i in sorted(target):
        outcomes = {name: x for name, x in by_index[i]}
        found = [(name, x) for name, x in outcomes.items() if x['result'] == 'attained']
        strict = [name for name, x in outcomes.items() if x['result'] in ('infeasible', 'lower_bound')]
        check(not (found and strict), 'contradictory outcomes '+str(i))
        status = 'added' if strict else 'no_strict' if found else 'unresolved'
        alternate = mask_hash = ''
        both = '0'
        source = strict[0] if strict else ''
        if found:
            source, best = min(found, key=lambda t: int(t[1]['alternate_num'])*int(t[1]['strict_native']))
            alternate, both, mask_hash = best['alternate_num'], best['both'], best['mask_sha256']
        final[i].update(status=status, both=both)
        record = {key: rows[i][key] for key in ('case', 'label', 'phase', 'A', 'B', 'reversal',
                                                 'near', 'strict_native', 'gap_num', 'denominator')}
        record.update(index=i, status=status, both=both, source=source, alternate_num=alternate,
                      mask_sha256=mask_hash)
        record.update({name: outcomes.get(name, {}).get('result', '') for name in names})
        follow.append(record)
    return by_index, follow, final


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--private', action='store_true', help='require original inputs and witness masks')
    parser.add_argument('--out', type=Path, help='write audited summaries in this folder')
    parser.add_argument('--passes', nargs='+', default=passes('follow'))
    args = parser.parse_args()
    check_plan()
    rows = summarize.read(HERE/'results')
    by_index, follow, final = classify(rows, args.passes)
    if args.private:
        verify_witnesses(by_index, rows)
    revised = [final[i] for i in sorted(by_index)]
    def stats(data):
        # These are decision classifications. Interval widths belong to the primary audit.
        return [{k: v for k, v in row.items() if not k.startswith('mean_')}
                for row in summarize.aggregate(data)]
    follow_stats, full_stats = stats(revised), stats(final)
    for record in follow_stats[:5]+full_stats[:5]:
        print(record)
    if args.out:
        args.out.mkdir(exist_ok=True, parents=True)
        write_csv(args.out/'follow_ledger.csv', follow)
        write_csv(args.out/'follow_summary.csv', follow_stats)
        write_csv(args.out/'final_summary.csv', full_stats)


if __name__ == '__main__':
    main()

