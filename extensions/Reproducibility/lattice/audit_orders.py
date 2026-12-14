"""Replay every two-sign witness and partition all 12,000 decision events."""
import argparse
import csv
import itertools
import json
from collections import Counter, defaultdict
from pathlib import Path

import summarize
from audit_follow import HERE, passes, check, check_plan, classify, digest, verify_witnesses, write_csv

TYPES = ('baseline', 'added', 'both', 'one_plus_deadband', 'opposite_unresolved', 'decision_unresolved')


def known_signs(row, which):
    den = int(row['denominator'])
    bound = den*5_000_001//10**9
    signs = set()
    if int(row[which+'_num_lo']) < -bound:
        signs.add(-1)
    if int(row[which+'_num_hi']) > bound:
        signs.add(1)
    return signs


def audit(rows, names):
    for line in (HERE/'ORDERS.sha256').read_text().splitlines():
        checksum, path = line.split('  ')
        check(digest(HERE/path) == checksum, 'changed '+path)
    target = {}
    for i, row in enumerate(rows):
        inner, outer = known_signs(row, 'inner'), known_signs(row, 'outer')
        check(inner and inner <= outer, 'invalid known signs')
        if len(inner) == 1 and len(outer) == 2:
            target[i] = next(iter(inner))
    check(len(target) == 1880, 'two-sign scope')
    by_index = defaultdict(list)
    unknown = {}
    for name in names:
        meta = json.loads((HERE/name/'receipt.json').read_text())
        events = HERE/name/'events.csv'
        check(digest(events) == meta['events_sha256'], name+' hash')
        check(meta['plan'] == digest(HERE/'ORDERS.sha256'), name+' plan')
        check(meta['opposite'] and 1 <= meta['workers'] <= 6 and meta['budget'] > 0, name+' params')
        for path, checksum in meta['code'].items():
            check(digest(HERE/path) == checksum, f'{name} changed {path}')
        with events.open(newline='') as f:
            data = list(csv.DictReader(f))
        after = meta['after']
        if isinstance(after, list):
            selected = set.intersection(*(unknown[n] for n in after))
        else:
            selected = unknown[after] if after else set(target)
        check([int(x['index']) for x in data] == sorted(selected), name+' selection')
        counts = Counter(x['result'] for x in data)
        check(meta['cases'] == len(data) and meta['counts'] == dict(counts), name+' totals')
        print(name, len(data), dict(counts))
        unknown[name] = {int(x['index']) for x in data if x['result'] == 'unknown'}
        for x in data:
            i = int(x['index'])
            row = rows[i]
            for k in ('case', 'label', 'phase', 'A', 'B', 'denominator', 'reversal', 'near'):
                check(x[k] == row[k], name+' key '+k)
            sign = int(x['known_sign'])
            check(sign == target[i], 'wrong direction')
            check(x['result'] in ('unknown', 'attained', 'infeasible'), name+' status')
            check(float(x['deterministic_time']) >= 0, name+' time')
            if x['result'] == 'attained':
                check(len(bytes.fromhex(x['mask_sha256'])) == 32, 'witness hash')
                num, den = int(x['alternate_num']), int(row['denominator'])
                check(int(row['outer_num_lo']) <= num <= int(row['outer_num_hi']), 'outer interval')
                check(sign*num*10**9 < -den*5_000_001 and x['both'] == '1', 'wrong score')
            else:
                check(not x['mask_sha256'] and not x['alternate_num'] and x['both'] == '0', 'payload')
            by_index[i].append((name, x))
    check(set(by_index) == set(target), 'coverage')
    return by_index


def classify_orders(rows, by_index, names):
    for i, row in enumerate(rows):
        query = dict(by_index.get(i, []))
        attained = [name for name, x in query.items() if x['result'] == 'attained']
        ruled = [name for name, x in query.items() if x['result'] == 'infeasible']
        check(not (attained and ruled), 'conflicting results')
        status = row['status']
        source = ''
        if status in ('baseline', 'added'):
            check(not attained, 'witness contradicts strict decision')
            result = status
        elif row['both'] == '1' or attained:
            check(not ruled, 'two known orders conflict')
            result = 'both'
            source = 'inner' if row['both'] == '1' else attained[0]
        elif status == 'unresolved':
            result = 'decision_unresolved'
        elif len(known_signs(row, 'outer')) == 1 or ruled:
            result = 'one_plus_deadband'
            source = 'outer' if not ruled else ruled[0]
        else:
            result = 'opposite_unresolved'
        record = {k: row[k] for k in ('case', 'label', 'phase', 'A', 'B', 'eligible', 'reversal',
                                      'near', 'neutral', 'strict_native', 'denominator', 'gap_num')}
        known = sorted(known_signs(row, 'inner'))
        record.update(index=i, decision=status, decomposition=result,
                      known_sign=known[0] if len(known) == 1 else 'both', source=source)
        record.update({name: query.get(name, {}).get('result', '') for name in names})
        yield record


def statistics(rows):
    for label, phase, group in itertools.product(('all', '1', '2'), ('all', *summarize.PHASES),
                                                 summarize.GROUPS):
        subset = [r for r in rows if (label == 'all' or r['label'] == label)
                  and (phase == 'all' or r['phase'] == phase)
                  and (group == 'all' or r[group] == '1')]
        counts = Counter(x['decomposition'] for x in subset)
        check(sum(counts[k] for k in TYPES) == len(subset), 'unclassified event')
        yield dict(label=label, phase=phase, group=group, events=len(subset),
                   **{key: counts[key] for key in TYPES},
                   cases=len({x['case'] for x in subset}),
                   **{'cases_'+key: len({x['case'] for x in subset if x['decomposition'] == key})
                      for key in TYPES})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--private', action='store_true')
    parser.add_argument('--out', type=Path)
    parser.add_argument('--passes', nargs='+', default=passes('follow'))
    parser.add_argument('--orders', nargs='+', default=passes('orders'))
    args = parser.parse_args()
    check_plan()
    primary = summarize.read(HERE/'results')
    _, _, rows = classify(primary, args.passes)
    by_index = audit(primary, args.orders)
    if args.private:
        verify_witnesses(by_index, primary)
    events = list(classify_orders(rows, by_index, args.orders))
    stats = list(statistics(events))
    for record in stats[:5]:
        print(record)
    if args.out:
        args.out.mkdir(exist_ok=True, parents=True)
        write_csv(args.out/'orders_summary.csv', stats)
        write_csv(args.out/'orders_ledger.csv', events)


if __name__ == '__main__':
    main()

