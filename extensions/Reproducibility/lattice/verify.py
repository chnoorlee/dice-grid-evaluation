"""Recreate the published summaries using standard Python, optionally replay masks."""
import argparse
import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import audit_follow as follow
import audit_orders as orders
import summarize

HERE = follow.HERE
check = follow.check


def audit_field(rows):
    path = HERE/'fov/events.csv'
    meta = json.loads((HERE/'fov/receipt.json').read_text())
    check(follow.digest(path) == meta['ledger_sha256'], 'field control ledger')
    check(follow.digest(HERE/'LOCK.sha256') == meta['inputs_lock'], 'field source lock')
    for name, checksum in meta['code'].items():
        check(follow.digest(HERE/name) == checksum, 'field code '+name)
    with path.open(newline='') as f:
        events = list(csv.DictReader(f))
    check(len(events) == meta['events'] == 12000, 'field control scope')
    for i, (r, e) in enumerate(zip(rows, events, strict=True)):
        check(i == int(e['index']) and all(r[k] == e[k] for k in ('case', 'label', 'phase', 'A', 'B')),
              'field key')
        lo, hi, den = (int(e[k]) for k in ('numerator_lo', 'numerator_hi', 'denominator'))
        cl, ch = int(r['continuous_num_lo']), int(r['continuous_num_hi'])
        check(den == 32*int(r['denominator']) and
              cl <= lo <= 32*int(r['outer_num_lo']) <= 32*int(r['outer_num_hi']) <= hi <= ch,
              'field nesting')
        check(int(e['changed']) == ((lo, hi) != (cl, ch)), 'field change flag')
        check(float(e['width_reduction']) == (ch-cl-hi+lo)/den, 'field width')
        sign = int(lo*10**9 > 5_000_001*den)-int(hi*10**9 < -5_000_001*den)
        check(int(e['strict']) == sign and r['strict_cont'] == e['original_strict'], 'field sign')
    check(sum(int(x['changed']) for x in events) == meta['changed'] == 0, 'field changes')
    check(sum(bool(int(x['strict'])) for x in events) == meta['fov_strict'] ==
          meta['original_strict'] == 1, 'field classification')
    check(meta['max_width_reduction'] == meta['mean_width_reduction'] == 0, 'field receipt')


def audit(args, folder):
    follow.check_plan()
    primary = summarize.read(HERE/'results')
    audit_field(primary)
    by_index, follow_rows, final = follow.classify(primary, follow.passes('follow'))
    order_names = follow.passes('orders')
    opposition = orders.audit(primary, order_names)
    if args.private:
        follow.verify_witnesses(by_index, primary)
        follow.verify_witnesses(opposition, primary)
    revised = [final[i] for i in sorted(by_index)]
    def stats(rows):
        return [{k: v for k, v in row.items() if not k.startswith('mean_')}
                for row in summarize.aggregate(rows)]
    events = list(orders.classify_orders(final, opposition, order_names))
    summary = list(orders.statistics(events))
    results = {
        'follow_ledger.csv': follow_rows,
        'follow_summary.csv': stats(revised),
        'final_summary.csv': stats(final),
        'orders_ledger.csv': events,
        'orders_summary.csv': summary,
    }
    folder.mkdir(parents=True, exist_ok=True)
    for name, records in results.items():
        follow.write_csv(folder/name, records)
        if not args.out:
            check(follow.digest(folder/name) == follow.digest(HERE/'final'/name), name)
    print('Field control unchanged in all 12,000 comparisons.')
    for x in summary[:5]:
        print(x['group'], x['events'], {k: x[k] for k in orders.TYPES})
    print('PASS', 'including private witness replay' if args.private else 'public ledger audit only')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--private', action='store_true', help='replay every search witness from raw inputs')
    parser.add_argument('--out', type=Path, help='regenerate instead of comparing the five final tables')
    args = parser.parse_args()
    if args.out:
        audit(args, args.out)
    else:
        with TemporaryDirectory() as tmp:
            audit(args, Path(tmp))


if __name__ == '__main__':
    main()

