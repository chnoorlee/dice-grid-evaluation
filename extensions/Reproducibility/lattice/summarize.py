"""Portable ledger audit & stratum summary. No original masks needed."""
import argparse
import csv
import gzip
import hashlib
import itertools
import json
from collections import Counter
from pathlib import Path
from statistics import mean

HERE = Path(__file__).resolve().parent
STATUS = ('baseline', 'added', 'no_strict', 'unresolved')
GROUPS = ('all', 'eligible', 'reversal', 'near', 'neutral')
PHASES = ('0.125', '0.375', '0.625', '0.875')
MODELS = ('plain', 'residual', 'dense', 'gated', 'dilated', 'se')


def check(ok, msg):
    if not ok:
        raise ValueError(msg)


def read(folder):
    path = folder/'ledger.csv.gz'
    meta = json.loads((folder/'receipt.json').read_text())
    check(meta['ledger_sha256'] == hashlib.sha256(path.read_bytes()).hexdigest(), 'ledger hash')
    with gzip.open(path, 'rt', newline='') as f:
        rows = list(csv.DictReader(f))
    cases = list(dict.fromkeys(r['case'] for r in rows))
    check(len(cases) == 100 and len(rows) == 12000, 'cohort')
    index = itertools.product(cases, ('1', '2'), PHASES, itertools.combinations(MODELS, 2))
    for row, (case, label, phase, (a, b)) in zip(rows, index, strict=True):
        check([row[x] for x in ('case', 'label', 'phase', 'A', 'B')] ==
              [case, label, phase, a, b], 'key')
        den = int(row['denominator'])
        gap = int(row['gap_num'])
        check(den > 0 and gap/den == float(row['native']), 'gap')
        classifs = []
        bounds = []
        for name, mul in (('continuous', 32), ('outer', 1), ('inner', 1)):
            lo, hi = [int(row[f'{name}_num_{x}']) for x in ('lo', 'hi')]
            check(lo/(mul*den) == float(row[name+'_lo']) and hi/(mul*den) ==
                  float(row[name+'_hi']), 'bounds')
            bounds.append((lo*(32//mul), hi*(32//mul)))
            classifs.append(int(lo*10**9 > 5000001*den*mul)
                            - int(hi*10**9 < -5000001*den*mul))
        (cl, ch), (ol, oh), (il, ih) = bounds
        check(cl <= ol <= il <= 32*gap <= ih <= oh <= ch, 'nested bounds')
        first, outer, inner = classifs
        native = int(gap*10**9 > 5000001*den)-int(gap*10**9 < -5000001*den)
        check([native, first, outer] ==
              [int(row[x]) for x in ('strict_native', 'strict_cont', 'strict_outer')], 'sign')
        status = 'baseline' if first else 'added' if outer else 'unresolved' if inner else 'no_strict'
        check(status == row['status'], 'classification')
        check(int(row['both']) == (min(-il, ih)*10**9 > 5000001*den*32), 'both orders')
        samp = float(row['sampled'])
        check([int(row[k]) for k in GROUPS[1:]] ==
              [bool(native), native*samp < -.005000001,
               bool(native and abs(gap)*10**9 <= 20000001*den), not native], 'stratum')
        check(float(row['max_release_error']) < 1e-12, 'mismatch')
        for end in ('lo', 'hi'):
            check(len(bytes.fromhex(row['witness_'+end])) == 32, 'digest')
    return rows


def aggregate(rows):
    for label, phase, group in itertools.product(('all', '1', '2'), ('all', *PHASES), GROUPS):
        selected = [r for r in rows if (label == 'all' or r['label'] == label)
                    and (phase == 'all' or r['phase'] == phase)
                    and (group == 'all' or r[group] == '1')]
        counts = Counter(r['status'] for r in selected)
        stats = dict(label=label, phase=phase, group=group, events=len(selected),
                     **{k: counts[k] for k in STATUS},
                     both=sum(int(r['both']) for r in selected),
                     cases=len({r['case'] for r in selected}),
                     cases_added=len({r['case'] for r in selected if r['status'] == 'added'}),
                     cases_both=len({r['case'] for r in selected if r['both'] == '1'}))
        for name in ('continuous', 'outer', 'inner'):
            stats['mean_'+name+'_width'] = mean(
                float(r[name+'_hi'])-float(r[name+'_lo']) for r in selected) if selected else ''
        yield stats


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('folder', type=Path, nargs='?', default=HERE/'results')
    folder = parser.parse_args().folder
    rows = read(folder)
    summaries = list(aggregate(rows))
    with (folder/'summary.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(summaries[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(summaries)
    print('PASS', len(rows), 'comparisons, max release error',
          max(float(r['max_release_error']) for r in rows))
    for row in summaries[:5]:
        print(row)


if __name__ == '__main__':
    main()

