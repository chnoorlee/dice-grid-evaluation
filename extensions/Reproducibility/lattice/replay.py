"""Replay one or more historical stages into a fresh private directory."""
import argparse
import csv
import gzip
import json
from pathlib import Path
import subprocess
import sys

from audit_follow import HERE, check, digest, passes


def command(stage, folder):
    script = None
    flags = []
    if stage == 'results':
        script, flags = 'run.py', ['--workers', '5']
    elif stage == 'fov':
        script = 'fov.py'
    else:
        meta = json.loads((HERE/stage/'receipt.json').read_text())
        scripts = [f for f in meta['code'] if f.startswith('orders' if stage.startswith('orders')
                                                          else 'follow')]
        if stage in ('follow5', 'follow10'):
            scripts = ['repair.py' if stage == 'follow5' else 'restricted.py']
        check(len(scripts) == 1, 'ambiguous replay command')
        script = scripts[0]
        flags = ['--workers', str(meta['workers']), '--budget', str(meta['budget'])]
        if meta['seed']:
            flags.extend(['--seed', str(meta['seed'])])
        if meta['after']:
            # Use the exact frozen selection for each historical comparison.
            flags.extend(['--after', meta['after']])
    return [sys.executable, script, '--out', str(folder), *flags]


def compare(stage, out):
    if stage in ('results', 'fov'):
        path = 'ledger.csv.gz' if stage == 'results' else 'events.csv'
        same = digest(HERE/stage/path) == digest(out/path)
        print(stage, 'byte-identical ledger', same)
        if not same:
            opener = gzip.open if path.endswith('.gz') else open
            with opener(HERE/stage/path, 'rt', encoding='utf-8') as ref, \
                    opener(out/path, 'rt', encoding='utf-8') as new:
                for i, (a, b) in enumerate(zip(ref, new, strict=True), 1):
                    check(a == b, f'{stage} ledger differs at line {i}')
            print(stage, 'same text after decompression and newline normalization')
        return
    def events(folder):
        with (folder/'events.csv').open(newline='') as f:
            return list(csv.DictReader(f))
    changed, lost, extra = 0, 0, 0
    for old, new in zip(events(HERE/stage), events(out), strict=True):
        check(new['index'] == old['index'], 'changed event selection')
        a, b = old['result'], new['result']
        changed += int(a != b)
        lost += int(a != 'unknown' and b == 'unknown')
        extra += int(a == 'unknown' and b != 'unknown')
        if a != 'unknown' and b != 'unknown':
            check((a == 'attained') == (b == 'attained'), 'contradiction '+old['index'])
    print(stage, 'changed statuses', changed, 'lost', lost, 'newly resolved', extra)


def main():
    available = ['results', 'fov', *passes('follow'), *passes('orders')]
    parser = argparse.ArgumentParser()
    parser.add_argument('stages', nargs='+', choices=['all', *available])
    parser.add_argument('--execute', action='store_true', help='run searches, otherwise print commands')
    parser.add_argument('--folder', type=Path, default=HERE/'rerun')
    args = parser.parse_args()
    stages = available if 'all' in args.stages else args.stages
    for stage in stages:
        output = args.folder.resolve()/('rerun_'+stage)
        argv = command(stage, output)
        print(*argv[1:], flush=True)
        if args.execute:
            check(not output.exists() and not (HERE/'private'/output.name).exists(),
                  'choose a clean replay location')
            subprocess.run(argv, cwd=HERE, check=True)
            compare(stage, output)


if __name__ == '__main__':
    main()

