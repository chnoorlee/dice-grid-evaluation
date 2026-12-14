"""Build and test a ledger-only supplement using a positive list of files."""
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile

from audit_follow import HERE, digest, passes


def package():
    root = ['LOCK.sha256', 'PROTOCOL.md', 'FOLLOWUP.md', 'FOLLOWUP.sha256',
            'ORDERS.md', 'ORDERS.sha256', 'README.md', 'proof.tex', 'all_tests.log',
            'primary_replay.log', 'private_audit.log', 'public_audit.log']
    root.extend(path.name for path in sorted(HERE.glob('*.py')))
    for name in passes('follow')+passes('orders')+['fov']:
        root.extend([f'{name}/receipt.json', f'{name}/events.csv'])
    root.extend(['results/receipt.json', 'results/ledger.csv.gz', 'results/summary.csv'])
    root.extend(['final/'+x for x in ('follow_summary.csv', 'follow_ledger.csv', 'final_summary.csv',
                                       'orders_summary.csv', 'orders_ledger.csv')])
    # Emit a flat manifest relative to the extracted supplement.
    manifest = ''.join(f'{digest(HERE/x)}  {x}\n' for x in root)
    (HERE/'MANIFEST.sha256').write_bytes(manifest.encode('ascii'))
    root.append('MANIFEST.sha256')
    dest = HERE/'Task04_lattice_supplement.zip'
    with ZipFile(dest, 'w', compression=ZIP_DEFLATED) as z:
        for name in root:
            z.write(HERE/name, 'lattice/'+name)
    with TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        with ZipFile(dest) as z:
            for name in root:
                path = tmp/'lattice'/name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(z.read('lattice/'+name))
                if digest(path) != digest(HERE/name):
                    raise ValueError(name)
        subprocess.run([sys.executable, '-B', 'verify.py'], cwd=tmp/'lattice', check=True)
    print(dest.name, len(root), 'files', dest.stat().st_size, 'bytes', digest(dest))


if __name__ == '__main__':
    package()

