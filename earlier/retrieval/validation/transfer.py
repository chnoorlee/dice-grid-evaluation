"""Replay the unchanged two retrieval policies on the retained Mindboggle panel."""
from pathlib import Path
import csv, hashlib, json, os, sys, tarfile, time
import numpy as np
import nibabel as nib

ROOT = Path(__file__).resolve().parents[1]
HERE = ROOT / "validation"
sys.path.insert(0, str(ROOT / "code"))
from mindboggle import LABELS, CANDIDATE_LABELS, MODELS, EXCLUDED_CASES, MAX_AFFINE_RESIDUAL_MM
from ultracortex import align_lattice, reference_frame
from evaluate import crop
from retrieval import replay, decide
from complete import complete

def digest(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()

def stage(archives, lookup, folder):
    folder.mkdir(parents=True,exist_ok=True)
    remaining = set(lookup)
    for archive in archives:
        print("Verifying",archive.name,flush=True)
        with tarfile.open(archive, "r|gz", bufsize=1<<20) as t:
            for m in t:
                name = m.name.removeprefix("./")
                if name not in lookup:
                    continue
                assert name in remaining and m.isfile()
                dst, expected = lookup[name]
                data = t.extractfile(m).read()
                assert hashlib.sha256(data).hexdigest() == expected, name
                (folder / dst).write_bytes(data)
                remaining.remove(name)
    assert not remaining, sorted(remaining)[:5]

def records(f):
    with f.open(encoding='utf-8-sig',newline='') as fp:
        return list(csv.DictReader(fp))

def prepare(root,folder):
    refs = {r['relative_path']:(r['subject']+'.nii.gz',r['sha256'])
            for r in records(HERE/'mindboggle_inputs.csv') if r['role']=='label'}
    preds = {}
    for line in (HERE/'predictions.sha256').read_text().splitlines():
        h,name=line.split()
        name=name.removeprefix("./")
        preds[name]=(name.replace('/','_'),h)
    expected = {model + "/" + dst for model in MODELS for dst, _ in refs.values()}
    assert len(refs)==101 and set(preds)==expected | {"fastsurfer-vinn/pilot-NKI-RS-22-1.nii.gz"}
    stage([root/'outputs/mindboggle_run/mindboggle_native_predictions.tar.gz'],preds,folder)
    stage(sorted((root/'work_v2/mindboggle_raw').glob('*_volumes.tar.gz')),refs,folder)

def grids(folder,case):
    imgs = [nib.load(folder / (prefix+case+'.nii.gz')) for prefix in ['',*(m+'_' for m in MODELS)]]
    basis,edge=reference_frame(imgs[0])
    data=[align_lattice(im,basis,edge) for im in imgs]
    assert np.allclose(data[0][1],0,atol=1e-10,rtol=0)
    assert all(d[3] <= MAX_AFFINE_RESIDUAL_MM for d in data)
    for label,codes in LABELS.items():
        r=crop(np.isin(data[0][0],codes),data[0][2])
        a,b=[crop(v==CANDIDATE_LABELS[label],s,o) for v,o,s,_ in data[1:]]
        yield label,(r,a,b)

def save(rows,f):
    with (HERE/f).open("w",encoding="utf-8",newline="") as fo:
        writer=csv.DictWriter(fo,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

def main():
    assert __debug__, "Verification requires Python assertions."
    start=time.monotonic()
    root=Path(sys.argv[1]).resolve()
    folder=Path(sys.argv[2]).resolve()
    for k,h in json.loads((HERE/'LOCK.json').read_text())['hashes'].items():
        if k.startswith('review_20261208/'):
            assert digest(ROOT/Path(k).relative_to('review_20261208'))==h,k
    prior={}
    for r in records(HERE/'mindboggle_scores.csv'):
        key=(r['case'],r['label'])
        val=float(r['exact_a']),float(r['exact_b'])
        assert prior.setdefault(key,val)==val
    cases=sorted({k[0] for k in prior})
    assert len(prior)==196 and len(cases)==98 and not set(cases).intersection(EXCLUDED_CASES)
    prepare(root,folder)
    batches,finished=[],[]
    for i,case in enumerate(cases):
        for label,arrays in grids(folder,case):
            key=("Mindboggle",case,label,*MODELS)
            truth=prior[case,label]
            gap=truth[0]-truth[1]
            info=dict(case=case,label=label,gap=gap)
            for row in replay(key,*arrays,4,truth):
                assert row['decision'] in (0,decide(gap,gap))
                batches.append(dict(**info,**row))
            for row in complete(key,*arrays):
                assert row['decision']==decide(gap,gap)
                assert row['lo']-1e-8<=gap<=row['hi']+1e-8
                finished.append(dict(**info,**row))
        print(i+1,case,round(time.monotonic()-start,1),flush=True)
    assert len(batches)==196*35 and len(finished)==196*4
    save(batches,"cortex_budget.csv")
    save(finished,"cortex_completion.csv")
    print("PASS",len(batches),len(finished),max(r['maxerr'] for r in batches))

if __name__=="__main__":
    main()
