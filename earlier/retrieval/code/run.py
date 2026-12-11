"""Run from the study directory on Linux. No cohort-dependent selection."""
import csv,gzip,json,hashlib,os,time,sys,socket,multiprocessing,zipfile,zlib
from collections import Counter,defaultdict
from pathlib import Path
import numpy as np
import nibabel as nib
import scipy
import panels
from amos22 import STRUCTURES
from ultracortex import reference_frame,align_lattice
from evaluate import crop,native_spacing
from metadata import rows,D
from retrieval import replay

OUT=D/'results'
ROOT=Path(os.environ.get('AMOS_ROOT',Path.home()/'media_amos2022'))
def sha(path):
    with path.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

def amos(c):
    imgs=[]
    for base,r in [('raw',refs[c]),('predictions',pred[c,'totalseg']),('predictions',pred[c,'swin'])]:
        f=ROOT/base/r['path']
        assert sha(f)==r['sha256'],str(f)
        imgs.append(nib.load(f))
    basis,edge=reference_frame(imgs[0])
    arrays=[align_lattice(im,basis,edge) for im in imgs]
    assert np.allclose(arrays[0][1],0,rtol=0,atol=1e-10)
    arrays[0]=(arrays[0][0],np.zeros(3),*arrays[0][2:])
    for l,codes in STRUCTURES.items():
        if not (arrays[0][0]==codes[0]).any():continue
        yield (l,'totalseg','swin'),[crop(x==v,s,o) for (x,o,s,_),v in zip(arrays,codes,strict=True)]

def kits(c):
    name=c+'.nii.gz'
    ref=nib.load(D/'data/kits19'/name)
    sp=native_spacing(ref)
    xs=[np.asanyarray(ref.dataobj)]
    for model in ['resunet','unet']:
        with zipfile.ZipFile(D/f'data/kits19-{model}-modified.zip') as z:
            member,=[s for s in z.namelist() if Path(s).name==name]
            im=nib.Nifti1Image.from_bytes(gzip.decompress(z.read(member)))
            assert im.shape==ref.shape and np.allclose(im.affine,ref.affine,atol=1e-5,rtol=0)
            xs.append(np.asanyarray(im.dataobj))
    for val,l in [(1,'kidney'),(2,'tumor')]:
        if (xs[0]==val).any():
            yield (l,'resunet','unet'),[crop(x==val,sp) for x in xs]

def other(p,c,stack):
    names=panels.models if p=='MRI' else panels.km
    for label in ([1,2] if p=='MRI' else [1]):
        gs=[crop(x==label,np.ones(x.ndim)) for x in stack]
        g=dict(zip(names,gs[1:],strict=True))
        for _,_,l,a,b in bycase[p,c]:
            if l==str(label):yield (l,a,b),[gs[0],g[a],g[b]]

def worker(t):
    p,c,stack=t
    path=OUT/'shards'/f'{p}_{c}.csv.gz'
    gen=amos(c) if p=='AMOS' else kits(c) if p=='KiTS' else other(p,c,stack)
    seen=set()
    w=None
    tmp=path.with_suffix('.tmp')
    with gzip.open(tmp,'wt',newline='',compresslevel=3) as out:
        for suffix,(r,a,b) in gen:
            key=(p,c,*suffix)
            assert key not in seen
            seen.add(key)
            rec=meta[key]
            for side in ((8,16) if p=='Kvasir' else (4,8)):
                for record in replay(key,r,a,b,side,(rec['exact_a'],rec['exact_b'])):
                    row=dict(uid=rec['uid'],**record)
                    if w is None:
                        w=csv.DictWriter(out,fieldnames=list(row))
                        w.writeheader()
                    w.writerow(row)
    assert seen==set(bycase[p,c]),(p,c,seen)
    os.replace(tmp,path)
    return p,c,len(seen),sha(path),path.name

def tasks():
    for x in ('AMOS','KiTS'):
        for p,c in sorted(bycase):
            if p==x:yield p,c,None
    for p,gen in [('MRI',panels.mri()),('Kvasir',panels.kv())]:
        for c,stack in gen:yield p,c,stack

if __name__=='__main__':
    if not __debug__:raise RuntimeError('Enable checks')
    t0=time.monotonic()
    (OUT/'shards').mkdir(parents=True,exist_ok=True)
    lock=sha(D/'LOCK.json')
    assert lock=='3008ad9c9a6eba257d290d32e75767c2ba5e59b35a943a946316b87099bae3f2'
    files=json.loads((D/'LOCK.json').read_text())['sha256']
    for f,d in files.items():assert sha(D/f)==d,f
    print('LOCK OK',len(files),lock)
    refs={r['case']:r for r in json.loads((D/'inputs/amos22_inputs.json').read_text()) if r['role']=='label'}
    pred={(r['case'],r['model']):r for r in json.loads((D/'inputs/amos22_predictions.json').read_text())}
    assert len(refs)==300 and len(pred)==600
    meta=rows()
    bycase=defaultdict(list)
    for key in meta:bycase[key[:2]].append(key)
    assert len(meta)==7584 and len(bycase)==706
    with (OUT/'metadata.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,list(next(iter(meta.values()))))
        w.writeheader()
        w.writerows(meta.values())
    workers=int(os.environ.get('WORKERS',20))
    code={f.name:sha(f) for f in sorted((D/'code').glob('*.py'))}
    done=set()
    count=Counter()
    shards={}
    with multiprocessing.get_context('fork').Pool(workers) as pool:
        for p,c,n,d,name in pool.imap_unordered(worker,tasks(),chunksize=1):
            assert (p,c) not in done
            done.add((p,c))
            count[p]+=n
            shards[name]=d
            if len(done)%20==0 or len(done)==1:print(len(done),dict(count),round(time.monotonic()-t0,2))
    assert done==set(bycase) and sum(count.values())==len(meta)
    receipt=dict(host=socket.gethostname(),workers=workers,elapsed_seconds=time.monotonic()-t0,
        comparison_counts=dict(count),case_count=len(done),lock=lock,locked_files=len(files),
        amos_verified_files=900,python=sys.version,numpy=np.__version__,nibabel=nib.__version__,
        scipy=scipy.__version__,zlib=zlib.ZLIB_RUNTIME_VERSION,code=code,shards=shards,metadata=sha(OUT/'metadata.csv'))
    (OUT/'receipt.json').write_text(json.dumps(receipt,indent=2,sort_keys=True))
    print('COMPLETE',dict(count),receipt['elapsed_seconds'])

