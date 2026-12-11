"""Post hoc verification of the binary interface, plus enumeration independent of sorting."""
from pathlib import Path
from itertools import combinations
import csv,os,gzip,sys,multiprocessing,json
import numpy as np
from metadata import D,rows
from retrieval import extrema
from audit import make_index,select,answer,resolve
from amos22 import STRUCTURES

def small():
    rng=np.random.default_rng(9031)
    checked=0
    for n in range(1,11):
        for k in range(n+1):
            for repeat in range(12):
                x=rng.integers(-10,11,(1,13))/16
                good=rng.permutation(13)<n
                vals=x[0,good]
                v=[sum(vals[list(perm)]) for perm in combinations(range(n),k)]
                lo,hi=extrema(x,good[None],np.array([k]),np.array([n]))
                assert (lo[0],hi[0])==(min(v),max(v))
                checked+=1
    return checked

def check(r):
    c=r['case']
    root=Path(os.environ.get('AMOS_ROOT',Path.home()/'media_amos2022'))
    labels=STRUCTURES[r['label']]
    name=c+'.nii.gz'
    ref=root/'raw/amos22'/('labelsTr' if r['split']=='training' else 'labelsVa')/name
    files=[root/'predictions'/a/name for a in ('totalseg','swin')]
    with gzip.open(D/f'results/shards/AMOS_{c}.csv.gz','rt') as stream:
        records={int(z['pct']):z for z in csv.DictReader(stream) if int(z['uid'])==r['uid'] and z['side']=='4' and z['method']=='paired'}
    msg,geom,private,native=make_index(ref,labels[0],4)
    assert set(records)=={0,10,25,50,75,90,100}
    dev=0.
    # Recompute decisions from only the count message, predictions, geometry and reply.
    for pct in [25,100]:
        row=records[pct]
        req,state=select(msg,geom,files,labels[1:],pct)
        rep=answer(private,req)
        result=resolve(state,rep)
        assert len(msg)+len(req)+len(rep)==int(row['total']) and native==int(row['native'])
        assert result['queried']==int(row['queried']) and result['decision']=={'1':'A','-1':'B','0':'unresolved'}[row['decision']]
        dev=max(dev,abs(result['lower']-float(row['lo'])),abs(result['upper']-float(row['hi'])))
        assert dev<1e-9
    return r['uid'],dev
if __name__=='__main__':
    if not __debug__:raise RuntimeError('Enable assertions')
    n=small()
    print('exhaustive bounds',n)
    if '--amos' in sys.argv:
        sub=[r for r in rows().values() if r['panel']=='AMOS' and (r['hard'] or r['refrev'])]
        with multiprocessing.get_context('fork').Pool(10) as pool:
            results=dict(pool.imap_unordered(check,sub))
        assert len(results)==len(sub)
        report=dict(enumeration=n,records=len(results),batches=2*len(results),max_endpoint_deviation=max(results.values()),deviations=results)
        (D/'results/tool_check.json').write_text(json.dumps(report,sort_keys=True,indent=2))
        print('verified',len(results),max(results.values()))

