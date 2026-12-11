"""Post hoc three-way decision replay. Keep one policy per record, no oracle."""
import csv,json,os,time,socket,multiprocessing
from collections import defaultdict
import numpy as np
import run
from run import D,OUT,sha
from metadata import rows,T
from retrieval import index,prepare,policy,frame,decide
from audit import decode,answer

METHODS=['paired','disagreement','random','counts_then_full']
def stop(lo,hi):
    if lo>T:return 1
    if hi< -T:return -1
    if lo>=-T and hi<=T:return 0
    return None

def complete(key,r,a,b):
    side=16 if r.mask.ndim==2 else 8
    h,rb,summary,native=index(r,side)
    info=prepare(h,a,b)
    rm=rb[info['mixed']]
    packed=np.packbits(rm,axis=1)
    full=frame(packed.tobytes()) if len(packed) else b''
    if full:assert np.array_equal(np.unpackbits(np.frombuffer(decode(full),np.uint8)).reshape(rm.shape),rm)
    tiled=summary+len(full)
    l,u=info['paired']
    ca,cb=info['constant']
    w=info['x']-info['y']
    K=len(rm)
    # Output for every policy is determined before any baseline is accessed.
    for method in METHODS:
        mask=np.zeros(K,bool)
        known=ca-cb
        lo,hi=known+l.sum(),known+u.sum()
        result=stop(lo,hi)
        first=second=0
        stage='counts'
        if result is None:
            if method!='counts_then_full' and K>=2:
                order,*_=policy(info,method,key,side)
                mask[order[:K//2]]=True
                req=b'S'+frame(np.packbits(mask).tobytes())
                rep=answer(packed,req[1:])
                bits=np.unpackbits(np.frombuffer(decode(rep),np.uint8)).reshape(-1,w.shape[1])
                assert np.array_equal(bits,rm[mask])
                known+=(bits*w[mask]).sum()
                first=len(req)+len(rep)
                lo,hi=known+l[~mask].sum(),known+u[~mask].sum()
                result=stop(lo,hi)
                stage='half'
            if result is None:
                req=b'C' if mask.any() else b'A'
                remaining=~mask if req==b'C' else np.ones(K,bool)
                rep=frame(packed[remaining].tobytes())
                bits=np.unpackbits(np.frombuffer(decode(rep),np.uint8)).reshape(-1,w.shape[1])
                assert np.array_equal(bits,rm[remaining])
                known+=(bits*w[remaining]).sum()
                second=len(req)+len(rep)
                lo=hi=known
                result=stop(lo,hi)
                mask[:]=True
                stage='full'
        assert result is not None
        yield dict(method=method,side=side,stage=stage,decision=result,lo=lo,hi=hi,mixed=K,queried=int(mask.sum()),
                   summary=summary,first=first,second=second,total=summary+first+second,native=native,tiled=tiled,best=min(tiled,native))

def worker(t):
    p,c,stack=t
    gen=run.amos(c) if p=='AMOS' else run.kits(c) if p=='KiTS' else run.other(p,c,stack)
    out=[]
    for suffix,(r,a,b) in gen:
        key=(p,c,*suffix)
        all_rows=list(complete(key,r,a,b))
        rec=run.meta[key]
        for v in all_rows:
            gap=rec['gap']
            assert v['lo']<=gap+1e-8 and v['hi']>=gap-1e-8
            assert v['decision']==decide(gap,gap),(key,gap,v)
            out.append(dict(uid=rec['uid'],**v))
    return out

if __name__=='__main__':
    if not __debug__:raise RuntimeError('Enable assertions')
    start=time.monotonic()
    follow=sha(D/'FOLLOWUP_LOCK.json')
    assert follow=='07e0a3956cdf3bdd3cd1c19fc01d332634924a9749f42d31c15ac63267b5e3f4'
    for fn in ('FOLLOWUP_LOCK.json','LOCK.json'):
        for f,d in json.loads((D/fn).read_text())['sha256'].items():assert sha(D/f)==d,f
    run.refs={r['case']:r for r in json.loads((D/'inputs/amos22_inputs.json').read_text()) if r['role']=='label'}
    run.pred={(r['case'],r['model']):r for r in json.loads((D/'inputs/amos22_predictions.json').read_text())}
    run.meta=rows()
    run.bycase=defaultdict(list)
    for key in run.meta:run.bycase[key[:2]].append(key)
    print('Input audit passed')
    workers=22
    res=[]
    with multiprocessing.get_context('fork').Pool(workers) as pool:
        for j,part in enumerate(pool.imap_unordered(worker,run.tasks()),1):
            res.extend(part)
            if j%50==0:print(j,len(res),round(time.monotonic()-start,1))
    assert len(res)==7584*4 and len({(v['uid'],v['method']) for v in res})==len(res)
    dest=OUT/'complete.csv'
    with dest.open('w',newline='') as f:
        wr=csv.DictWriter(f,list(res[0]))
        wr.writeheader()
        wr.writerows(sorted(res,key=lambda x:(x['uid'],x['method'])))
    receipt=dict(host=socket.gethostname(),workers=workers,elapsed=time.monotonic()-start,
        lock=follow,rows=len(res),complete_sha=sha(dest),code={p.name:sha(p) for p in (D/'code').glob('*.py')})
    (OUT/'complete_receipt.json').write_text(json.dumps(receipt,indent=2,sort_keys=True))
    print('COMPLETE',receipt['rows'],receipt['elapsed'])

