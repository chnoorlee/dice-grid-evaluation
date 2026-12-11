"""Validate 706 shards, then compute the locked estimands. Run with assertions on."""
from pathlib import Path
import hashlib,json
import pandas as pd
import numpy as np
from metadata import rows,D,T
from retrieval import METHODS,BUDGETS
R=D/'results'
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def read():
    receipt=json.loads((R/'receipt.json').read_text())
    assert receipt['lock']==sha(D/'LOCK.json') and receipt['metadata']==sha(R/'metadata.csv')
    for f,v in receipt['code'].items():assert sha(D/'code'/f)==v,f
    for f,v in json.loads((D/'LOCK.json').read_text())['sha256'].items():
        if not f.startswith('data/'):assert sha(D/f)==v,f
    fns=sorted((R/'shards').glob('*.csv.gz'))
    assert {f.name:sha(f) for f in fns}==receipt['shards'] and len(fns)==706
    meta=pd.read_csv(R/'metadata.csv',dtype={'label':str},float_precision='round_trip')
    pd.testing.assert_frame_equal(meta,pd.DataFrame(rows().values()),check_exact=True)
    data=pd.concat((pd.read_csv(f,float_precision='round_trip') for f in fns),ignore_index=True)
    assert not data.isna().any().any() and len(data)==530880
    assert not data.duplicated(['uid','side','method','pct']).any()
    assert set(data.method)==set(METHODS) and set(data.pct)==set(BUDGETS)
    data=data.merge(meta,on='uid',validate='many_to_one')
    assert len(data)==530880 and data.uid.nunique()==7584
    data['scale']=data.side//np.where(data.panel=='Kvasir',8,4)
    assert set(data.scale)=={1,2} and np.all(data.side==data.scale*np.where(data.panel=='Kvasir',8,4))
    assert np.all(data.groupby('uid').size()==70)
    assert data.maxerr.max()<=1e-8 and (data.lo<=data.gap+1e-8).all() and (data.hi>=data.gap-1e-8).all()
    assert (data.decision==((data.lo>T).astype(int)-(data.hi< -T).astype(int))).all()
    data['ok']=data.decision.abs()
    assert ((data.ok==0)|((data.decision==np.sign(data.gap))&(data.eligible==1))).all()
    assert (data.loc[data.pct==100,'ok']==data.loc[data.pct==100,'eligible']).all()
    assert (data.total==data.summary+data.request+data.reply).all()
    assert (data.queried==np.where(data.need==0,0,data.mixed*data.pct//100)).all()
    assert (data.ok==((data.need>=0)&(data.queried>=data.need))).all()
    assert (data.groupby(['uid','side'])[['summary','native','mixed']].nunique()==1).all().all()
    data['width']=data.hi-data.lo
    print('Verified',len(data),data.maxerr.max(),receipt['host'],receipt['elapsed_seconds'])
    return data

def boot(d):
    sub=d[(d.panel=='AMOS')&(d.scale==1)&(d.pct==25)]
    w=sub.pivot(index=['uid','case','split','hard'],columns='method',values='ok').reset_index()
    z=w[['split','case','hard']].copy()
    z['n']=w.hard
    for k in METHODS:z[k]=w.hard*w[k]
    z=z.groupby(['split','case']).sum()
    cols=['n',*METHODS]
    rng=np.random.default_rng(81208)
    out=0
    for split,N in [('training',200),('validation',100)]:
        a=z.loc[split,cols].to_numpy()
        assert a.shape[0]==N
        out=out+a[rng.integers(0,N,size=(5000,N))].sum(axis=1)
    assert out[:,0].min()>0
    res=[]
    for i,name in enumerate(METHODS,1):
        for contrast in ([False] if i==1 else [False,True]):
            x=(out[:,1]-out[:,i] if contrast else out[:,i])/out[:,0]
            lo,hi=np.quantile(x,[.025,.975])
            count=int((z.paired-z[name] if contrast else z[name]).sum())
            res.append(dict(estimand=('paired_minus_' if contrast else '')+name,numerator=count,denominator=351,estimate=count/351,lower=lo,upper=hi))
    result=pd.DataFrame(res)
    result.to_csv(R/'primary.csv',index=False)
    print(result.round(5).to_string(index=False))

def summarize(d):
    group=['panel','scale','side','method']
    res=[]
    env=[]
    for key,g in d.groupby(group,sort=True):
        f=g[g.pct==25].set_index('uid')
        within={b:set(g.loc[(g.ok==1)&(100*g.total<=b*g.native),'uid']) for b in [50,75,100]}
        for label,weights in [('all',np.ones(len(f),dtype=int)),('eligible',f.eligible),('close',f.close),('hard',f.hard),
                              ('events',f.events),('reference_reversal',f.refrev)]:
            w=pd.Series(np.asarray(weights),index=f.index)
            n=int(w.sum())
            if not n:continue
            common=dict(zip(group,key),stratum=label,n=n)
            env.append(dict(common,**{f'resolved_by_{b}':int(w[w.index.isin(ids)].sum()) for b,ids in within.items()}))
            for pct,t in g.groupby('pct'):
                v=t.set_index('uid').loc[f.index]
                stats={c:int(w@v[c]) for c in ['ok','queried','mixed','summary','request','reply','total','native']}
                res.append(dict(common,pct=pct,**stats,coverage=stats['ok']/n,
                    mean_width=(w@v.width)/n,ratio=stats['total']/stats['native'],
                    below_native=int(w@(v.total<v.native).astype(int)),cert_below_native=int(w@((v.total<v.native)&(v.ok==1)).astype(int))))
    pd.DataFrame(res).to_csv(R/'budget.csv',index=False)
    pd.DataFrame(env).to_csv(R/'frontier.csv',index=False)
    s=d.query("scale==1 and pct==25 and method=='paired'").copy()
    s.to_csv(R/'pairs25.csv',index=False)
    s.query("panel=='AMOS' and refrev==1").to_csv(R/'nine.csv',index=False)
    c=d[(d.scale==1)&(d.pct==25)&(d.hard==1)]
    m=c.pivot(index=['panel','uid'],columns='method',values='ok')
    p=m.groupby(level=0).sum()
    print(p)
    print('hard: original event certificates',s.groupby('panel').oldcert_rev.sum().to_dict())
    print('paired 25 counts, bytes')
    print(c[c.method=='paired'].groupby('panel')[['ok','summary','request','reply','total','native']].sum())
    print('9 reference reversals')
    print(s.query('panel=="AMOS" and refrev==1')[['case','label','gap','ok','mixed','need','total','native']].to_string(index=False))
    a=s[(s.panel=='AMOS')&(s.hard==1)]
    print('patients with reversals',a.case.nunique(),'median needed %',(a.need/a.mixed).median()*100)
    print('unique references per panel, both sizes')
    ref=d[(d.method=='paired')&(d.pct==0)].drop_duplicates(['panel','case','label','scale'])
    ref.groupby(['panel','side']).agg(records=('uid','size'),summary=('summary','sum'),native=('native','sum')).to_csv(R/'index_cost.csv')
    (R/'checks.json').write_text(json.dumps(dict(n=len(d),unique=len(s),max_score_or_gap_error=d.maxerr.max(),
        wrong=int(((d.ok==1)&(d.decision!=np.sign(d.gap))).sum()),hard_amos_patients=int(a.case.nunique()),
        hard_amos_median_fraction=float((a.need/a.mixed).median()),uncertified_eligible_at_full=int(d.query('pct==100 and eligible==1 and ok==0').shape[0])),indent=2))

if __name__=='__main__':
    if not __debug__:raise RuntimeError('Enable assertions')
    data=read()
    boot(data)
    summarize(data)

