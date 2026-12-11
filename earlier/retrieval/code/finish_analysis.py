"""Verify the exploratory analysis independently against the original batch records."""
import json
import pandas as pd
import numpy as np
from analyze import sha,R,D,read
from metadata import T
z=json.loads((R/'complete_receipt.json').read_text())
assert sha(R/'complete.csv')==z['complete_sha'] and sha(D/'FOLLOWUP_LOCK.json')==z['lock']
for f,d in z['code'].items():assert sha(D/'code'/f)==d,f
lock=json.loads((D/'FOLLOWUP_LOCK.json').read_text())
for f,d in lock['sha256'].items():assert sha(D/f)==d,f
c=pd.read_csv(R/'complete.csv',float_precision='round_trip')
assert len(c)==30336 and not c.isna().any().any() and not c.duplicated(['uid','method']).any()
assert set(c.method)=={'paired','disagreement','random','counts_then_full'}
data=read()
s=data.query("method=='paired' and pct==0 and scale==2")[['uid','panel','case','label','hard','refrev','gap','eligible','close','events','summary','native']]
c=c.merge(s,on=['uid','summary','native'],validate='many_to_one')
assert len(c)==30336 and c.uid.nunique()==7584
assert np.all(c.total==c.summary+c['first']+c.second)
assert np.all(c.best==np.minimum(c.tiled,c.native))
assert np.all(c.lo<=c.gap+1e-8) and np.all(c.hi>=c.gap-1e-8)
assert np.all((c.lo>T).astype(int)-(c.hi< -T).astype(int)==c.decision)
assert np.all(c.decision==np.sign(c.gap)*c.eligible)
assert np.all((c.decision!=0)|((c.lo>=-T)&(c.hi<=T)))
assert np.all(c.queried==np.select([c.stage=='counts',c.stage=='half',c.stage=='full'],[0,c.mixed//2,c.mixed],default=-1))
assert (c.groupby('uid').tiled.nunique()==1).all()
h=data.query("scale==2 and pct==50 and method in ['paired','random','disagreement']")[['uid','method','lo','hi','total']]
p=c[c.stage=='half'].merge(h,on=['uid','method'],suffixes=['','_fixed'],validate='one_to_one')
assert len(p)==(c.stage=='half').sum() and abs(p.lo-p.lo_fixed).max()<1e-9 and abs(p.hi-p.hi_fixed).max()<1e-9
assert (p.total==p.total_fixed+1).all()
q=c[(c.method=='counts_then_full')&(c.stage=='full')]
assert (q.total==q.tiled+1).all()
rows=[]
for (panel,method),g in c.groupby(['panel','method']):
    for sub in ['all','hard','refrev','eligible','close']:
        x=g if sub=='all' else g[g[sub]==1]
        if not len(x):continue
        stats={f:int(x[f].sum()) for f in ['native','tiled','best','summary','first','second','total','mixed','queried']}
        rows.append(dict(panel=panel,method=method,stratum=sub,n=len(x),counts=int((x.stage=='counts').sum()),
            half=int((x.stage=='half').sum()),full=int((x.stage=='full').sum()),neutral=int((x.decision==0).sum()),
            cheaper=int((x.total<x.best).sum()),**stats,vs_best=stats['total']/stats['best'],vs_native=stats['total']/stats['native']))
out=pd.DataFrame(rows)
out.to_csv(R/'completion_summary.csv',index=False)
c.query("refrev==1 and method=='paired'").to_csv(R/'completion_nine.csv',index=False)
print(out.query("method=='paired' and stratum in ['all','hard','refrev']")[['panel','stratum','n','counts','half','full','cheaper','native','tiled','best','total','vs_best','vs_native']].round(4).to_string(index=False))
print(out.query("stratum in ['all','hard','refrev']").pivot(index=['panel','stratum'],columns='method',values='total'))
print('Cross-checked',len(c),'three-way decisions and',len(p),'half-stage stops')

