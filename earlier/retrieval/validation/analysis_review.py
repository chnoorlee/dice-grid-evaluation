"""Post hoc analyses. Run from the project root with its data/ directory."""
import sys
from pathlib import Path
from itertools import product
import json
import numpy as np
import pandas as pd
V = Path(__file__).resolve().parent
R = V.parent
S = R/'results'
sys.path.insert(0,str(R/'code'))
import panels
panels.data = Path(sys.argv[1])/'data'
T = .005+1e-9
out = {}
def save(df,name):
    df.to_csv(R/'author'/f'Supplementary_Table_S{name}.csv',index=False)
def enumeration():
    total = strict = groups = 0
    for n in range(1,11):
        for a,b in product(range(n+1), repeat=2):
            low = max(0,a+b-n)
            for j in range(low,min(a,b)+1):
                for alpha,beta in [(1,1),(1,2),(2,1),(2,3),(3,2)]:
                    w = sorted([0]*(n-a-b+j)+[alpha]*(a-j)+[-beta]*(b-j)+[alpha-beta]*j)
                    any_gain = False
                    groups += 1
                    for r in range(n+1):
                        def g(x):
                            return min(r,n-r,x,n-x)
                        diff = alpha*g(a)+beta*g(b)-(sum(w[n-r:])-sum(w[:r]))
                        assert diff == min(alpha,beta)*(g(a)+g(b)-g(a-j)-g(b-j)) >= 0
                        total += 1
                        strict += diff>0
                        any_gain |= diff>0
                    assert any_gain == (j>low)
    return dict(total=total,strict=strict,equal=total-strict,groups=groups)
out['enumeration'] = enumeration()
meta = pd.read_csv(S/'metadata.csv',dtype={'label':str}).set_index('uid')
full = pd.read_csv(S/'complete.csv')
p = full[full.method=='paired'].set_index('uid').join(meta,validate='one_to_one')
assert len(p)==len(meta)==7584 and p.panel.notna().all()
def load(f):
    x = pd.read_csv(f)
    return x[(x.side==(8 if f.name.startswith('Kvasir_') else 4)) & x.pct.isin([0,25])]
b = pd.concat(map(load,sorted((S/'shards').glob('*.csv.gz'))))
assert len(b)==75840
def at(m='paired',pct=25):
    y = b[(b.method==m)&(b.pct==pct)].set_index('uid').sort_index()
    assert y.index.equals(meta.sort_index().index)
    return y
z,t,d,r = at(pct=0),at(),at('disagreement'),at('random')
amos = p[p.panel=='AMOS'].copy()
hard = amos[amos.hard==1].copy()
assert len(hard)==351 and hard.case.nunique()==189 and hard.events.sum()==451
rows=[]
for name,q in [('all',amos),('reversed',hard)]:
    extra = int((q['first']>0).sum()+(q.second>0).sum())
    out[name] = dict(n=len(q),queries=extra,cheaper=int((q.total<q.best).sum()),saved=int((q.best-q.total).sum()),
                     break_even=float((q.best-q.total).sum()/extra))
    for method in b.method.unique():
        part=at(method).loc[q.index]
        out[name][method]=[int((part.decision!=0).sum()),int(part.queried.sum()),int(part.total.sum())]
for panel in ['MRI','Kvasir']:
    x=p[p.panel==panel].groupby(['case','label']).stage.agg(lambda y:(y=='full').any())
    out[panel+'_shared']=[int(x.sum()),len(x)]
sensitivity=[]
for name in ['all','reversed']:
    y=out[name]
    sensitivity.append(dict(panel='AMOS',subset=name,unit='case-label-pair',n=y['n'],
        extra_exchanges=y['queries'],cheaper=y['cheaper'],bytes_saved=y['saved'],
        overhead_break_even_bytes=y['break_even'],savings_at_10_bytes=y['saved']-10*y['queries']))
for panel in ['MRI','Kvasir']:
    needed,nref=out[panel+'_shared']
    sensitivity.append(dict(panel=panel,subset='all',unit='case-label',n=nref,any_pair_full=needed))
save(pd.DataFrame(sensitivity),16)
assert (hard.gap.abs()>T).all()
for low,high in [(.005,.02),(.02,.05),(.05,.10),(.10,1.)]:
    q=hard[(hard.gap.abs()>low+1e-9)&(hard.gap.abs()<=high+1e-9)]
    if low==.005:
        assert set(q.index)==set(hard[hard.close==1].index)
    def ok(x):
        return x.loc[q.index].decision!=0
    assert not (ok(z)&~ok(t)).any()
    rows.append(dict(abs_gap_lower_exclusive=low,upper_inclusive=high,n=len(q),annotation_reversed=int(q.refrev.sum()),
                     counts=ok(z).sum(),paired=ok(t).sum(),paired_new=(ok(t)&~ok(z)).sum(),
                     disagreement=ok(d).sum(),random=ok(r).sum(),paired_only=(ok(t)&~ok(d)).sum(),
                     disagreement_only=(ok(d)&~ok(t)).sum(),full=(q.stage=='full').sum(),
                     cheaper=(q.total<q.best).sum(),total=q.total.sum(),best=q.best.sum(),ratio=q.total.sum()/q.best.sum()))
assert sum(x['n'] for x in rows)==len(hard)
save(pd.DataFrame(rows),13)
cb=pd.read_csv(V/'cortex_budget.csv')
cc=pd.read_csv(V/'cortex_completion.csv')
assert len(cb)==6860 and len(cc)==784
rows=[]
for (side,method,pct),x in cb.groupby(['side','method','pct']):
    assert len(x)==196 and not x.duplicated(['case','label']).any()
    rows.append(dict(test='budget',side=side,method=method,pct=pct,n=len(x),directions=(x.decision!=0).sum(),
                     total=x.total.sum(),native=x.native.sum(),ratio_native=x.total.sum()/x.native.sum()))
for method,x in cc.groupby('method'):
    assert len(x)==196 and not x.duplicated(['case','label']).any()
    rows.append(dict(test='completion',side=x.side.iloc[0],method=method,n=len(x),
                     counts=(x.stage=='counts').sum(),half=(x.stage=='half').sum(),full=(x.stage=='full').sum(),
                     cheaper=(x.total<x.best).sum(),total=x.total.sum(),best=x.best.sum(),ratio_best=x.total.sum()/x.best.sum()))
save(pd.DataFrame(rows),14)
print(out,flush=True)
records=[]
for panel,gen,names in [('MRI',panels.mri,panels.models),('Kvasir',panels.kv,panels.km)]:
    for case,masks in gen():
        part=meta[(meta.panel==panel)&(meta.case==case)]
        assert len(part)==(30 if panel=='MRI' else 6) and masks.shape[0]==len(names)+1
        maps=dict(zip(names,masks[1:]))
        for i,x in part.iterrows():
            ref=masks[0]==int(x.label)
            sl=tuple(slice(u.min(),u.max()+1) for u in np.where(ref))
            a,bm=maps[x.A]==int(x.label),maps[x.B]==int(x.label)
            k=int(ref.sum())
            assert k>0
            u,v=2/(k+a.sum()),2/(k+bm.sum())
            err=max(abs(u*(a&ref).sum()-x.exact_a),abs(v*(bm&ref).sum()-x.exact_b))
            assert err<1e-8
            w=np.sort((u*a[sl]-v*bm[sl]).ravel())
            chain=[w[:k].sum(),z.at[i,'lo'],t.at[i,'lo'],x.gap,t.at[i,'hi'],z.at[i,'hi'],w[-k:].sum()]
            assert min(np.diff(chain))>=-1e-8
            for level,j in [('crop',0),('blocks',1),('quarter',2)]:
                lo,hi=chain[j],chain[-1-j]
                dec=1 if lo>T else -1 if hi< -T else 0
                assert dec==0 or dec*x.gap>T
                if j:
                    assert dec==(z if j==1 else t).at[i,'decision']
                records.append(dict(uid=i,panel=panel,hard=x.hard,level=level,lo=lo,hi=hi,width=hi-lo,
                                    direction=dec,score_error=err))
df=pd.DataFrame(records)
assert len(df)==10800 and not df.duplicated(['uid','level']).any()
df.to_csv(V/'conditioning.csv',index=False)
out['max_individual_score_error']=df.score_error.max()
rows=[]
for (panel,level),x in df.groupby(['panel','level']):
    for name,q in [('all',x),('reversed',x[x.hard==1])]:
        rows.append(dict(panel=panel,level=level,stratum=name,n=len(q),certified=(q.direction!=0).sum(),
                         median_width=q.width.median()))
save(pd.DataFrame(rows),15)
(V/'checks.json').write_text(json.dumps(out,indent=2)+'\n')
print(pd.DataFrame(rows).to_string(index=False))
