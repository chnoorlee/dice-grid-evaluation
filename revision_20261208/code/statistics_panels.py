from inputs import *
import pandas as pd
from itertools import combinations
R=D/'results'
delta=[0.,.0025,.005,.01,.02]
tol=1e-9
intervals=['[0,.005]','(.005,.02]','(.02,.05]','(.05,.10]','>.10']
cols=['exact_a','exact_b','nn_a','nn_b','marg_lo','marg_hi','joint_lo','joint_hi']
def direction(x,d): return np.sign(x)*(abs(x)>d+tol)
def decision(lo,hi,d): return (lo>d+tol).astype(int)-(hi< -d-tol).astype(int)
def tab(x,d):
    gap=x.exact_a-x.exact_b
    obs=x.nn_a-x.nn_b
    e=direction(gap,d)
    n=direction(obs,d)
    m=decision(x.marg_lo,x.marg_hi,d)
    j=decision(x.joint_lo,x.joint_hi,d)
    assert ((j==0)|(j==e)).all() and ((m==0)|(m==j)).all()
    rev=e*n<0
    return pd.DataFrame(dict(rows=1,eligible=(e!=0)*1,neutral=((e!=0)&(n==0))*1,reverse=rev*1,marginal=abs(m),joint=abs(j),unresolved=1-abs(j),reverse_m=rev*abs(m),reverse_j=rev*abs(j),gain=abs(j)-abs(m)),index=x.index)
def coverage(x):
    y=tab(x,.005)
    agg=y.groupby([x['split'],x['case']])[['gain','rows']].sum()
    rng=np.random.default_rng(825)
    out=np.zeros((2000,2))
    for _,a in agg.groupby(level=0):
        out+=rng.multinomial(len(a),np.full(len(a),1/len(a)),size=2000)@a.to_numpy()
    return np.percentile(100*out[:,0]/out[:,1],[2.5,97.5])
def prepare(p):
    if p=='AMOS':
        x=pd.read_csv(D.parent/'outputs/amos22_run/amos22_scores.csv')
        x['A'],x['B']='TotalSegmentator','Swin'
        assert len(x)==28576 and x['case'].nunique()==300
        a=tab(x,.005)
        for col,source in [('eligible','exact_eligible'),('neutral','coarse_neutral'),('reverse','coarse_reversal'),('marginal','marg_cert_005'),('joint','joint_cert_005')]:
            observed=a[col] if col not in ("marginal","joint") else decision(x[source.split("_")[0]+"_lo"],x[source.split("_")[0]+"_hi"],.005)
            assert (observed==x[source].astype(int)).all(),col
        ref=x.drop_duplicates(['case','label']).copy()
        ref['nn_a'],ref['nn_b']=ref.native_a,ref.native_b
        assert len(ref)==3572
        rs=[]
        for d in delta:
            a=tab(ref,d)
            if d==.005: assert (a.reverse==ref.native_reversal).all()
            rs.append(dict(delta=d,**a[['rows','eligible','neutral','reverse']].sum().to_dict()))
        pd.DataFrame(rs).to_csv(R/'amos_reference.csv',index=False)
    else:
        x=pd.read_csv(R/(p+'_rows.csv.gz'))
        x['split']='held'
        assert x['case'].nunique()==100 and len(x)==(24000 if p=='MRI' else 4800)
        if p=='Kvasir':
            z=pd.read_csv(D.parent/'outputs/kvasir_scores.csv')
            z.family=z.family.str.split().str[0].map(lambda k:k+'x'+k)
            keys=['case','family','phase']
            base=x[(x.A==km[0])&(x.B==km[1])].sort_values(keys)
            z=z.sort_values(keys)
            assert len(z)==len(base)==800 and np.array_equal(base[keys].values,z[keys].values)
            assert np.allclose(base[cols],z[cols],atol=1e-12,rtol=0)
    gap=x.exact_a-x.exact_b
    assert (x.marg_lo<=x.joint_lo+tol).all() and (x.joint_hi<=x.marg_hi+tol).all()
    assert (gap>=x.joint_lo-tol).all() and (gap<=x.joint_hi+tol).all()
    assert not x.duplicated(['case','label','family','phase','A','B']).any()
    x['bin']=np.searchsorted(np.array([.005,.02,.05,.1])+tol,abs(gap))
    return x
def diagonal(p,x):
    res=[]
    for f,u in x.groupby('family'):
        lo,hi=coverage(u)
        for d in delta:
            a=tab(u,d)
            common=dict(panel=p,family=f,delta=d)
            res.append(dict(**common,level='unit',band='all',**a.sum().to_dict(),ci_lo=lo if d==.005 else None,ci_hi=hi if d==.005 else None))
            for i,label in enumerate(intervals):
                res.append(dict(**common,level='unit',band=label,**a[u.bin==i].sum().to_dict()))
        for l in (['label'] if p=='AMOS' else ['label','overall']):
            keys=['A','B','phase']+(['label'] if l=='label' else [])
            v=u.groupby(keys)[cols].mean().reset_index()
            if l=='overall': v['label']='combined'
            v.insert(0,'panel',p)
            v.insert(1,'family',f)
            v.insert(2,'level',l)
            cohorts.append(v)
            for d in delta:
                a=tab(v,d)
                w=0
                for _,q in v.groupby(['label','phase']):
                    t=decision(q.joint_lo,q.joint_hi,d)
                    counts=pd.concat([q.A[t==1],q.B[t==-1]]).value_counts()
                    w+=int((counts==len(set(q.A)|set(q.B))-1).any())
                res.append(dict(panel=p,family=f,delta=d,level=l,band='all',**a.sum().to_dict(),certified_top=w))
    return res
def ranks(p):
    names=models if p=='MRI' else km
    x=pd.read_csv(R/(p+'_centers.csv.gz'),dtype={'phase':str})
    exact=['exact_'+k for k in names]
    nn=['nn_'+k for k in names]
    assert len(x)==(25600 if p=='MRI' else 9600)
    assert (x.groupby(['case','label'])[exact].nunique()==1).all().all()
    rows=[]
    ii,jj=np.array(list(combinations(range(len(names)),2))).T
    def stats(v,w,d):
        g=direction(v[:,ii]-v[:,jj],d)
        h=direction(w[:,ii]-w[:,jj],d)
        old,new=v.argmax(axis=1),w.argmax(axis=1)
        i=np.arange(len(v))
        top=(old!=new)
        strict=(v[i,old]-v[i,new]>d+tol)&(w[i,new]-w[i,old]>d+tol)
        return dict(comparisons=g.size,eligible=(g!=0).sum(),reverse=(g*h<0).sum(),neutral=((g!=0)&(h==0)).sum(),rankings=len(v),any_inversion=((g*h<0).any(axis=1)).sum(),top_change=top.sum(),strict_top=strict.sum())
    for (f,o),u in x.groupby(['family','offset']):
        for mode,q in [('factorial',u),('diagonal',u[u.diag==1])]:
            for lvl,keys in [('overall',['phase']),('label',['label','phase']),('unit',[])]:
                z=q.groupby(keys)[exact+nn].mean().reset_index() if keys else q
                v,w=z[exact].to_numpy(),z[nn].to_numpy()
                if lvl!='unit':
                    zz=z.copy()
                    zz['panel'],zz['family'],zz['level'],zz['mode'],zz['offset']=p,f,lvl,mode,o
                    phase_scores.append(zz)
                for d in delta:
                    rows.append(dict(panel=p,family=f,offset=o,mode=mode,level=lvl,delta=d,**stats(v,w,d)))
    native=x.drop_duplicates(['case','label']).groupby('case')[exact].mean().mean().values
    for name,val in zip(names,native): means.append(dict(panel=p,model=name,dice=val))
    print(p,dict(zip(names,native.tolist())),sum(abs(native[ii]-native[jj])<=.02+tol))
    return rows
if __name__=='__main__':
    detail,cohorts,rank,means,phase_scores=[],[],[],[],[]
    for p in ['AMOS','MRI','Kvasir']:
        df=prepare(p)
        detail+=diagonal(p,df)
        if p!='AMOS': rank+=ranks(p)
    z=pd.DataFrame(detail)
    z.to_csv(R/'coverage.csv',index=False)
    pd.concat(cohorts).to_csv(R/'cohort_bounds.csv',index=False)
    pd.DataFrame(means).to_csv(R/'means.csv',index=False)
    pd.concat(phase_scores).to_csv(R/'phase_means.csv',index=False)
    ranks=pd.DataFrame(rank)
    ranks.to_csv(R/'ranks.csv',index=False)
    print(z[(z.delta==.005)&(z.band=='all')].to_string(index=False))
    print(ranks[(ranks.delta.isin([0,.005]))&(ranks.level=='overall')&(ranks.offset==0)].to_string(index=False))

