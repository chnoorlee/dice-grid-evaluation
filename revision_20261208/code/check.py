"""Post-run checks using direct coordinate indexing, separate from score.py."""
from inputs import *
import pandas as pd
from itertools import combinations,product
from scipy.optimize import linprog
from scipy.sparse import kron,eye,csr_matrix
R=D/'results'
def dice(a):
    b=a.reshape(len(a),-1).astype(np.int32)
    num=2*(b[1:]@b[0])
    den=b[1:].sum(axis=1)+b[0].sum()
    return np.divide(num,den,out=np.ones(len(num)),where=den>0)
def gather(a,step,phase,offset):
    inds=[]
    for n,u,t in zip(a.shape[1:],step,phase):
        coords=(np.arange(-2,n//u+2)+.5+t/8)*u+offset
        inds.append(coords[(coords>=0)&(coords<n)].astype(int))
    return a[np.ix_(np.arange(len(a)),*inds)]
def fractions(a,step,ph):
    # explicit integer subcell counting along each axis, including border cells
    f=4 if len(step)==3 else 1
    for ax,d in enumerate(step,1):
        a=np.repeat(a, f,axis=ax)
        n=d*f
        left=int(n*(1-ph))
        right=(-(a.shape[ax]+left))%n
        pad=[(0,0)]*a.ndim
        pad[ax]=(left,right)
        a=np.pad(a,pad)
        shape=list(a.shape)
        shape[ax:ax+1]=[shape[ax]//n,n]
        a=a.reshape(shape).mean(axis=ax+1)
    return a.reshape(len(a),-1)
def lp(m,step,ph):
    r,a,b,j=fractions(np.stack([*m,m[1]&m[2]]),step,ph)
    ca,cb=2/(r.sum()+a.sum()),2/(r.sum()+b.sum())
    full=r==1
    shift=ca*a[full].sum()-cb*b[full].sum()
    cut=(r>0)&(r<1)
    caps=np.stack([1-a-b+j,a-j,b-j,j],axis=1)[cut]
    cost=np.tile([0,ca,-cb,ca-cb],cut.sum())
    eq=kron(eye(cut.sum()),csr_matrix(np.ones((1,4))))
    def solve(sgn):
        result=linprog(sgn*cost,A_eq=eq,b_eq=r[cut],bounds=np.stack([np.zeros(cost.size),caps.ravel()],axis=1),method='highs')
        assert result.success
        return shift+sgn*result.fun
    return [solve(1),solve(-1)]
def verify(p,loader,names):
    table=pd.read_csv(R/(p+'_centers.csv.gz'),dtype={'phase':str},float_precision='round_trip')
    detail=pd.read_csv(R/(p+'_rows.csv.gz'))
    g=table.groupby(['case','label','family','offset'])
    count=0
    lps=0
    for ix,(s,m) in enumerate(loader()):
        for lab in ([1,2] if p=='MRI' else [1]):
            a=m==lab
            exact=dice(a)
            for fam in detail.family.unique():
                step=tuple(map(int,fam.split('x')))
                for offset in sorted(table.offset.unique()):
                    z=g.get_group((s,lab,fam,offset))
                    v=z[['exact_'+k for k in names]].values
                    assert np.array_equal(v,np.broadcast_to(exact,v.shape))
                    actual=z[['nn_'+k for k in names]].values
                    assert len(z)==len(set(z.phase))==4**len(step)
                    for ph,expected in zip(z.phase,actual):
                        sel=gather(a,step,list(map(int,ph)),offset)
                        assert np.array_equal(expected,dice(sel))
                        count+=1
                if ix in [0,49,99]:
                    rows=detail[(detail['case']==s)&(detail.label==lab)&(detail.family==fam)&(detail.A==names[0])&(detail.B==names[1])]
                    for row in rows.itertuples():
                        lpv=lp(a[:3],step,row.phase)
                        assert np.max(np.abs(np.array(lpv)-[row.joint_lo,row.joint_hi]))<1e-9
                        lps+=1
    assert count==len(table)
    print(p,count,'phase rows reproduced,',lps,'intervals checked by linear programming',flush=True)
    # Verify the primary endpoint directly using pair loops instead of vectorized contrasts.
    z=table[(table.offset==0)&(table.family==('2x2x4' if p=='MRI' else '16x16'))]
    for d in [0,.005]:
        eligible=flips=neutral=changed=0
        for _,x in z.groupby('phase'):
            native=[x['exact_'+k].mean() for k in names]
            sampled=[x['nn_'+k].mean() for k in names]
            changed+=int(np.argmax(native)!=np.argmax(sampled))
            for i,j in combinations(range(len(names)),2):
                v=native[i]-native[j]
                u=sampled[i]-sampled[j]
                if abs(v)<=d+1e-9: continue
                eligible+=1
                if abs(u)<=d+1e-9: neutral+=1
                elif v*u<0: flips+=1
        q=pd.read_csv(R/'ranks.csv')
        q=q[(q.panel==p)&(q.family==z.family.iloc[0])&(q['mode']=='factorial')&(q.level=='overall')&(q.offset==0)&(q.delta==d)]
        assert len(q)==1 and list(q.iloc[0][['eligible','reverse','neutral','top_change']])==[eligible,flips,neutral,changed]
        print(p,d,eligible,flips,neutral,changed,flush=True)
def budget():
    cost=pd.read_csv(R/'cost_rows.csv')
    rows=[]
    for (p,f,n),v in cost.groupby(['panel','family','n']):
        names=(models if p=='MRI' else km)[:n]
        x=pd.read_csv(R/(p+'_rows.csv.gz'))
        x=x[(x.family==f)&(x.phase==.125)&(x.label==1)&(x['case'].isin(v['case']))&(x.A.isin(names))&(x.B.isin(names))]
        assert len(x)==20*n*(n-1)//2
        t=.005000001
        rows.append(dict(panel=p,family=f,n=n,rows=len(x),exact_decisive=(abs(x.exact_a-x.exact_b)>t).sum(),marginal=((x.marg_lo>t)|(x.marg_hi< -t)).sum(),joint=((x.joint_lo>t)|(x.joint_hi< -t)).sum()))
    out=pd.DataFrame(rows)
    out.to_csv(R/'matched_cost_decisions.csv',index=False)
    print(out.to_string(index=False))
if __name__=='__main__':
    verify('MRI',mri,models)
    verify('Kvasir',kv,km)
    budget()
