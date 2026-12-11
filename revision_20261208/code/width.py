"""Post hoc numerical check of the interval width identity on all new rows."""
from score import *
import pandas as pd
def identity(r,a,b,j):
    u=2/(r.sum()+a.sum())
    v=2/(r.sum()+b.sum())
    order=sorted([(0,1-a-b+j),(u,a-j),(-v,b-j),(u-v,j)],key=lambda x:x[0])
    h=np.zeros_like(r)
    w=0.
    for k in (3,2,1):
        h+=order[k][1]
        w+=(order[k][0]-order[k-1][0])*np.minimum.reduce([r,1-r,h,1-h]).sum()
    return w
def verify(item):
    panel,case=item
    names=models if panel=='MRI' else km
    vals=[]
    for s,label,m in binary(case):
        for step in grids(m.ndim-1):
            for phase in phases:
                g=lattice(m.shape[1:],step,phase)
                a=[occupancy(grid(v),*g) for v in m]
                for k,l in it.combinations(range(1,len(m)),2):
                    j=occupancy(grid(m[k]&m[l]),*g)
                    vals.append((s,label,'x'.join(map(str,step)),phase,names[k-1],names[l-1],identity(a[0],a[k],a[l],j)))
    return vals
if __name__=='__main__':
    for p,loader in [('MRI',mri),('Kvasir',kv)]:
        with ProcessPoolExecutor(max_workers=4) as pool:
            vals=list(it.chain.from_iterable(pool.map(verify,((p,item) for item in loader()),buffersize=8)))
        keys=['case','label','family','phase','A','B']
        x=pd.read_csv(D/'results'/(p+'_rows.csv.gz'),float_precision='round_trip')
        w=pd.DataFrame(vals,columns=keys+['width'])
        z=x.merge(w,on=keys,validate='1:1')
        err=abs(z.width-(z.joint_hi-z.joint_lo))
        assert len(z)==len(x) and err.max()<1e-9
        print(p,len(z),'max width error',err.max(),flush=True)
