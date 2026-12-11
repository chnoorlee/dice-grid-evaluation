from inputs import *
from geometry import Grid, sample, occupancy, bounds, margin_bounds, center_dice
import itertools as it, gzip, time, sys
from concurrent.futures import ProcessPoolExecutor
phases=(.125,.375,.625,.875)
def grids(nd):
    return [(2,2,2),(2,2,4)] if nd==3 else [(8,8),(16,16)]
def lattice(shape,step,ph,offset=0):
    anchor=np.asarray(ph)*np.array(step)+offset
    o=anchor+np.floor(-anchor/step)*step
    return tuple(o),tuple(step),tuple(np.ceil((np.array(shape)-o)/step).astype(int))
def grid(x): return Grid(x,(0,)*x.ndim,(1,)*x.ndim)
def binary(case):
    s,a=case
    return [(s,label,a==label) for label in range(1,3 if a.ndim==4 else 2)]
def evaluate(case):
    detail,centers=[],[]
    for s,label,m in binary(case):
        nd=m.ndim-1
        names=models if nd==3 else km
        combos=list(it.combinations(range(len(names)),2))
        native=[center_dice(m[0],a) for a in m[1:]]
        for step in grids(nd):
            fam='x'.join(map(str,step))
            cache={}
            for offset in ([0.] if nd==3 else [0.,-.5,.5]):
                for ph in it.product(phases,repeat=nd):
                    base=tuple(int(np.floor((f+.5)*d+offset))%d for f,d in zip(ph,step))
                    if base not in cache:
                        sampled=m[(slice(None),)+tuple(slice(v,None,d) for v,d in zip(base,step))]
                        cache[base]=[center_dice(sampled[0],a) for a in sampled[1:]]
                    nn=cache[base]
                    diag=len(set(ph))==1
                    centers.append([s,label,fam,offset,''.join(str(int(8*v)) for v in ph),int(diag),*native,*nn])
                    if not diag or offset: continue
                    g=lattice(m.shape[1:],step,ph)
                    occ=[occupancy(grid(a),*g) for a in m]
                    assert all(abs(o.sum()*np.prod(step)-a.sum())<1e-7 for o,a in zip(occ,m))
                    sam=[sample(grid(a),*g) for a in m]
                    assert nn==[center_dice(sam[0],a) for a in sam[1:]]
                    marg=[bounds(occ[0],a) for a in occ[1:]]
                    for i,j in combos:
                        joint=occupancy(grid(m[i+1]&m[j+1]),*g)
                        lo,hi=margin_bounds(occ[0],occ[i+1],occ[j+1],joint)
                        ml,mh=marg[i][0]-marg[j][1],marg[i][1]-marg[j][0]
                        gap=native[i]-native[j]
                        assert ml-1e-9<=lo<=gap+1e-9 and gap-1e-9<=hi<=mh+1e-9
                        detail.append([s,label,fam,ph[0],names[i],names[j],native[i],native[j],nn[i],nn[j],ml,mh,lo,hi])
    return detail,centers
def panel(p):
    names,loader=(models,mri) if p=='MRI' else (km,kv)
    start=time.time()
    with gzip.open(D/'results'/(p+'_rows.csv.gz'),'wt',newline='') as fo,gzip.open(D/'results'/(p+'_centers.csv.gz'),'wt',newline='') as fc,ProcessPoolExecutor(max_workers=4) as pool:
        rows,cens=csv.writer(fo),csv.writer(fc)
        rows.writerow('case,label,family,phase,A,B,exact_a,exact_b,nn_a,nn_b,marg_lo,marg_hi,joint_lo,joint_hi'.split(','))
        cens.writerow(['case','label','family','offset','phase','diag']+['exact_'+k for k in names]+['nn_'+k for k in names])
        for n,(r,c) in enumerate(pool.map(evaluate,loader(),buffersize=8),1):
            rows.writerows(r)
            cens.writerows(c)
            if n%10==0: print(p,n,round(time.time()-start,1),flush=True)
        assert n==100
if __name__=='__main__':
    for p in sys.argv[1:]: panel(p)
