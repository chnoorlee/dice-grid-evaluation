from score import *
import json,zlib,platform,subprocess
from time import perf_counter_ns as clock
def encode(m,step,kind):
    nd=m.ndim-1
    shape=m.shape[1:]
    if kind=='native':
        header=dict(kind=kind,shape=shape,n=len(m)-1,origin=(0,)*nd,step=(1,)*nd)
        a=np.packbits(m,axis=None)
    else:
        g=lattice(shape,step,(.125,)*nd)
        den=int(np.prod(step))*(4**nd if nd==3 else 1)
        header=dict(kind=kind,shape=tuple(map(int,g[2])),n=len(m)-1,origin=g[0],step=step,den=den)
        fields=[occupancy(grid(x),*g) for x in m]
        if kind=='joint':
            fields.extend(occupancy(grid(x&y),*g) for x,y in it.combinations(m[1:],2))
        a=np.asarray(np.stack(fields)*den,dtype='<u2')
    return zlib.compress(json.dumps(header,separators=(',',':')).encode()+b'\n'+a.tobytes(),6)
def decode(payload):
    j,b=zlib.decompress(payload).split(b'\n',1)
    meta=json.loads(j)
    n,shape=meta['n'],meta['shape']
    if meta['kind']=='native':
        a=np.unpackbits(np.frombuffer(b,np.uint8),count=int((n+1)*np.prod(shape))).astype(bool)
    else: a=np.frombuffer(b,'<u2').astype(float)/meta['den']
    return meta,a.reshape((-1,*shape))
def query(payload):
    meta,a=decode(payload)
    n,k=meta['n'],meta['kind']
    pairs=list(it.combinations(range(1,n+1),2))
    if k=='native':
        v=[center_dice(a[0],x) for x in a]
        return [(v[i]-v[j],v[i]-v[j]) for i,j in pairs]
    if k=='marginal':
        v=[None]+[bounds(a[0],x) for x in a[1:]]
        return [(v[i][0]-v[j][1],v[i][1]-v[j][0]) for i,j in pairs]
    return [margin_bounds(a[0],a[i],a[j],a[n+1+t]) for t,(i,j) in enumerate(pairs)]
def check(payload,m,step):
    meta,a=decode(payload)
    if meta['kind']=='native': assert np.array_equal(m,a)
    else:
        g=lattice(m.shape[1:],step,(.125,)*len(step))
        assert tuple(meta['origin'])==g[0] and tuple(meta['step'])==step
        original=list(m)
        if meta['kind']=='joint': original+=[x&y for x,y in it.combinations(m[1:],2)]
        assert len(a)==len(original)
        for x,y in zip(a,original): assert np.array_equal(x,occupancy(grid(y),*g))
def benchmark():
    print(platform.platform(),platform.processor(),flush=True)
    with (D/'results/cost_rows.csv').open('w',newline='') as out:
        w=csv.writer(out)
        w.writerow(['panel','case','family','n','kind','bytes','build_ms','query_ms','repeat'])
        for p,loader in [('MRI',mri),('Kvasir',kv)]:
            for num,item in enumerate(it.islice(loader(),20)):
                s,_,m=binary(item)[0]
                for step in grids(m.ndim-1):
                    for count in [2,len(m)-1]:
                        batch=m[:count+1]
                        for kind in ['native','marginal','joint']:
                            payload=encode(batch,step,kind)
                            val=query(payload)
                            check(payload,batch,step)
                            if kind=='native': truth=np.array(val)[:,0]
                            assert np.all(np.array(val)[:,0]<=truth+1e-9) and np.all(np.array(val)[:,1]>=truth-1e-9)
                            for r in range(3):
                                t=clock()
                                blob=encode(batch,step,kind)
                                mid=clock()
                                res=query(blob)
                                end=clock()
                                assert blob==payload and res==val
                                w.writerow([p,s,'x'.join(map(str,step)),count,kind,len(blob),(mid-t)/1e6,(end-mid)/1e6,r])
            print(p,'completed',flush=True)
    import pandas as pd
    df=pd.read_csv(D/'results/cost_rows.csv')
    assert len(df)==1440
    keys=['panel','family','n','kind']
    cases=df.groupby(keys+['case']).median(numeric_only=True)
    ans=cases.groupby(keys).agg(bytes=('bytes','sum'),build_ms=('build_ms','median'),query_ms=('query_ms','median')).reset_index()
    ans['ratio']=ans.bytes/ans.groupby(['panel','family','n']).bytes.transform(lambda v:v[ans.kind.loc[v.index]=='native'].iloc[0])
    ans.to_csv(D/'results/cost.csv',index=False)
    print(ans.to_string(index=False))
if __name__=='__main__': benchmark()
