"""Count-constrained bounds and batch replay. Indexing and selection are separate."""
import hashlib,struct,zlib
from dataclasses import dataclass
import numpy as np
from geometry import occupancy
T=.005000001
BUDGETS=(0,10,25,50,75,90,100)
METHODS=('paired','random','separate_priority','disagreement','marginal')

def frame(data):
    buf=zlib.compress(data,6)
    assert zlib.decompress(buf)==data
    return struct.pack('<I',len(buf))+buf

def blocks(x,s):
    n=x.ndim
    v=np.pad(x,[(0,(-a)%s) for a in x.shape])
    return v.reshape(tuple(y for a in v.shape for y in (a//s,s))).transpose(
        tuple(range(0,2*n,2))+tuple(range(1,2*n,2))).reshape(-1,s**n)

@dataclass(frozen=True)
class Summary:
    shape:tuple
    origin:tuple
    spacing:tuple
    side:int
    counts:np.ndarray

def index(r,s):
    if s**len(r.shape)>65535 or s<=0 or s>255 or not r.mask.any():raise ValueError('Invalid block or empty reference')
    rb=blocks(r.mask,s)
    count=rb.sum(axis=1,dtype=np.uint16)
    n=len(r.shape)
    header=struct.pack('<BB'+'I'*n+'d'*(2*n),n,s,*r.shape,*r.origin,*r.spacing)
    summary=header+frame(count.astype('<u2').tobytes())
    native=header+frame(np.packbits(r.mask).tobytes())
    assert np.array_equal(np.unpackbits(np.frombuffer(zlib.decompress(native[len(header)+4:]),np.uint8),count=r.mask.size),r.mask.ravel())
    return Summary(r.shape,r.origin,r.spacing,s,count),rb,len(summary),len(native)

def extrema(v,valid,k,n):
    vals=np.sort(np.where(valid,v,np.inf),axis=1)
    vals[~np.isfinite(vals)]=0
    p=np.column_stack((np.zeros(len(vals)),np.cumsum(vals,axis=1)))
    i=np.arange(len(k))
    return p[i,k],p[i,n]-p[i,n-k]

def prepare(summary,a,b):
    """Only count data, known lattice and predictions enter this function."""
    h=summary
    valid=blocks(np.ones(h.shape,bool),h.side)
    n=valid.sum(1)
    m=(h.counts>0)&(h.counts<n)
    full=h.counts==n
    valid,n,k=valid[m],n[m],h.counts[m].astype(int)
    mass=int(h.counts.sum())
    def coef(g):
        scale=2./(mass+g.mask.sum()*np.prod(g.spacing)/np.prod(h.spacing))
        v=blocks(occupancy(g,h.origin,h.spacing,h.shape),h.side)
        return float(v[full].sum()*scale),v[m],scale
    ca,oa,fa=coef(a)
    cb,ob,fb=coef(b)
    dis=np.abs(oa-ob).sum(1)
    x=oa*fa
    y=ob*fb
    l,u=extrema(x-y,valid,k,n)
    al,au=extrema(x,valid,k,n)
    bl,bu=extrema(y,valid,k,n)
    sep=(al-bu,au-bl)
    assert np.all(l>=sep[0]-1e-10) and np.all(u<=sep[1]+1e-10)
    return dict(mixed=m,constant=(ca,cb),x=x,y=y,paired=(l,u),separate=sep,dis=dis)

def policy(info,method,key,side):
    l,u=info['paired']
    sl,su=info['separate']
    if method=='random':
        seed=int.from_bytes(hashlib.sha256('|'.join((*key,str(side))).encode()).digest()[:8],'little')
        order=np.random.default_rng(seed).permutation(len(l))
    else:
        priority={'paired':u-l,'separate_priority':su-sl,'marginal':su-sl,'disagreement':info['dis']}[method]
        order=np.argsort(-priority,kind='stable')
    return order, *((sl,su) if method=='marginal' else (l,u))

def request(mask,packed):
    req=frame(np.packbits(mask).tobytes())
    got=np.unpackbits(np.frombuffer(zlib.decompress(req[4:]),np.uint8),count=len(mask)).astype(bool)
    assert np.array_equal(got,mask)
    rep=frame(packed[got].tobytes())
    return req,rep

def decide(lo,hi):
    return int(lo>T)-int(hi< -T)

def replay(key,r,a,b,side,baseline):
    h,rb,summary,native=index(r,side)
    info=prepare(h,a,b)
    orders={method:policy(info,method,key,side) for method in METHODS}
    rm=rb[info['mixed']]
    packed=np.packbits(rm,axis=1)
    assert np.array_equal(rm,np.unpackbits(packed,axis=1,count=rm.shape[1]))
    ca,cb=info['constant']
    xa=(info['x']*rm).sum(1)
    xb=(info['y']*rm).sum(1)
    ea,eb=ca+xa.sum(),cb+xb.sum()
    err=max(abs(ea-baseline[0]),abs(eb-baseline[1]),abs((ea-eb)-(baseline[0]-baseline[1])))
    assert np.isfinite(err) and err<=1.e-8,(key,ea,eb,baseline,err)
    truth=decide(baseline[0]-baseline[1],baseline[0]-baseline[1])
    K=len(rm)
    cache={}
    for method,(order,l,u) in orders.items():
        z=xa-xb
        assert np.all(l<=z+1e-10) and np.all(u>=z-1e-10)
        lo=ca-cb+l.sum()+np.r_[0.,np.cumsum((z-l)[order])]
        hi=ca-cb+u.sum()+np.r_[0.,np.cumsum((z-u)[order])]
        assert np.all(np.diff(lo)>=-1e-10) and np.all(np.diff(hi)<=1e-10)
        assert lo.max()<=ea-eb+1e-9 and hi.min()>=ea-eb-1e-9
        assert max(abs(lo[-1]-(ea-eb)),abs(hi[-1]-(ea-eb)))<1e-9
        signs=(lo>T).astype(int)-(hi< -T).astype(int)
        assert signs[-1]==truth and np.all((signs==0)|(signs==truth))
        need=int(np.argmax(signs!=0)) if truth else -1
        for pct in BUDGETS:
            k=0 if signs[0] else K*pct//100
            req=rep=0
            if k:
                mask=np.zeros(K,bool)
                mask[order[:k]]=True
                token=np.packbits(mask).tobytes()
                if token not in cache:
                    cache[token]=tuple(map(len,request(mask,packed)))
                req,rep=cache[token]
            yield dict(side=side,method=method,pct=pct,mixed=K,queried=k,need=need,lo=lo[k],hi=hi[k],
                decision=signs[k],summary=summary,request=req,reply=rep,total=summary+req+rep,native=native,maxerr=err)

