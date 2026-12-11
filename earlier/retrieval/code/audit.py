"""Local trusted-file prototype. Separate archive and evaluator commands.
The common world transform is shared in advance. Never load untrusted files.
"""
from pathlib import Path
import argparse,struct,json,zlib
import numpy as np
import nibabel as nib
from ultracortex import reference_frame,align_lattice
from evaluate import crop
from retrieval import Summary,index,prepare,frame,policy,decide,blocks

def decode(buf):
    if len(buf)<4 or struct.unpack('<I',buf[:4])[0]!=len(buf)-4:raise ValueError('Length mismatch')
    return zlib.decompress(buf[4:])

def read_summary(buf):
    fmt='<BBIII6d'
    n=struct.calcsize(fmt)
    d,s,*m=struct.unpack(fmt,buf[:n])
    if d!=3 or s not in (4,8):raise ValueError('Expected side 4 or 8 in 3D')
    h=Summary(tuple(m[:3]),tuple(m[3:6]),tuple(m[6:]),s,np.frombuffer(decode(buf[n:]),dtype='<u2'))
    sizes=blocks(np.ones(h.shape,bool),s).sum(1)
    if len(h.counts)!=len(sizes) or not h.counts.any() or np.any(h.counts>sizes):raise ValueError('Invalid counts')
    return h

def make_index(file,label,side):
    im=nib.load(file)
    basis,edge=reference_frame(im)
    x,o,s,_=align_lattice(im,basis,edge)
    if not np.allclose(o,0,rtol=0,atol=1e-10):raise ValueError('Reference grid offset')
    r=crop(x==label,s)
    h,rb,n,full=index(r,side)
    msg=struct.pack('<BBIII6d',3,side,*h.shape,*h.origin,*h.spacing)+frame(h.counts.astype('<u2').tobytes())
    if n!=len(msg):raise ValueError('Header mismatch')
    valid=blocks(np.ones(r.shape,bool),side)
    mix=(h.counts>0)&(h.counts<valid.sum(1))
    return msg,dict(basis=basis.tolist(),edge=edge.tolist()),np.packbits(rb[mix],axis=1),full

def select(msg,geom,files,labels,pct):
    h=read_summary(msg)
    if not 0<=pct<=100:raise ValueError('Invalid budget')
    gs=[]
    for path,v in zip(files,labels,strict=True):
        x,o,s,_=align_lattice(nib.load(path),np.asarray(geom['basis']),np.asarray(geom['edge']))
        gs.append(crop(x==v,s,o))
    info=prepare(h,*gs)
    order,l,u=policy(info,'paired',(),h.side)
    ca,cb=info['constant']
    k=0 if decide(ca-cb+l.sum(),ca-cb+u.sum()) else len(l)*pct//100
    mask=np.zeros(len(l),bool)
    mask[order[:k]]=True
    req=frame(np.packbits(mask).tobytes()) if k else b''
    return req,(h,info,mask)

def answer(private,req):
    if not req:return b''
    mask=np.unpackbits(np.frombuffer(decode(req),dtype=np.uint8))
    if len(mask)!=(len(private)+7)//8*8 or mask[len(private):].any():raise ValueError('Bad bitmap')
    return frame(private[mask[:len(private)].astype(bool)].tobytes())

def resolve(state,rep):
    h,info,mask=state
    l,u=info['paired']
    ca,cb=info['constant']
    known=ca-cb
    if mask.any():
        bits=np.unpackbits(np.frombuffer(decode(rep),np.uint8)).reshape(int(mask.sum()),h.side**3)
        valid=blocks(np.ones(h.shape,bool),h.side)[info['mixed']][mask]
        if (bits[~valid]!=0).any() or not np.array_equal(bits.sum(1),h.counts[info['mixed']][mask]):
            raise ValueError('Inconsistent block reply')
        known+=((info['x'][mask]-info['y'][mask])*bits).sum()
    elif rep:raise ValueError('Unexpected bytes')
    lo,hi=known+l[~mask].sum(),known+u[~mask].sum()
    return dict(lower=float(lo),upper=float(hi),decision={1:'A',-1:'B',0:'unresolved'}[decide(lo,hi)],
        mixed=len(mask),queried=int(mask.sum()))

def main():
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest='action',required=True)
    a=sub.add_parser('index')
    a.add_argument('reference')
    a.add_argument('label',type=int)
    a.add_argument('--side',type=int,choices=[4,8],default=4)
    for mode in ['select','resolve']:
        a=sub.add_parser(mode)
        a.add_argument('A')
        a.add_argument('B')
        a.add_argument('labels',type=int,nargs=2)
        a.add_argument('--pct',type=int,default=25)
    sub.add_parser('answer')
    args=p.parse_args()
    if args.action=='index':
        msg,geo,private,native=make_index(args.reference,args.label,args.side)
        Path('summary.bin').write_bytes(msg)
        Path('geometry.json').write_text(json.dumps(geo))
        np.save('private.npy',private,allow_pickle=False)
        print(json.dumps(dict(summary_bytes=len(msg),native_comparator_bytes=native)))
    elif args.action=='answer':
        rep=answer(np.load('private.npy',allow_pickle=False),Path('request.bin').read_bytes())
        Path('reply.bin').write_bytes(rep)
    else:
        msg=Path('summary.bin').read_bytes()
        geo=json.loads(Path('geometry.json').read_text())
        req,state=select(msg,geo,[args.A,args.B],args.labels,args.pct)
        if args.action=='select':
            Path('request.bin').write_bytes(req)
        else:
            if req!=Path('request.bin').read_bytes():raise ValueError('Changed query')
            rep=Path('reply.bin').read_bytes()
            print(json.dumps(dict(**resolve(state,rep),payload=len(msg)+len(req)+len(rep))))
if __name__=='__main__':main()

