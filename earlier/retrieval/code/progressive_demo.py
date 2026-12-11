"""Replay the complete decision policy on three trusted NIfTI masks. Research use."""
import argparse,json
from pathlib import Path
import numpy as np
import nibabel as nib
from complete import stop
from retrieval import frame
from audit import make_index,select,answer,decode,resolve

def progressive(ref,label,files,labels):
    msg,geom,private,full=make_index(ref,label,8)
    req,state=select(msg,geom,files,labels,50)
    h,info,mask=state
    ca,cb=info['constant']
    l,u=info['paired']
    a,b=ca-cb+l.sum(),ca-cb+u.sum()
    total=len(msg)
    k=len(mask)
    j=0
    stage='counts'
    if stop(a,b) is None and req:
        reply=answer(private,req)
        partial=resolve(state,reply)
        a,b=partial['lower'],partial['upper']
        total+=1+len(req)+len(reply)
        j=int(mask.sum())
        stage='half'
    if stop(a,b) is None:
        # The server keeps the bitmap and returns the complementary blocks in order.
        server_mask=np.unpackbits(np.frombuffer(decode(req),np.uint8),count=k).astype(bool) if req else np.zeros(k,bool)
        rest=frame(private[~server_mask].tobytes())
        total+=1+len(rest)
        received=np.empty((k,8**3//8),np.uint8)
        if j:received[mask]=np.frombuffer(decode(reply),np.uint8).reshape(j,-1)
        received[~mask]=np.frombuffer(decode(rest),np.uint8).reshape(k-j,-1)
        # Reassemble locally. No retransmission of previously returned bits.
        final=resolve((h,info,np.ones(k,bool)),frame(received.tobytes()))
        a,b=final['lower'],final['upper']
        j=k
        stage='full'
    return dict(decision={1:'A',-1:'B',0:'within_deadband'}[stop(a,b)],lower=float(a),upper=float(b),
        stage=stage,requested=j,mixed=k,payload=total,complete_crop=full,
        complete_tiled=len(msg)+(len(frame(private.tobytes())) if k else 0))

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('reference')
    p.add_argument('A')
    p.add_argument('B')
    p.add_argument('labels',nargs=3,type=int,help='reference, A and B codes')
    args=p.parse_args()
    print(json.dumps(progressive(args.reference,args.labels[0],[args.A,args.B],args.labels[1:]),indent=2))

