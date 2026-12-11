from inputs import *
import torch,random,datetime,time,json,sys
from torch import nn
import torch.nn.functional as F
torch.set_num_threads(2)
torch.backends.cudnn.allow_tf32=True
fmt=torch.channels_last_3d
def block(a,b,d=1):
    return nn.Sequential(nn.Conv3d(a,b,3,padding=d,dilation=d,bias=False),nn.GroupNorm(4,b),nn.SiLU())
class Unit(nn.Module):
    def __init__(self,a,b,k,d=1):
        super().__init__()
        self.k=k
        self.first=block(a,b)
        self.second=block(b+a if k=='dense' else b,b,d)
        if k=='residual': self.skip=nn.Conv3d(a,b,1,bias=False)
        if k=='se': self.gate=nn.Sequential(nn.AdaptiveAvgPool3d(1),nn.Conv3d(b,b//4,1),nn.SiLU(),nn.Conv3d(b//4,b,1),nn.Sigmoid())
    def forward(self,x):
        h=self.first(x)
        y=self.second(torch.cat([x,h],1) if self.k=='dense' else h)
        if self.k=='residual': return y+self.skip(x)
        if self.k=='se': return y*self.gate(y)
        return y
class Net(nn.Module):
    def __init__(self,k):
        super().__init__()
        self.a,self.b,self.c=Unit(1,8,k),Unit(8,16,k),Unit(16,32,k,2 if k=='dilated' else 1)
        self.u,self.v=Unit(48,16,k),Unit(24,8,k)
        self.out=nn.Conv3d(8,3,1)
        self.gated=k=='gated'
        if self.gated: self.ga,self.gb=nn.Conv3d(16,1,1),nn.Conv3d(32,1,1)
    def forward(self,x):
        a=self.a(x)
        b=self.b(F.max_pool3d(a,2))
        c=F.interpolate(self.c(F.max_pool3d(b,2)),scale_factor=2)
        if self.gated: b=b*self.gb(c).sigmoid()
        u=F.interpolate(self.u(torch.cat([c,b],1)),scale_factor=2)
        if self.gated: a=a*self.ga(u).sigmoid()
        return self.out(self.v(torch.cat([u,a],1)))
def dataset():
    shape=(44,60,48)
    X=np.zeros((260,1,*shape),np.float32)
    Y=np.zeros((160,*shape),np.uint8)
    crop=[]
    with tarfile.open(data/'Task04_Hippocampus.tar') as t:
        for i,s in enumerate(ids):
            a=volume(t,s,False)
            x=a.get_fdata(dtype=np.float32)
            assert np.all(np.isfinite(x)) and x.std()>0 and np.allclose(a.header.get_zooms(),1)
            loc=tuple(slice((n-l)//2,(n-l)//2+l) for n,l in zip(shape,x.shape))
            crop.append(loc)
            X[(i,0,*loc)]=(x-x.mean())/x.std()
            if i<160:
                b=volume(t,s,True)
                assert np.allclose(a.affine,b.affine) and x.shape==b.shape and set(np.unique(b.get_fdata()))=={0,1,2}
                Y[(i,*loc)]=b.get_fdata()
    return torch.tensor(X,device='cuda'),torch.tensor(Y,device='cuda'),crop
def run():
    X,Y,crop=dataset()
    print(datetime.datetime.now().isoformat(),torch.__version__,torch.cuda.get_device_name(),flush=True)
    for j,k in enumerate(models):
        if (D/'predictions'/(k+'.npz')).exists(): continue
        start=time.perf_counter()
        torch.manual_seed(2601+j)
        gen=np.random.default_rng(408)
        net=Net(k).to('cuda',memory_format=fmt)
        opt=torch.optim.AdamW(net.parameters(),lr=.002,weight_decay=.01,fused=True)
        sch=torch.optim.lr_scheduler.CosineAnnealingLR(opt,800)
        losses=[]
        for step in range(1,801):
            ix=torch.as_tensor(gen.integers(160,size=4),device='cuda')
            x,y=X[ix],Y[ix].long()
            flip=torch.as_tensor(gen.random(4)<.5,device='cuda')[:,None,None,None]
            x=torch.where(flip[:,None],x.flip(2),x)
            y=torch.where(flip,y.flip(1),y)
            opt.zero_grad(set_to_none=True)
            with torch.autocast('cuda',dtype=torch.bfloat16): logits=net(x.contiguous(memory_format=fmt))
            z=logits.float()
            p=z.softmax(1)[:,1:]
            truth=torch.stack([y==1,y==2],1).float()
            ax=(2,3,4)
            loss=F.cross_entropy(z,y)+1-((2*(p*truth).sum(ax)+1e-5)/(p.sum(ax)+truth.sum(ax)+1e-5)).mean()
            loss.backward()
            opt.step()
            sch.step()
            losses.append(loss.detach())
            if step in [1,10] or step%100==0:
                print(k,step,round(float(loss.detach()),5),round(time.perf_counter()-start,2),flush=True)
                assert torch.isfinite(torch.stack(losses)).all()
        net.eval()
        torch.save(net.state_dict(),D/'models'/(k+'.pt'))
        pred={}
        with torch.no_grad():
            for i in range(160,260,4):
                res=net(X[i:i+4]).argmax(1).byte().cpu().numpy()
                for a in range(4): pred[ids[i+a]]=res[a][crop[i+a]]
        (D/'results'/(k+'_train.json')).write_text(json.dumps(dict(seed=2601+j,parameters=sum(p.numel() for p in net.parameters()),seconds=time.perf_counter()-start,loss=torch.stack(losses).tolist())))
        np.savez_compressed(D/'predictions'/(k+'.npz'),**pred)
if __name__=='__main__': run()
