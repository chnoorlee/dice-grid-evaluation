"""Two independent network families for ISLES. No test-time access to labels."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import math
import os
import platform
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from prepare import DATA, HERE, records

STEPS = 4000
SEEDS = (20261214, 20261215)


def block(cin, cout, dim=3, stride=1):
    conv = nn.Conv3d if dim == 3 else nn.Conv2d
    layers = []
    for c, s in [(cin, stride), (cout, 1)]:
        layers.extend([conv(c, cout, 3, stride=s, padding=1, bias=False),
                       nn.GroupNorm(8, cout), nn.LeakyReLU(0.1, inplace=True)])
    return nn.Sequential(*layers)


class VolumeUNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.enc = nn.ModuleList([block(2,16), block(16,32), block(32,64), block(64,128)])
        self.up = nn.ModuleList([nn.ConvTranspose3d(c,c//2,2,stride=2) for c in (128,64,32)])
        self.dec = nn.ModuleList([block(c,c//2) for c in (128,64,32)])
        self.head = nn.Conv3d(16,1,1)

    def forward(self,x):
        skips = []
        for i, layer in enumerate(self.enc):
            x = layer(x if i == 0 else F.max_pool3d(x, 2))
            skips.append(x)
        for j, (up, dec) in enumerate(zip(self.up,self.dec)):
            x = dec(torch.cat([up(x),skips[-j-2]], dim=1))
        return self.head(x)


class SlicePyramid(nn.Module):
    def __init__(self):
        super().__init__()
        channels = (32,64,96,128,192)
        self.enc = nn.ModuleList([block(10,32,2)] + [
            block(i,o,2,2) for i,o in zip(channels,channels[1:])])
        self.lat = nn.ModuleList([nn.Conv2d(c,48,1) for c in channels])
        self.smooth = nn.ModuleList([block(48,48,2) for _ in range(4)])
        self.head = nn.Conv2d(48,1,1)

    def forward(self,x):
        features = []
        for enc, lat in zip(self.enc, self.lat):
            x = enc(x)
            features.append(lat(x))
        x = features.pop()
        for smooth, lower in zip(self.smooth, reversed(features)):
            x = smooth(lower+F.interpolate(x, size=lower.shape[2:],mode="bilinear",align_corners=False))
        return self.head(x)


def train_data(frame):
    data = []
    for row in records():
        if row["center"] == "1":
            folder = DATA / "cache" / row["case"]
            arr = np.load(folder / (frame+".npy"), mmap_mode="r")
            pos = np.load(folder / (frame+"_pos.npy"))
            if len(arr) != 3:
                raise ValueError("A training target is missing")
            data.append((arr,pos))
    if len(data) != 198:
        raise ValueError("Wrong training split")
    return data


def batch(data, volume, seed, step):
    rng = np.random.default_rng([seed,step])
    extent = np.array([48,64,64] if volume else [5,128,128])
    n = 4 if volume else 16
    patches = np.zeros((n,3,*extent),np.float32)
    for i in range(n):
        arr,pos = data[rng.integers(len(data))]
        shape = np.array(arr.shape[1:])
        if len(pos) and rng.random() < 0.67:
            center = pos[rng.integers(len(pos))].copy()
            jitter = np.array([12,16,16] if volume else [0,24,24])
            center += rng.integers(-jitter, jitter+1)
        else:
            center = rng.integers(shape//5, shape-shape//5)
        start = center-extent//2
        lo,hi = np.maximum(0,start), np.minimum(shape,start+extent)
        src = tuple(map(slice,lo,hi))
        dst = tuple(map(slice,lo-start,hi-start))
        patches[i][(slice(None),*dst)] = arr[(slice(None),*src)]
        for axis in (1,2,3):
            if rng.random() < 0.5:
                patches[i] = np.flip(patches[i],axis=axis)
    x, y = patches[:,:2], patches[:,2:]
    if not volume:
        x, y = x.reshape(n,10,128,128), y[:,:,2]
    return torch.from_numpy(np.ascontiguousarray(x)), torch.from_numpy(np.ascontiguousarray(y))


def loss_fn(logits,y):
    logits = logits.float()
    prob = logits.sigmoid()
    dice = (2*(prob*y).sum()+1)/(prob.sum()+y.sum()+1)
    return F.binary_cross_entropy_with_logits(logits,y) + 1-dice


def augment(x,volume):
    # One scale and offset per modality, shared across the adjacent slices.
    a = torch.rand((len(x),2,1,1,1),device=x.device)
    b = torch.rand_like(a)
    v = x if volume else x.reshape(len(x),2,5,*x.shape[2:])
    return torch.where(v!=0,v*(.85+.3*a)+.2*(b-.5),v).reshape_as(x)


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def train(model, volume, frame, seed, out, steps=STEPS, demo=None):
    data = train_data(frame) if demo is None else demo
    opt = torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=1e-4, fused=True)
    losses = []
    start = time.monotonic()
    model.train()
    with ThreadPoolExecutor(1) as pool:
        task = pool.submit(batch, data, volume, seed, 0)
        for t in range(steps):
            x,y = task.result()
            if t+1 < steps:
                task = pool.submit(batch, data, volume, seed, t+1)
            x = augment(x.cuda(),volume)
            y = y.cuda()
            lr = .001*.5*(1+math.cos(math.pi*t/steps))
            opt.param_groups[0]["lr"] = lr
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = model(x)
            loss = loss_fn(logits,y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),12.,error_if_nonfinite=True)
            opt.step()
            losses.append(loss.item())
            if (t+1)%100==0 or t==0 or t+1==steps:
                print(t+1, round(float(np.mean(losses[-100:])),6), round(time.monotonic()-start,2),
                      round(torch.cuda.max_memory_allocated()/1e9,2),flush=True)
    if not np.isfinite(losses).all():
        raise ValueError("Non-finite loss")
    if demo is None:
        np.savetxt(out/"losses.csv", losses, delimiter=",")
        torch.save(model.state_dict(),out/"weights.pt")
    return model.eval()


def predict(model, x, volume):
    if len(x)!=2 or x.ndim!=4:
        raise ValueError("Expected only DWI and ADC")
    z,h,w = x.shape[1:]
    if volume:
        pads = (0,-w%8,0,-h%8,0,-z%8)
        padded = F.pad(x[None],pads)
        return model(padded)[0,0,:z,:h,:w]
    padded = F.pad(x,(0,-w%16,0,-h%16,2,2))
    slices = padded.unfold(1,5,1).permute(1,0,4,2,3)
    predictions = [model(b.flatten(1,2))[:,0,:h,:w] for b in slices.split(12)]
    return torch.cat(predictions,dim=0)


@torch.inference_mode()
def evaluate(model,volume,frame,out):
    hashes = {}
    for row in records():
        if row["center"] == "2":
            case = row["case"]
            x = np.load(DATA/"cache"/case/(frame+".npy"))
            y = predict(model,torch.tensor(x,device="cuda",dtype=torch.float32),volume)
            if tuple(y.shape)!=x.shape[1:] or not torch.isfinite(y).all():
                raise ValueError(case)
            # Save logits on the original model frame, in XYZ order.
            dest = out / (case+".npy")
            np.save(dest, y.cpu().numpy().T.copy())
            hashes[case] = sha(dest)
    if len(hashes)!=52:
        raise ValueError("Wrong test split")
    return hashes


def main():
    p = argparse.ArgumentParser()
    p.add_argument("model",choices=("UN","UW","PN","PW"))
    p.add_argument("seed",type=int,choices=SEEDS)
    p.add_argument("--smoke",action="store_true")
    args = p.parse_args()
    volume = args.model[0]=="U"
    frame, seed = args.model[1], args.seed
    torch.manual_seed(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    model = (VolumeUNet() if volume else SlicePyramid()).cuda()
    if args.smoke:
        arr = np.zeros((3,61,115,113),np.float16)
        arr[:,25:40,49:70,60:80] = 1
        data = [(arr,np.argwhere(arr[2]>0))]
        train(model,volume,frame,seed,None,steps=8,demo=data)
        with torch.inference_mode():
            pred = predict(model,torch.tensor(arr[:2],device="cuda",dtype=torch.float32),volume)
            assert pred.shape==arr.shape[1:] and torch.isfinite(pred).all()
        print("Synthetic engineering check only",pred.shape)
        return
    meta = json.loads((DATA/"input_audit.json").read_text())
    if [(r["case"],r["center"]) for r in meta] != [(r["case"],int(r["center"])) for r in records()]:
        raise RuntimeError("Release audit mismatch")
    lock = json.loads((HERE/"fit_lock.json").read_text())
    for file, value in lock.items():
        if sha(HERE/file)!=value:
            raise RuntimeError("Lock mismatch: "+file)
    out = DATA / "jobs" / f"{args.model}-{seed}"
    out.mkdir(parents=True, exist_ok=False)
    info = dict(model=args.model,seed=seed,code=lock,inputs=sha(DATA/"input_audit.json"),
                python=platform.python_version(),gpu=torch.cuda.get_device_name(),
                torch=torch.__version__,cuda=torch.version.cuda,numpy=np.__version__,
                parameters=sum(p.numel() for p in model.parameters()),
                device=os.environ.get("CUDA_VISIBLE_DEVICES"))
    print(info,flush=True)
    train(model,volume,frame,seed,out)
    info["weights"] = sha(out/"weights.pt")
    info["logits"] = evaluate(model,volume,frame,out)
    (out/"complete.json").write_text(json.dumps(info,indent=2))
    print("COMPLETE",out,flush=True)


if __name__=="__main__":
    main()
