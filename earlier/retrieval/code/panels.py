from pathlib import Path
import csv,tarfile,gzip,io,zipfile
import nibabel as nib
from PIL import Image
import numpy as np
D=Path(__file__).resolve().parents[1]
data=D/'data'
D=D/'inputs'
ids=[r['id'] for r in csv.DictReader((D/'split.csv').open())]
models=['plain','residual','dense','gated','dilated','se']
km=['UNet','UNet++','PraNet','SFA']
def volume(t,s,label):
    path='Task04_Hippocampus/'+('labelsTr/' if label else 'imagesTr/')+s
    return nib.Nifti1Image.from_bytes(gzip.decompress(t.extractfile(path).read()))
def mri():
    with tarfile.open(data/'Task04_Hippocampus.tar') as t:
        for s in ids[160:]:
            a=volume(t,s,True)
            assert np.allclose(a.affine,volume(t,s,False).affine)
            y=a.get_fdata()
            assert set(np.unique(y))=={0,1,2}
            p=np.stack([np.load(D/'predictions'/(m+'.npz'))[s] for m in models])
            assert p.shape==(6,*y.shape) and p.max()<=2
            yield s,np.concatenate([y[None].astype(np.uint8),p])
def kv():
    with zipfile.ZipFile(data/'pranet-benchmark-map.zip') as z,zipfile.ZipFile(data/'kvasir-seg.zip') as g:
        members=[{Path(n).stem:n for n in z.namelist() if n.startswith(m+'/Kvasir/') and n.endswith('.png') and not Path(n).name.startswith('.')} for m in km]
        assert len(members[0])==100 and all(set(a)==set(members[0]) for a in members)
        def read(f,n): return (np.asarray(Image.open(io.BytesIO(f.read(n))).convert('L'))>=128).astype(np.uint8)
        for s in sorted(members[0]):
            yield s,np.stack([read(g,'Kvasir-SEG/masks/'+s+'.jpg')]+[read(z,a[s]) for a in members])
