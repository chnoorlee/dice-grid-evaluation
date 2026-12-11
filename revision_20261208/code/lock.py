from pathlib import Path
import hashlib,datetime,json,tarfile,zipfile
D=Path(__file__).resolve().parents[1]
root=D.parent
sha=lambda b:hashlib.sha256(b).hexdigest()
files=['data/Task04_Hippocampus.tar','data/kvasir-seg.zip','data/pranet-benchmark-map.zip','outputs/amos22_run/amos22_scores.csv','submission/Manuscript_LaTeX.zip','submission/Reproducibility.zip']
def prepare():
    with tarfile.open(root/files[0]) as t:
        ids=sorted([row['image'].split('/')[-1] for row in json.load(t.extractfile('Task04_Hippocampus/dataset.json'))['training']],key=lambda s:sha(('MedIA-v1|'+s).encode()))
    assert len(set(ids))==len(ids)==260
    return ('id,role\n'+''.join(s+','+('fit' if i<160 else 'score')+'\n' for i,s in enumerate(ids))).encode()
if __name__=='__main__':
    with zipfile.ZipFile(root/files[-1]) as z:
        assert z.read('amos22/amos22_scores.csv')==(root/files[3]).read_bytes()
    lock=D/'LOCK.json'
    if not lock.exists(): (D/'split.csv').write_bytes(prepare())
    assert prepare()==(D/'split.csv').read_bytes()
    hashes={s:sha((root/s).read_bytes()) for s in files+[D.name+'/'+f for f in ['PROTOCOL.md','split.csv','code/geometry.py','code/lock.py']]}
    if lock.exists(): assert json.loads(lock.read_text())['sha256']==hashes
    else:
        with lock.open('x') as f: json.dump(dict(created_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),sha256=hashes),f,indent=2)
    print(lock.read_text())
