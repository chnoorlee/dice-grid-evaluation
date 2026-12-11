"""End-to-end audit on a real KiTS19 reversal. Predictions use full 3-D fields."""
import tempfile,sys,zipfile,subprocess,json,gzip,csv
from pathlib import Path
from metadata import rows,D
r=next(r for r in rows().values() if r['panel']=='KiTS' and r['hard'])
c=r['case']
name=c+'.nii.gz'
label=1 if r['label']=='kidney' else 2
base=Path(sys.argv[1]).resolve()
with tempfile.TemporaryDirectory() as tmp:
    d=Path(tmp)
    def run(*args):
        msg=subprocess.check_output([sys.executable,str(D/'code/audit.py'),*map(str,args)],cwd=d,text=True)
        if msg:return json.loads(msg)
    paths=[]
    for m in ['resunet','unet']:
        with zipfile.ZipFile(base/f'kits19-{m}-modified.zip') as z:
            member,=[n for n in z.namelist() if Path(n).name==name]
            f=d/(m+'.nii.gz')
            f.write_bytes(z.read(member))
            paths.append(f)
    cost=run('index',base/'kits19'/name,label)
    got=[]
    for pct in [25,100]:
        args=(*paths,label,label,'--pct',pct)
        run('select',*args)
        run('answer')
        result=run('resolve',*args)
        assert result['lower']-1e-9<=r['gap']<=result['upper']+1e-9
        if pct==100:assert result['decision']==('A' if r['gap']>0 else 'B')
        got.append(dict(pct=pct,**result))
    print(json.dumps(dict(case=c,label=label,gap=r['gap'],**cost,batches=got),indent=2))

