"""Reconstruct strata without feeding them into the retrieval policy."""
from pathlib import Path
import gzip,csv
from collections import defaultdict
D=Path(__file__).resolve().parents[1]
T=.005+1.e-9
files={'AMOS':'amos22_scores.csv','KiTS':'kits_predictions_scores.csv','MRI':'MRI_rows.csv.gz','Kvasir':'Kvasir_rows.csv.gz'}
def rows():
    groups=defaultdict(list)
    for panel,f in files.items():
        path=D/'inputs'/f
        with (gzip.open if f.endswith('gz') else open)(path,'rt',encoding='utf-8-sig') as stream:
            for r in csv.DictReader(stream):
                if r['family']!={'MRI':'2x2x4','Kvasir':'16x16'}.get(panel,'2x-2x-4x'):continue
                a,b={'AMOS':('totalseg','swin'),'KiTS':('resunet','unet')}.get(panel,(r.get('A'),r.get('B')))
                groups[panel,r['case'],r['label'],a,b].append(r)
    result={}
    for idx,(key,rs) in enumerate(sorted(groups.items())):
        p,c,l,a,b=key
        assert {float(x['phase']) for x in rs}=={.125,.375,.625,.875} and len(rs)==4
        r=rs[0]
        u,v=float(r['exact_a']),float(r['exact_b'])
        assert all((float(s['exact_a']),float(s['exact_b']))==(u,v) for s in rs)
        d=u-v
        def flip(x,y):return int(abs(d)>T and abs(x-y)>T and d*(x-y)<0)
        ev=[flip(float(z['nn_a']),float(z['nn_b'])) for z in rs]
        orig=flip(float(r['native_a']),float(r['native_b'])) if 'native_a' in r else 0
        if p=='AMOS':
            assert orig==int(r['native_reversal']=='True') and ev==[int(s['coarse_reversal']=='True') for s in rs]
        result[key]=dict(uid=idx,panel=p,case=c,label=l,A=a,B=b,split=r.get('split','other'),exact_a=u,exact_b=v,gap=d,
            eligible=int(abs(d)>T),close=int(T<abs(d)<=.020000001),events=sum(ev),hard=int(any(ev)),refrev=orig,
            oldcert_rev=sum(e and (float(z['joint_lo'])>T or float(z['joint_hi'])< -T) for e,z in zip(ev,rs)))
    aa=[r for r in result.values() if r['panel']=='AMOS']
    assert [len(aa),sum(x['hard'] for x in aa),sum(x['events'] for x in aa),sum(x['refrev'] for x in aa)]==[3572,351,451,9]
    return result
if __name__=='__main__':
    allrows=rows()
    for p in files:
        sub=[r for r in allrows.values() if r['panel']==p]
        print(p,len(sub),len({r['case'] for r in sub}),sum(r['hard'] for r in sub),sum(r['eligible'] for r in sub))

