"""Produce complete held-out estimates and checks from the numerical ledger only."""
import itertools
import json

import numpy as np
import pandas as pd

from score import BAND, DEST, MODELS, RULES, SEEDS


def sign(x,threshold=BAND):
    return (x>threshold).astype(int)-(x < -threshold).astype(int)


def changes(x,y):
    a,b = sign(x), sign(y)
    result = dict(n=len(x),eligible=np.count_nonzero(a),
                  strict=np.count_nonzero(a*b==-1),
                  raw=np.count_nonzero(sign(x,1e-12)*sign(y,1e-12)==-1),
                  mean_strict=bool(sign(x.mean())*sign(y.mean())==-1),
                  mean_raw=bool(sign(x.mean(),1e-12)*sign(y.mean(),1e-12)==-1))
    for i,j in itertools.product(range(-1,2),repeat=2):
        result["m0p"[i+1]+"_to_"+"m0p"[j+1]] = int(((a==i)&(b==j)).sum())
    return result


def estimate(x,draws,name):
    lo,hi = np.percentile(x[draws].mean(axis=1),[2.5,97.5])
    return {name:x.mean(),name+"_lo":lo,name+"_hi":hi}


def summarize(df,source,seed,path,models,pairs):
    for rule in RULES:
        view = df.loc[df.seed==seed].copy()
        if source=="exclude_qs":
            view = view.loc[~view.case.isin(path)]
        elif source=="nonempty":
            view = view.loc[view.ref_count>0]
        if source=="finite_N":
            den = view[rule+"_count"]+view.ref_count-view[rule+"_outside"]
            if not ((den>0).all()):
                raise ValueError('Check failed: (den>0).all()')
            view[rule] = 2*view[rule+"_hit"]/den
        base = view.pivot(index="case",columns="model",values="physical")[list(MODELS)]
        new = view.pivot(index="case",columns="model",values=rule)[list(MODELS)]
        if not (not (base.isna().any().any() or new.isna().any().any())):
            raise ValueError('Check failed: not (base.isna().any().any() or new.isna().any().any())')
        n = len(base)
        rng = np.random.default_rng(20261212)
        draws = rng.integers(0,n,(10000,n))
        meta = dict(scope=source,seed=seed,rule=rule)
        for a in MODELS:
            x,y = base[a].to_numpy(),new[a].to_numpy()
            own = view.loc[view.model==a]
            models.append(dict(**meta,model=a,n=n,**estimate(x,draws,"phys"),
                               **estimate(y,draws,"sampled"),**estimate(y-x,draws,"shift"),
                               mean_abs=np.abs(y-x).mean(),max_abs=np.abs(y-x).max(),
                               rank_phys=int(base.mean().rank(ascending=False,method="min")[a]),
                               rank_new=int(new.mean().rank(ascending=False,method="min")[a]),
                               self_mean=own["self"].mean(),empty=int((own.pred_count==0).sum()),
                               outside=own[rule+"_outside"].sum()))
        for a,b in itertools.combinations(MODELS,2):
            x,y = (base[a]-base[b]).to_numpy(),(new[a]-new[b]).to_numpy()
            pairs.append(dict(**meta,pair=a+"-"+b,**changes(x,y),
                              **estimate(x,draws,"phys"),**estimate(y,draws,"sampled"),
                              **estimate(y-x,draws,"shift"),mean_abs=np.abs(y-x).mean(),
                              max_abs=np.abs(y-x).max()))


def check(df):
    ws = df.loc[df.model.str.endswith("W")]
    info = dict(n=len(ws),refined=int(ws.mid16.count()),
                max_reverse=float(abs(ws.physical-ws.reverse).max()),
                max_self_reverse=float(abs(ws["self"]-ws.self_reverse).max()),
                max8=float(abs(ws.mid8-ws.physical).max()),
                final_max=float(abs(ws.final_mid-ws.physical).max()),
                initial_gt=int((abs(ws.mid8-ws.physical)>.001).sum()),
                final_gt=int((abs(ws.final_mid-ws.physical)>.001).sum()))
    for k in ("mid8","final_mid"):
        states,flips = 0,0
        for seed in (*SEEDS,"avg"):
            frames = df.loc[df.seed==seed].pivot(index="case",columns="model")
            for a,b in itertools.combinations(MODELS,2):
                signs = {r:sign((frames[r][a]-frames[r][b]).to_numpy())
                         for r in ("physical",k,*RULES)}
                states += int((signs[k]!=signs["physical"]).sum())
                for rule in RULES:
                    flips += int(((signs[k]*signs[rule]==-1)!=(signs["physical"]*signs[rule]==-1)).sum())
        info[k+"_state_mismatch"] = states
        info[k+"_event_mismatch"] = flips
    return info


def main():
    df = pd.read_csv(DEST/"scores.csv",dtype={"seed":str},float_precision="round_trip")
    df["final_mid"] = df.mid16.fillna(df.mid8)
    if not (len(df)==624 and not df.duplicated(["case","model","seed"]).any()):
        raise ValueError('Check failed: len(df)==624 and not df.duplicated(["case","model","seed"]).any()')
    if not (set(df.seed)==set((*SEEDS,"avg")) and set(df.model)==set(MODELS)):
        raise ValueError('Check failed: set(df.seed)==set((*SEEDS,"avg")) and set(df.model)==set(MODELS)')
    if not (df.case.nunique()==52):
        raise ValueError('Check failed: df.case.nunique()==52')
    if not (all(df[c].between(-1e-10,1+1e-10).all() for c in ["physical","final_mid",*RULES])):
        raise ValueError('Check failed: all(df[c].between(-1e-10,1+1e-10).all() for c in ["physical","final_mid",*RULES])')
    if not (df.ref_count.min()>0):
        raise ValueError('Check failed: df.ref_count.min()>0')
    header = json.loads((DEST/"input_audit.json").read_text())
    cases = {r["case"] for r in header if r["center"]==2}
    if not (cases==set(df.case)):
        raise ValueError('Check failed: cases==set(df.case)')
    exclude = {r["case"] for r in header if r["center"]==2 and
               any((i["q_s_mm"] or 0)>.005 for i in r["inputs"].values())}
    if not (len(exclude)==6):
        raise ValueError('Check failed: len(exclude)==6')
    models,pairs = [],[]
    for scope,seed in itertools.product(("all","nonempty","exclude_qs","finite_N"),("avg",*SEEDS)):
        summarize(df,scope,seed,exclude,models,pairs)
    pd.DataFrame(pairs).to_csv(DEST/"pairs.csv",index=False)
    pd.DataFrame(models).to_csv(DEST/"models.csv",index=False)
    diagnostics = check(df)
    (DEST/"accuracy.json").write_text(json.dumps(diagnostics,indent=2))
    print(diagnostics)
    print(pd.DataFrame(pairs).iloc[:6,:].to_string(index=False))


if __name__=="__main__":
    main()
