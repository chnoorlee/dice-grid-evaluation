"""Cross-check the published site sheet and audit report before scoring."""
import csv
import json
from collections import Counter
from pathlib import Path
import sys

import numpy as np
import openpyxl

from sample import HERE,sha


def audit(source, metadata):
    rows = list(openpyxl.load_workbook(source,read_only=True).active.values)
    if not (rows[0]==("case","center")):
        raise ValueError('Check failed: rows[0]==("case","center")')
    entries = [(case,int(c)) for case,c in rows[1:] if (case,c)!=(None,None)]
    with (HERE/"sites.csv").open(newline="") as h:
        if not (sorted(entries)==[(x["case"],int(x["center"])) for x in csv.DictReader(h)]):
            raise ValueError('Check failed: sorted(entries)==[(x["case"],int(x["center"])) for x in csv.DictReader(h)]')
    meta = json.loads(metadata.read_text())
    if not (sorted(entries)==[(r["case"],r["center"]) for r in meta]):
        raise ValueError('Check failed: sorted(entries)==[(r["case"],r["center"]) for r in meta]')
    if not (len(set(x for x,c in entries))==250):
        raise ValueError('Check failed: len(set(x for x,c in entries))==250')
    report = dict(sheet=sha(source),audit=sha(metadata),n=len(entries),case_ids_checked=True)
    for k in (1,2):
        q = [r for r in meta if r["center"]==k]
        inputs = [i for r in q for i in r["inputs"].values()]
        spacings = np.array([np.linalg.norm(np.array(r["N"])[:3,:3],axis=0) for r in q])
        qs = [i["q_s_mm"] for i in inputs if i["q_s_mm"] is not None]
        out = dict(n=len(q),array_pairs=len({tuple(r["inputs"][s]["array_sha256"] for s in ("adc","dwi")) for r in q}),
                   max_mm=max(i["ref_error_mm"] for i in inputs),n_qs=len(qs),
                   max_qs_mm=max(qs,default=None),
                   cases_qs_gt005=sum(any((i["q_s_mm"] or 0)>.005 for i in r["inputs"].values()) for r in q),units=dict(Counter(i["units"] for i in inputs)),
                   spacing_min=spacings.min(0).tolist(),spacing_max=spacings.max(0).tolist(),
                   empty=sum(r["ml"]==0 for r in q))
        for name in ["angle","ml"]:
            out[name] = np.percentile([r[name] for r in q],[0,25,50,75,100]).tolist()
        report[str(k)] = out
    for name in ["dwi","adc"]:
        digests = [{r["inputs"][name]["array_sha256"] for r in meta if r["center"]==k}
                   for k in (1,2)]
        if not (not digests[0].intersection(digests[1])):
            raise ValueError('Check failed: not digests[0].intersection(digests[1])')
        report[name+"_overlap"] = 0
    return report


if __name__=="__main__":
    obj = audit(*map(Path,sys.argv[1:]))
    (HERE/"results"/"split_check.json").write_text(json.dumps(obj,indent=2))
    print(obj)

