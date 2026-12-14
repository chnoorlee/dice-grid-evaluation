"""Inventory release-level matches independently of any model predictions."""
import json
from collections import defaultdict

from prepare import DATA, records

def groups(rows,key):
    same = defaultdict(list)
    for row in rows:
        same[key(row)].append((row["case"],row["center"]))
    return [v for v in same.values() if len(v)>1]


def main():
    rows = [json.loads((DATA/"cache"/r["case"]/"meta.json").read_text()) for r in records()]
    d = {r:groups(rows,lambda row:row["inputs"][r]["array_sha256"]) for r in ["dwi","adc"]}
    d["both"] = groups(rows,lambda row:tuple(row["inputs"][r]["array_sha256"] for r in ("dwi","adc")))
    print(json.dumps(d,indent=1))
    for r in rows:
        if any((r["case"],r["center"]) in v for vv in d.values() for v in vv):
            print(r["case"],r["angle"],r["ml"],r["inputs"]["msk"]["sha256"][:12],r["Nshape"])
    (DATA/"matches.json").write_text(json.dumps(d,indent=2))


if __name__=="__main__":
    main()
