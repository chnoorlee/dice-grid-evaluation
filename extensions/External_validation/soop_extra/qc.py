"""Apply input exclusions in locked order, without predictions or scores."""

import argparse
import csv
from hashlib import sha256
import json
from pathlib import Path
import time

import numpy as np

if __package__:
    from .load import GEOMETRY, HERE, ROLES, ROOT, native_inputs
else:
    from load import GEOMETRY, HERE, ROLES, ROOT, native_inputs

ISLES_SHA = "bca9059c932c6b5e52ddbf8a595b0924e0bd6d905af557ea39552b68bf01da83"
CHANNELS = ("dwi", "adc")


def baseline(path):
    raw = path.read_bytes()
    if sha256(raw).hexdigest() != ISLES_SHA:
        raise ValueError("ISLES input audit mismatch")
    rows = json.loads(raw)
    if len(rows) != 250:
        raise ValueError("Expected all original inputs")
    return {r["inputs"][k]["array_sha256"] for r in rows for k in CHANNELS}


def save_table(path, rows):
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", newline="") as w:
        out = csv.DictWriter(w, fieldnames=rows[0], lineterminator="\n")
        out.writeheader()
        out.writerows(rows)
    for n in range(10):
        try:
            tmp.replace(path)
            return
        except PermissionError:
            if n == 9:
                raise
            time.sleep(0.1)


def summarize(items, qc):
    accepted = {r["case"] for r in qc if r["eligible"]}
    eligible = [r for r in items if r["case"] in accepted]

    def desc(values):
        return (
            dict(zip(("min", "median", "max"), map(float, np.percentile(values, [0, 50, 100]))))
            if values
            else None
        )

    return dict(
        sample=len(qc),
        eligible=len(eligible),
        excluded=[r for r in qc if not r["eligible"]],
        prior_digest=ISLES_SHA,
        prior_entries=250,
        prior_soop_entries=256,
        prior_soop_digest=sha256(
            (HERE.parent / "soopdata" / "input_audit.json").read_bytes()
        ).hexdigest(),
        nonbinary=sum(r["nonbinary"] for r in eligible),
        empty=sum(r["ml"] == 0 for r in eligible),
        angle_degrees=desc([r["angle"] for r in eligible]),
        lesion_ml=desc([r["ml"] for r in eligible]),
        q_s_mm=desc(
            [v["q_s_mm"] for r in eligible for v in r["inputs"].values() if v["q_s_mm"] is not None]
        ),
        q_s_above_005mm=sum(
            any(v["q_s_mm"] is not None and v["q_s_mm"] > 0.005 for v in r["inputs"].values())
            for r in eligible
        ),
        ref_error_mm=desc([v["ref_error_mm"] for r in eligible for v in r["inputs"].values()]),
    )


def run(audit, wait):
    expected = json.loads((HERE / "LOCK.json").read_text())["sha256"]
    for file, digest in expected.items():
        if sha256((HERE / file).read_bytes()).hexdigest() != digest:
            raise ValueError(f"Lock mismatch: {file}")
    if (
        sha256((GEOMETRY / "prepare.py").read_bytes()).hexdigest()
        != "a8f5ee385c2c90a3c3f1280de493987f7875ce20d28c5a1aceb8bfdd84d91a18"
    ):
        raise ValueError("Original prepare.py differs")
    prior = baseline(audit)
    primary = json.loads((HERE.parent / "soopdata" / "input_audit.json").read_text())
    if len(primary) != 256:
        raise ValueError("Primary SOOP input audit length")
    primary_seen = {r["inputs"][k]["array_sha256"] for r in primary for k in CHANNELS}
    seen = {}
    with (HERE / "selection.csv").open(newline="") as stream:
        subjects = list(csv.DictReader(stream))
    if [int(s["rank"]) for s in subjects] != list(range(257, 353)):
        raise ValueError("Unexpected rank block")
    items = []
    qc = []
    for s in subjects:
        case = s["case"]
        row = dict(rank=s["rank"], case=case, eligible=0, reason="", detail="")
        deadline = time.monotonic() + wait
        while time.monotonic() < deadline and not all(
            (ROOT / case / (k + ".nii.gz")).exists() for k in ROLES
        ):
            time.sleep(1)
        try:
            info, _, _ = native_inputs(case)
        except FileNotFoundError:
            if wait:
                raise
            row["reason"] = "missing"
        except ValueError as exc:
            row.update(reason="invalid", detail=str(exc))
        else:
            items.append(info)
            hashes = {k: info["inputs"][k]["array_sha256"] for k in CHANNELS}
            a = [k for k, h in hashes.items() if h in prior]
            p = [k for k, h in hashes.items() if h in primary_seen]
            b = [f"{k}:{seen[h]}" for k, h in hashes.items() if h in seen]
            if a:
                row.update(reason="ISLES_match", detail=",".join(a))
            elif p:
                row.update(reason="primary_SOOP_match", detail=",".join(p))
            elif b:
                row.update(reason="SOOP_match", detail=",".join(b))
            else:
                row["eligible"] = 1
                seen.update({h: case for h in hashes.values()})
        qc.append(row)
        save_table(HERE / "qc.csv", qc)
        if len(qc) % 8 == 0 or not row["eligible"]:
            print(len(qc), row["reason"], row["detail"], flush=True)
    (HERE / "input_audit.json").write_text(json.dumps(items, allow_nan=False))
    report = summarize(items, qc)
    (HERE / "qc_summary.json").write_text(json.dumps(report, indent=2, allow_nan=False))
    print(report)


if __name__ == "__main__":
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("prior_inputs", type=Path)
    args.add_argument(
        "--wait",
        type=int,
        default=0,
        help="Seconds per case while a concurrent transfer is in progress",
    )
    options = args.parse_args()
    run(options.prior_inputs, options.wait)
