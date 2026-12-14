"""Check the published SOOP selection, metadata, artifacts and exact-array overlap."""

import argparse
import csv
from hashlib import sha256
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROLES = {"TRACE": "dwi", "ADC": "adc", "mask": "msk"}


def require(test, message):
    if not test:
        raise ValueError(message)


def rows(name):
    with (HERE / name).open(newline="") as stream:
        return list(csv.DictReader(stream))


def check(audit=None, cache=None):
    lock = json.loads((HERE / "LOCK.json").read_text())
    for file, digest in lock["sha256"].items():
        require(sha256((HERE / file).read_bytes()).hexdigest() == digest, "Changed " + file)
    frame = rows("../soopdata/cohort.csv")
    primary = rows("../soopdata/selection.csv")
    for file in ("load.py", "fetch.py"):
        previous_code = (HERE.parent / "soopdata" / file).read_bytes()
        extra_code = (HERE / file).read_bytes()
        require(
            extra_code
            == previous_code.replace(b' / "private" / "soop"', b' / "private" / "soop_extra"'),
            "Primary script differs " + file,
        )
    cases = {r["case"] for r in frame}
    require(len(cases) == len(frame) == 1451, "Invalid sampling frame")
    ordered = sorted((sha256(("SOOP-20261213/" + s).encode("utf8")).hexdigest(), s) for s in cases)
    expected = [dict(rank=str(i + 1), case=s, key=h) for i, (h, s) in enumerate(ordered)]
    require(frame == expected and expected[:256] == primary, "Primary sampling order")
    require(expected[256:352] == rows("selection.csv"), "Secondary sampling order")
    ids = [r["case"] for r in frame[256:352]]
    files = rows("manifest.csv")
    require(len(files) == 288, "Invalid manifest length")
    hashes = {(r["case"], r["role"]): r["sha256"] for r in files}
    require(set(hashes) == {(s, t) for s in ids for t in ROLES}, "Invalid manifest coverage")
    if cache is not None:
        for r in files:
            data = (cache / r["case"] / (r["role"] + ".nii.gz")).read_bytes()
            require(
                len(data) == int(r["size"]) and sha256(data).hexdigest() == r["sha256"], r["path"]
            )
    qc = rows("qc.csv")
    require([r["case"] for r in qc] == ids, "QC order")
    require([r["rank"] for r in qc] == [str(i + 1) for i in range(256, 352)], "QC rank")
    require(all(r["eligible"] in ("0", "1") for r in qc), "Missing eligibility")
    stats = json.loads((HERE / "qc_summary.json").read_text())
    inputs = json.loads((HERE / "input_audit.json").read_text())
    mapping = {r["case"]: r for r in inputs}
    require(len(mapping) == len(inputs) and set(mapping) <= set(ids), "Audit subjects")
    previous = set()
    if audit is not None:
        prior = audit.read_bytes()
        require(sha256(prior).hexdigest() == stats["prior_digest"], "Wrong prior input audit")
        previous = {
            r["inputs"][k]["array_sha256"] for r in json.loads(prior) for k in ("dwi", "adc")
        }
    primary_inputs = (HERE.parent / "soopdata" / "input_audit.json").read_bytes()
    require(sha256(primary_inputs).hexdigest() == stats["prior_soop_digest"], "Original SOOP audit")
    originals = json.loads(primary_inputs)
    require([r["case"] for r in originals] == [r["case"] for r in primary], "Primary SOOP coverage")
    seen_primary = {r["inputs"][k]["array_sha256"] for r in originals for k in ("dwi", "adc")}
    require(not set(ids).intersection(r["case"] for r in originals), "ID overlap")
    seen = set()
    accepted = []
    for row in qc:
        s = row["case"]
        if row["reason"] in ("invalid", "missing"):
            require(row["eligible"] == "0" and s not in mapping, "Invalid excluded case")
            continue
        info = mapping[s]
        for role, k in ROLES.items():
            data = info["inputs"][k]
            require(data["sha256"] == hashes[s, role], "Source digest mismatch")
            require(data["units"] == "mm" and 0 <= data["ref_error_mm"] <= 0.005, "Geometry")
        digests = {info["inputs"][k]["array_sha256"] for k in ("dwi", "adc")}
        if audit is None and row["reason"] == "ISLES_match":
            require(row["eligible"] == "0", "Unexcluded cross-study duplicate")
            continue
        reason = ""
        if previous & digests:
            reason = "ISLES_match"
        elif seen_primary & digests:
            reason = "primary_SOOP_match"
        elif seen & digests:
            reason = "SOOP_match"
        require(reason == row["reason"] and row["eligible"] == str(int(not reason)), "Eligibility")
        if not reason:
            seen.update(digests)
            accepted.append(info)
    require(stats["sample"] == len(qc) and stats["eligible"] == len(accepted), "Cohort size")
    require(stats["empty"] == sum(r["ml"] == 0 for r in accepted), "Empty references")
    require(stats["nonbinary"] == sum(r["nonbinary"] for r in accepted), "Nonbinary references")
    print("Disjoint rank segment 257 to 352, primary SOOP hashes checked")
    print(f"Matched {len(frame)}, selected {len(ids)}, eligible {len(accepted)}")
    print("Prior array check", audit is not None, "File digest check", cache is not None)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit", type=Path, help="Original ISLES input_audit.json")
    parser.add_argument("--cache", type=Path, help="SOOP directory containing subject folders")
    opts = parser.parse_args()
    check(opts.audit, opts.cache)
