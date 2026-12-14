"""Check every event against the original ledger and translate shards into audit tables."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
from hashlib import sha256
import json
from pathlib import Path
import statistics

from run_amos import (
    DELTA, FAMILIES, HASHES, HERE, PROTOCOL_SHA, TOL, digest, read_targets, require,
)


GROUPS = ("union", "reversal", "close", "close_reversal", "reference")
CLASSES = ("opposite_strict", "loss_only", "guaranteed", "unresolved")


def include(row, group):
    if group == "union":
        return True
    if group == "close_reversal":
        return row["close"] and row["reversal"]
    return row[group]


def flatten(endpoints):
    flat = {}
    for side in ("low", "high"):
        point = endpoints[side]
        require(abs(point["gap"] - (point["a"] - point["b"])) <= 1e-15, "Incorrect gap")
        require(0 <= point["a"] <= 1 and 0 <= point["b"] <= 1 and
                point["error"] <= TOL and point["n_changed"] % 2 == 0, "Endpoint QC")
        require(len(bytes.fromhex(point["sha256"])) == 32, "Bad endpoint digest")
        flat.update({f"{side}_{key}": value for key, value in point.items()})
    return flat


def classify(row, lo, hi):
    g = row["gap"]
    require(abs(g) > DELTA and lo - TOL <= row["low_gap"] <= g + TOL and
            g - TOL <= row["high_gap"] <= hi + TOL, "Endpoint containment")
    worst = row["low_gap"] if g > 0 else -row["high_gap"]
    bound = lo if g > 0 else -hi
    if worst < -DELTA - TOL:
        status = "opposite_strict"
    elif worst < DELTA - TOL:
        status = "loss_only"
    elif bound > DELTA + TOL:
        status = "guaranteed"
    else:
        status = "unresolved"
    require(status not in ("loss_only", "opposite_strict") or not row.get("joint_cert", 0),
            "Strict certificate contradicted")
    row.update(classification=status, worst_directed=worst, bound_directed=bound,
               opposite_sign=worst < -1e-12)


def summarize(group, family, rows):
    total = len(rows)
    classes = Counter(r["classification"] for r in rows)
    n_class = {k: classes[k] for k in CLASSES}
    require(sum(n_class.values()) == total, "Classes fail to partition group")
    unique = lambda rr: len({(x["case"], x["label"]) for x in rr})
    examples = [r for r in rows if r["classification"] == "opposite_strict"]
    record = dict(group=group, family=family, n=total, scans=len({x["case"] for x in rows}),
                  case_organs=unique(rows), **n_class, constructed_loss_inclusive=len(examples) +
                  classes["loss_only"], opposite_sign=sum(x["opposite_sign"] for x in rows),
                  opposite_strict_scans=len({x["case"] for x in examples}),
                  opposite_strict_case_organs=unique(examples))
    if family != "aligned":
        record.update(joint_cert=sum(bool(r["joint_cert"]) for r in rows),
                      median_joint_width=statistics.median(x["joint_hi"] - x["joint_lo"] for x in rows),
                      median_conditional_width=statistics.median(x["outer_hi"] - x["outer_lo"] for x in rows))
    return record


def save(path, items):
    with path.open("w", newline="", encoding="utf8") as f:
        w = csv.DictWriter(f, fieldnames=items[0].keys(), lineterminator="\n")
        w.writeheader()
        w.writerows(items)
    return digest(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("ledger", type=Path)
    parser.add_argument("--shards", type=Path, default=HERE / "shards")
    parser.add_argument("--output", type=Path, default=HERE / "results")
    args = parser.parse_args()
    meta = json.loads((args.shards / "run.json").read_bytes())
    identity = meta.pop("identity")
    require(sha256(json.dumps(meta, sort_keys=True).encode("utf8")).hexdigest() == identity,
            "Computation receipt mismatch")
    require(meta["input_hashes"] == HASHES and digest(args.ledger) == HASHES["outputs/amos22_scores.csv"],
            "Wrong input digests")
    require(meta["protocol"] == PROTOCOL_SHA == digest(HERE / "PROTOCOL.md"), "Protocol mismatch")
    for file, checksum in meta["scripts"].items():
        require(digest(HERE / file) == checksum, f"Changed {file}")
    items = read_targets(args.ledger)
    aligned, shifted, inputs = [], [], []
    for case in sorted(items):
        file = args.shards / f"{case}.json"
        data = json.loads(file.read_bytes())
        require(data["case"] == case and data["identity"] == identity, "Wrong shard")
        inputs.append(dict(case=case, shard_sha256=digest(file), **data["inputs"]))
        labels = {}
        for record in data["aligned"]:
            label = record["label"]
            require(record["case"] == case and label not in labels, "Aligned record mismatch")
            require(max(record["raw_error"], record["linear_error"]) <= TOL, "Original gap QC")
            row = dict(**record)
            row.update(flatten(row.pop("endpoints")))
            classify(row, row["low_gap"], row["high_gap"])
            labels[label] = row
            aligned.append(row)
        require(set(labels) == {key[0] for key in items[case]}, "Aligned records missing")
        visited = set()
        for record in data["shifted"]:
            key = (record["label"], record["phase_eighths"])
            require(key not in visited, "Duplicate phase")
            visited.add(key)
            original = items[case][key]
            require(all(record[k] == v for k, v in original.items()), "Ledger mismatch")
            a = labels[key[0]]
            require(abs(a["gap"] - record["gap"]) <= TOL and record["fraction_error"] <= TOL and
                    0 <= record["active_final"] <= record["active_initial"], "Record QC")
            x, y = record["outer_lo"], record["outer_hi"]
            require(x == max(record["joint_lo"], record["dual_lo"]) and
                    y == min(record["joint_hi"], record["dual_hi"]), "Incorrect intersection")
            families = record.pop("endpoints")
            for family in FAMILIES:
                row = dict(**record, family=family, **flatten(families[family]))
                require(x - TOL <= row["low_gap"] and row["high_gap"] <= y + TOL, "Non-nested")
                if family == "center_aligned":
                    require(a["low_gap"] - TOL <= row["low_gap"] and
                            row["high_gap"] <= a["high_gap"] + TOL, "Aligned bound contradicted")
                # Use the same valid outer bound under all three restrictions.
                classify(row, row["outer_lo"], row["outer_hi"])
                shifted.append(row)
                x, y = row["low_gap"], row["high_gap"]
        require(visited == set(items[case]), "Missing observations")
    summary, by_phase, cross = [], [], []
    for group in GROUPS:
        members = set()
        for family in FAMILIES:
            block = [r for r in shifted if r["family"] == family and include(r, group)]
            summary.append(summarize(group, family, block))
            members.update((r["case"], r["label"]) for r in block)
            for p in (1, 3, 5, 7):
                subset = [r for r in block if r["phase_eighths"] == p]
                if subset:
                    by_phase.append(dict(phase_eighths=p, **summarize(group, family, subset)))
            for joint in (False, True):
                counts = Counter(r["classification"] for r in block if bool(r["joint_cert"]) == joint)
                cross.append(dict(group=group, family=family, published_certified=joint,
                                  **{k: counts[k] for k in CLASSES}))
        aa = [r for r in aligned if (r["case"], r["label"]) in members]
        summary.append(summarize(group, "aligned", aa))
    tables = {"shifted.csv": shifted, "aligned.csv": aligned, "inputs.csv": inputs,
              "summary.csv": summary, "by_phase.csv": by_phase, "cross.csv": cross}
    args.output.mkdir(exist_ok=True, parents=True)
    hashes = {name: save(args.output / name, rows) for name, rows in tables.items()}
    checks = dict(
        n_shards=len(inputs), n_case_organs=len(aligned), n_shifted=len(shifted) // len(FAMILIES),
        n_rescored=2*(len(shifted)+len(aligned)),
        max_native_dice_error=max(x["raw_error"] for x in aligned),
        max_native_linear_error=max(x["linear_error"] for x in aligned),
        max_fraction_error=max(x["fraction_error"] for x in shifted),
        max_endpoint_error=max(x[k] for x in shifted+aligned for k in ("low_error", "high_error")),
    )
    receipt = dict(identity=identity, **meta, checks=checks, results=hashes,
                   summarize_sha256=digest(HERE / "summarize.py"))
    (args.output / "receipt.json").write_text(json.dumps(receipt, indent=2)+"\n", encoding="utf8")
    print(json.dumps(checks, indent=2))
    print((args.output / "summary.csv").read_text())


if __name__ == "__main__":
    main()
