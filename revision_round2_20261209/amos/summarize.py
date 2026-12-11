"""Join the two real-network replays, retaining all nine prespecified targets."""

import csv
from collections import Counter
import json
from pathlib import Path

BASE = Path(__file__).resolve().parent
TARGETS = {
    "amos_0011": "left adrenal gland",
    "amos_0014": "gallbladder",
    "amos_0030": "right adrenal gland",
    "amos_0043": "left adrenal gland",
    "amos_0132": "left adrenal gland",
    "amos_0142": "right adrenal gland",
    "amos_0157": "left adrenal gland",
    "amos_0167": "right kidney",
    "amos_0398": "right adrenal gland",
}
THRESHOLD = 0.005000001


def direction(gap):
    return 1 if gap > THRESHOLD else -1 if gap < -THRESHOLD else 0


def outcome(native, sampled):
    a, b = direction(native), direction(sampled)
    if a == 0:
        return "native-neutral"
    if b == 0:
        return "sampled-neutral"
    return "reversal" if a != b else "native-direction"


def main():
    results = BASE / "results"
    expected = {case: set() for case in TARGETS}
    with (BASE.parents[1] / "outputs/amos22_run/amos22_scores.csv").open(newline="") as stream:
        for record in csv.DictReader(stream):
            if record["case"] in expected and record["family"] == "2x" and record["phase"] == "0.125":
                expected[record["case"]].add(record["label"])
    rows = []
    for case, target in TARGETS.items():
        pair = [
            json.loads((results / model / (case + ".json")).read_text()) for model in ("totalseg", "swin")
        ]
        if any(p["case"] != case or p["model"] != m for p, m in zip(pair, ("totalseg", "swin"))):
            raise ValueError(f"Model or case identity mismatch: {case}")
        a, b = pair
        if (
            a["reference_sha256"] != b["reference_sha256"]
            or a["scores"].keys() != b["scores"].keys()
            or a["scores"].keys() != expected[case]
            or target not in expected[case]
        ):
            raise ValueError("Reference or organ mismatch")
        for organ in a["scores"]:
            delta = {k: a["scores"][organ][k] - b["scores"][organ][k] for k in a["scores"][organ]}
            historical = outcome(delta["archived_native"], delta["archived_nearest"])
            if (historical == "reversal") != (organ == target):
                raise ValueError(f"Target list disagrees with locked ledger: {case}, {organ}")
            rows.append(
                {
                    "case": case,
                    "organ": organ,
                    "historical_target": organ == target,
                    "total_changed_voxels": a["native_argmax_mismatch_voxels"],
                    "swin_changed_voxels": b["native_argmax_mismatch_voxels"],
                    **delta,
                    **{
                        m + "_outcome": outcome(delta["native"], delta[m])
                        for m in ("nearest", "probability", "logit")
                    },
                }
            )
    targets = [r for r in rows if r["historical_target"]]
    for file, data in (("paired_targets.csv", targets), ("all_organs_selected_cases.csv", rows)):
        with (results / file).open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(data[0]))
            writer.writeheader()
            writer.writerows(data)
    summary = {
        "selected_ct_cases": len(TARGETS),
        "historical_reversal_targets": len(targets),
        "both_native_masks_exact_matches": sum(
            r["total_changed_voxels"] == r["swin_changed_voxels"] == 0 for r in targets
        ),
        "all_reference_positive_organs_in_selected_cts": len(rows),
        "target_outcomes": {
            m: dict(Counter(r[m + "_outcome"] for r in targets)) for m in ("nearest", "probability", "logit")
        },
    }
    (results / "target_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
