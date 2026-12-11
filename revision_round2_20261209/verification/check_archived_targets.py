"""Replay the frozen direct box/intersection and center verifier on all nine archive targets."""

import argparse
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "analysis"))
sys.path.insert(0, str(HERE.parent / "amos"))
from summarize import TARGETS
from verify_amos22_direct import check_scores, load_masks, study_inputs


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "cache", type=Path, help="Cache containing raw/ and predictions/"
    )
    args = parser.parse_args()
    outputs = ROOT / "outputs" / "amos22_run"
    flow, scores_path, identity = study_inputs(outputs / "amos22_lock.json", outputs)
    by_case = {item["case"]: item for item in flow}
    rows = []
    for case, organ in TARGETS.items():
        grids, hashes, residual = load_masks(
            by_case[case], organ, args.cache / "raw", args.cache / "predictions"
        )
        observed, absolute_error = check_scores(
            scores_path, by_case[case], organ, grids
        )
        rows.append(
            dict(
                case=case,
                organ=organ,
                digests=hashes,
                residual_mm=residual,
                observed=observed,
                maximum_absolute_errors=absolute_error,
            )
        )
    maximum = max(max(row["maximum_absolute_errors"].values()) for row in rows)
    receipt = dict(
        case_organ_targets=len(rows),
        unique_per_model_native_and_nearest_scores=4 * len(rows),
        maximum_absolute_score_error=maximum,
        identity=identity,
        targets=rows,
    )
    (HERE / "archived_target_verification.json").write_text(
        json.dumps(receipt, indent=2) + "\n", encoding="utf-8"
    )
    print(
        f"{len(rows)} archived targets passed, maximum absolute score error {maximum:.9g}"
    )


if __name__ == "__main__":
    main()
