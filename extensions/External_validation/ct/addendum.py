"""Separate exploratory audit motivated by the AMOS22 adrenal misses."""
import json
from pathlib import Path

import numpy as np

from audit import RESULTS, digest, json_text, require
from summarize import STRUCTURES, bootstrap, divide, interval, load_table, state


def secondary(path, amos):
    data, splits, _ = load_table(path, amos)
    weights = bootstrap(splits)
    p = data[:, :, 0] - data[:, :, 1]
    c = data[:, :, 2] - data[:, :, 3]
    valid = np.isfinite(c)
    adrenal = np.array([k in {"right adrenal gland", "left adrenal gland"} for k in STRUCTURES])
    chosen = valid & ((np.abs(c) <= .02) | adrenal)
    hybrid = np.where(chosen, p, c)
    reverse = state(p) * state(c) < 0
    conflict = state(p) != state(c)
    residual = state(hybrid) != state(p)
    require(np.array_equal(residual, conflict & ~chosen), "Unexpected state comparison")

    def ratio(numerator, denominator):
        return interval(divide(weights @ numerator.sum(1), weights @ denominator.sum(1)))

    return dict(source_sha256=digest(path), comparisons=int(valid.sum()), scans=len(p),
                recomputed=int(chosen.sum()), scans_touched=int(chosen.any(1).sum()),
                captured_reversals=int((reverse & chosen).sum()), missed_reversals=int((reverse & ~chosen).sum()),
                residual_disagreements=int(residual.sum()), residual_scans=int(residual.any(1).sum()),
                recomputed_fraction=ratio(chosen, valid), reversal_capture=ratio(chosen & reverse, reverse),
                scan_fraction=interval((weights @ chosen.any(1)) / weights.shape[1]),
                disagreement_capture=ratio(chosen & conflict, conflict), residual_fraction=ratio(residual, valid))


if __name__ == "__main__":
    lock = json.loads(Path("POLICY_ADDENDUM.lock.json").read_text())
    require(digest(Path("POLICY_ADDENDUM.md")) == lock["plan_sha256"], "Addendum changed")
    require(digest(Path("PROTOCOL.md")) == lock["original_protocol_sha256"], "Original protocol changed")
    result = dict(lock=lock, source_sha256=digest(Path(__file__)),
                  amos_development=secondary(Path("original/amos22_scores.csv"), True),
                  flare_exploratory=secondary(RESULTS / "scores.csv", False))
    (RESULTS / "policy_addendum.json").write_text(json_text(result))
    print(json_text(result))
