"""Verify release files and recompute manuscript checks using only the standard library."""
import csv
import hashlib
from pathlib import Path

ROOT = Path(__file__).resolve().parent
ROUND2 = ROOT / "revision_round2_20261209"
THRESHOLD = 0.005000001


def rows(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def reversed_margin(native, sampled):
    return min(abs(native), abs(sampled)) > THRESHOLD and native * sampled < 0


def main():
    manifest = (ROOT / "SHA256SUMS.txt").read_text(encoding="utf-8").splitlines()
    for line in manifest:
        expected, filename = line.split("  ", 1)
        require(digest(ROOT / filename) == expected, f"Checksum mismatch in {filename}")
    for slug, document in (("protocol", "PROTOCOL"), ("secondary_endpoint", "SECONDARY_ENDPOINT")):
        expected = (ROUND2 / "amos" / (slug + ".sha256")).read_text().strip()
        require(digest(ROUND2 / "amos" / (document + ".md")) == expected, document)
    targets = rows(ROUND2 / "amos/results/paired_targets.csv")
    require(len({(r["case"], r["organ"]) for r in targets}) == len(targets) == 9, "Replay targets")
    counts = [sum(reversed_margin(float(r["native"]), float(r[rule])) for r in targets)
              for rule in ("nearest", "probability", "logit")]
    require(counts == [9, 5, 7], "Replay reversal counts")

    scores = rows(ROOT / "outputs/amos22_run/amos22_scores.csv")
    require(len({r["case"] for r in scores}) == 300, "AMOS22 case count")
    poly = ROOT / "revision_20261209/oblique"
    margins = rows(poly / "polyhedron_margins.csv")
    require(len(margins) == 6 and sum(reversed_margin(float(r["geometric_margin"]),
                float(r["reference_center_margin"])) for r in margins) == 5, "Oblique reversals")
    key = lambda r: (r["case"], r["hemisphere"], r["model"])
    exact = {key(r): float(r["forward"]) for r in rows(poly / "polyhedron_scores.csv")}
    midpoint = {key(r): float(r["midpoint_16_dice"]) for r in rows(ROUND2 / "independent/scores.csv")}
    require(exact.keys() == midpoint.keys() and len(exact) == 12, "Oblique score identities")
    error = max(abs(midpoint[k] - score) for k, score in exact.items())
    require(error <= 0.00012, "Independent midpoint integration")
    copies = [r for r in rows(ROUND2 / "oblique/self_sampling_control.csv") if r["model"] == "fastsurfer-vinn"]
    require(len(copies) == 6 and all(float(r["control_center_dice"]) == 1 for r in copies), "Self-copy centers")
    physical = [float(r["control_geometric_dice_clip"]) for r in copies]
    require(round(min(physical), 3) == 0.881 and round(max(physical), 3) == 0.883, "Self-copy geometry")
    print(f"{len(manifest)} file digests verified. AMOS22: 300 cases, replay reversals {counts} of 9.")
    print(f"Oblique: 5/6 reversals, max midpoint error {error:.8f}.")
    print(f"FastSurfer self-copy: center 1.000, physical {min(physical):.3f} to {max(physical):.3f}.")


if __name__ == "__main__":
    main()
