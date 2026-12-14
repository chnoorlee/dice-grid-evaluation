"""Secondary descriptive checks on the frozen sample. No changes to eligibility."""

from collections import Counter
import csv
from hashlib import sha256
from io import StringIO
import json

import nibabel as nib
import numpy as np

from load import HERE, ROOT, ROLES, HASHES, prep


def inspect(row, original):
    case = row["case"]
    images = {}
    for role in ROLES:
        file = ROOT / case / f"{role}.nii.gz"
        if sha256(file.read_bytes()).hexdigest() != HASHES[case, role]:
            raise ValueError(f"Source changed for {case} {role}")
        images[role] = nib.squeeze_image(nib.load(file))
    mask = images["mask"]
    if any(img.shape != mask.shape for img in images.values()):
        raise ValueError("Inspect raw-axis geometry manually")
    result = dict(rank=row["rank"], case=case)
    for field in ("qform", "sform"):
        matrices = {}
        for k, img in images.items():
            affine, code = getattr(img, "get_" + field)(coded=True)
            if affine is None:
                raise ValueError("Missing header transform")
            matrices[k] = affine
            result[f"{k}_{field}_code"] = int(code)
        result[f"{field}_to_mask_mm"] = max(
            prep.corner_error(m, matrices["mask"], mask.shape) for m in matrices.values()
        )
    within = max(
        prep.corner_error(i.get_qform(), i.get_sform(), mask.shape) for i in images.values()
    )
    if abs(within - max(v["q_s_mm"] for v in original["inputs"].values())) > 1e-7:
        raise ValueError("Header disagreement differs from original audit")
    result["within_max_mm"] = within
    result["within_above_005mm"] = int(within > 0.005)
    result["through_plane_mm"] = float(np.linalg.norm(np.asarray(original["N"])[:3, 2]))
    values = np.unique(mask.get_fdata(dtype=np.float32))
    result["mask_values"] = "|".join(format(v, "g") for v in values)
    return result


def main():
    with (HERE / "qc.csv").open(newline="") as stream:
        selected = [r for r in csv.DictReader(stream) if r["eligible"] == "1"]
    originals = {r["case"]: r for r in json.loads((HERE / "input_audit.json").read_text())}
    rows = [inspect(r, originals[r["case"]]) for r in selected]
    report = dict(
        eligible=len(rows),
        qform_to_mask_max_mm=max(r["qform_to_mask_mm"] for r in rows),
        sform_to_mask_max_mm=max(r["sform_to_mask_mm"] for r in rows),
        within_above_005mm=sum(r["within_above_005mm"] for r in rows),
        within_above_1mm=sum(r["within_max_mm"] > 1 for r in rows),
        code_pairs_trace_adc_mask=Counter(
            "|".join(f"{r[k+'_qform_code']}/{r[k+'_sform_code']}" for k in ROLES) for r in rows
        ),
        spacing_rounded_mm=Counter(round(r["through_plane_mm"]) for r in rows),
        mask_levels=Counter(r["mask_values"] for r in rows),
    )
    stream = StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=rows[0], lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    (HERE / "headers.csv").write_bytes(stream.getvalue().encode("ascii"))
    (HERE / "headers_summary.json").write_text(json.dumps(report, indent=2, allow_nan=False))
    print(report)


if __name__ == "__main__":
    main()
