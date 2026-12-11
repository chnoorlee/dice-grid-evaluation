"""Independent floating-polyhedron estimates for all twelve oblique scores."""

import argparse
import csv
from pathlib import Path
from tempfile import TemporaryDirectory

import nibabel as nib
import numba
import numpy as np

from polyhedron import clipped_dice
from run_oblique import CASES, HERE, LEFT_CODES, MODELS, STRICT, check_values, read_inputs, write_csv


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", default=HERE.parents[1], type=Path)
    parser.add_argument("--out", default=HERE, type=Path)
    parser.add_argument("--threads", default=8, type=int)
    args = parser.parse_args()
    numba.set_num_threads(args.threads)
    with (args.out / "native_scores.csv").open() as stream:
        primary = {(r["case"], r["hemisphere"], r["model"]): r for r in csv.DictReader(stream)}
    results, margins = [], []
    with TemporaryDirectory() as tmp:
        stage = Path(tmp)
        read_inputs(args.project, stage)
        for case in CASES:
            paths = [f"Extra-18_volumes/{case}/labels.DKT31.manual.nii.gz",
                     *(f"{model}/{case}.nii.gz" for model in MODELS)]
            imgs = [nib.load(stage / f) for f in paths]
            values = [check_values(image) for image in imgs]
            for side, codes, label in (("left", LEFT_CODES, 3), ("right", [i+1000 for i in LEFT_CODES], 42)):
                ref = np.isin(values[0], codes)
                for model, data, img in zip(MODELS, values[1:], imgs[1:]):
                    pred = data == label
                    forward = clipped_dice(ref, imgs[0].affine, pred, img.affine)
                    reverse = clipped_dice(pred, img.affine, ref, imgs[0].affine)
                    row = primary[case, side, model]
                    for estimate in (forward, reverse):
                        if not float(row["lower"]) <= estimate <= float(row["upper"]):
                            raise ValueError(f"Numerical intersection outside bounded score: {row}, {estimate}")
                    results.append(dict(case=case, hemisphere=side, model=model, forward=forward,
                                        reverse=reverse, absolute_difference=abs(forward-reverse)))
                a, b = results[-2:]
                delta = a["forward"] - b["forward"]
                center = (float(primary[case, side, MODELS[0]]["reference_center_dice"])
                          - float(primary[case, side, MODELS[1]]["reference_center_dice"]))
                eligible = abs(delta) > STRICT and abs(center) > STRICT
                decision = "ineligible" if not eligible else "reversal" if delta*center < 0 else "same strict direction"
                margins.append(dict(case=case, hemisphere=side, geometric_margin=delta,
                                    reference_center_margin=center, decision=decision))
                print(case, side, margins[-1], flush=True)
    write_csv(args.out / "polyhedron_scores.csv", results)
    write_csv(args.out / "polyhedron_margins.csv", margins)


if __name__ == "__main__":
    main()
