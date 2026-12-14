"""Repeat the original ISLES forward pass locally to bound numerical drift."""

from zipfile import ZipFile

import numpy as np
from scipy.ndimage import affine_transform

from audit import RES, OLD, old_cases, evaluate, write
from infer import load_images, standardize, world_grid, models, forward
from sample import sample_fields


def run():
    nets, _ = models()
    rows = []
    with ZipFile(OLD / "private/ISLES-2022.zip") as z:
        for meta, path in old_cases():
            case = meta["case"]
            images, audit = load_images(z, case)
            if any(rec["sha256"] != meta["inputs"][k]["sha256"] for k, rec in audit.items()):
                raise ValueError(case)
            aff, shape = images["msk"].affine, images["msk"].shape
            shape_w, w = world_grid(shape, aff)
            if not np.array_equal(meta["N"], aff) or not np.array_equal(meta["W"], w):
                raise ValueError(case)
            x = np.stack(
                [standardize(images[k].get_fdata(dtype=np.float32)) for k in ("dwi", "adc")]
            )
            y = np.stack(
                [
                    affine_transform(
                        a,
                        np.linalg.solve(aff, w),
                        output_shape=shape_w,
                        order=1,
                        mode="grid-constant",
                    )
                    for a in x
                ]
            )
            ref = images["msk"].get_fdata() > 0
            data = [np.ascontiguousarray(v.transpose(0, 3, 2, 1), dtype=np.float16) for v in (x, y)]
            _, bundle, fields = forward(nets, (meta, *data, ref))
            with np.load(path) as orig:
                diffs = {
                    k: int(np.count_nonzero(np.unpackbits(v ^ orig[k]))) for k, v in bundle.items()
                }
            if diffs["ref"]:
                raise ValueError("Annotation mismatch")
            for name, (logits, probs) in fields.items():
                bundle.update(
                    {name + "_avg_" + k: v for k, v in sample_fields(logits, probs, aff, w).items()}
                )
            for row in evaluate(meta, bundle):
                rows.append(dict(row, changed_voxels=diffs[row["model"] + "_avg"]))
            print(case, len(rows), flush=True)
    write(RES / "device.csv", rows)


if __name__ == "__main__":
    run()
