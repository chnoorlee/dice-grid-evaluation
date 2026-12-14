"""Image-only preprocessing check with two frozen lesion ensembles. See PAIRED.md."""

import csv
import json
from pathlib import Path
import time
import numpy as np
import nibabel as nib
from nibabel.processing import conform, resample_from_to
from scipy import ndimage as ndi
import torch
from torch import nn
from infer import ROOT, PRIVATE, HERE, models, standardize, predict
from sample import sha
from soop_extra.load import native_inputs, HASHES

RES = HERE / "results"
SAVE = PRIVATE / "pairs"
BRAIN = PRIVATE / "synthstrip.1.pt"
BRAIN_SHA = "37417f802196186441aae3e7f385d94f8a98c64a88acaeaa2723af995c653e33"


class DistanceNet(nn.Module):
    """Inference layers keyed to the public FreeSurfer SynthStrip v1 state dictionary."""

    def __init__(self):
        super().__init__()
        self.encoder = nn.ModuleList()
        self.decoder = nn.ModuleList()
        self.remaining = nn.ModuleList()
        widths = [16, 32, 64, 64, 64, 64]
        cur = 1

        def block(out):
            nonlocal cur
            layer = nn.Module()
            layer.conv = nn.Conv3d(cur, out, 3, padding=1)
            cur = out
            return layer

        for out in widths:
            self.encoder.append(nn.ModuleList([block(out), block(out)]))
        for out, skip in zip([64, 64, 64, 64, 64, 32], reversed(widths)):
            self.decoder.append(nn.ModuleList([block(out), block(out)]))
            cur += skip
        self.remaining.extend([block(16), block(16), block(1)])

    def forward(self, x):
        def apply(x, blocks):
            for layer in blocks:
                x = nn.functional.leaky_relu_(layer.conv(x), negative_slope=0.2)
            return x

        history = []
        for blocks in self.encoder:
            h = apply(x, blocks)
            history.append(h)
            x = nn.functional.max_pool3d(h, 2)
        for blocks in self.decoder:
            y = apply(x, blocks)
            x = torch.cat(
                [nn.functional.interpolate(y, scale_factor=2, mode="nearest"), history.pop()], 1
            )
        return self.remaining[-1].conv(apply(x, self.remaining[:-1]))


def brain_model():
    if sha(BRAIN) != BRAIN_SHA:
        raise ValueError("SynthStrip file digest")
    model = DistanceNet()
    weights = torch.load(BRAIN, map_location="cpu", weights_only=True)
    model.load_state_dict(weights["model_state_dict"], strict=True)
    return model.eval().half().cuda()


@torch.inference_mode()
def strip(img, model):
    # Canonical XYZ is RAS. LIA orders these axes X,Z,Y.
    fov = (np.array(img.shape) * nib.affines.voxel_sizes(img.affine))[[0, 2, 1]]
    size = tuple(np.clip(64 * np.ceil(fov / 64), 192, 320).astype(int))
    con = conform(
        img,
        out_shape=size,
        voxel_size=(1.0, 1.0, 1.0),
        order=0,
        orientation="LIA",
        out_class=nib.Nifti1Image,
    )
    x = con.get_fdata(dtype=np.float32)
    x = x - x.min()
    scale = np.percentile(x, 99)
    if not np.isfinite(x).all() or scale <= 0:
        raise ValueError("Invalid TRACE")
    tensor = torch.tensor(np.clip(x / scale, 0, 1), dtype=torch.float16, device="cuda")
    y = model(tensor[None, None]).squeeze().float().cpu().numpy()
    if not np.isfinite(y).all():
        raise ValueError("Nonfinite distance")
    distance = resample_from_to(nib.Nifti1Image(y, con.affine), img, order=1, cval=100).get_fdata(
        dtype=np.float32
    )
    cc, n = ndi.label(distance < 1)
    if not n:
        raise ValueError("Empty brain mask")
    mask = ndi.binary_fill_holes(cc == 1 + np.argmax(np.bincount(cc.ravel())[1:]))
    return mask, size


def raw(case, role):
    path = PRIVATE / "soop_extra" / case / (role + ".nii.gz")
    if sha(path) != HASHES[case, role]:
        raise ValueError("Input digest")
    image = nib.as_closest_canonical(nib.squeeze_image(nib.load(path)))
    if len(image.shape) != 3:
        raise ValueError("Image shape")
    return image


@torch.inference_mode()
def lesion(nets, channels, n, w, wshape):
    arr = [
        ndi.affine_transform(
            x, np.linalg.solve(n, w), output_shape=wshape, order=1, mode="grid-constant"
        )
        for x in channels
    ]
    result = {}
    for name, x in [("UW", arr), ("PN", channels)]:
        x = np.ascontiguousarray(np.stack(x).transpose(0, 3, 2, 1), dtype=np.float16)
        xx = torch.tensor(x, device="cuda", dtype=torch.float32)
        a, b = [
            predict(net, xx, name == "UW").cpu().numpy().T.astype(np.float64) for net in nets[name]
        ]
        logits = (a + b) / 2
        if not np.isfinite(logits).all():
            raise ValueError("Nonfinite logits")
        result[name] = np.packbits(logits >= 0)
    return result


def run():
    SAVE.mkdir(exist_ok=True)
    nets, receipt = models()
    model = brain_model()
    for path in [
        BRAIN,
        Path(__file__),
        HERE / "PAIRED.md",
        ROOT / "soop_extra/load.py",
        ROOT / "soop_extra/selection.csv",
    ]:
        receipt["code"][path.name] = sha(path)
    lock = RES / "paired_inference.json"
    if lock.exists() and json.loads(lock.read_text()) != receipt:
        raise ValueError("Run provenance mismatch")
    lock.write_text(json.dumps(receipt, indent=2))
    done = {}
    while True:
        with (ROOT / "soop_extra/qc.csv").open(newline="") as f:
            qc = list(csv.DictReader(f))
        cases = [r["case"] for r in qc if r["eligible"] == "1"]
        if not set(done).issubset(cases):
            raise ValueError("Eligibility changed")
        for case in cases:
            if case in done:
                continue
            marker = SAVE / (case + ".json")
            path = SAVE / (case + ".npz")
            if not marker.exists():
                meta, channels, ref = native_inputs(case)
                trace = raw(case, "TRACE")
                adc = raw(case, "ADC")
                brain, size = strip(trace, model)
                images = [image.get_fdata(dtype=np.float32) for image in [trace, adc]]
                if not all(np.array_equal(standardize(x), c) for x, c in zip(images, channels)):
                    raise ValueError("Inconsistent image loader")
                stripped = [standardize(np.where(brain, x, 0)) for x in images]
                bundle = dict(brain=np.packbits(brain), ref=np.packbits(ref))
                for mode, inputs in [("raw", channels), ("brain", stripped)]:
                    out = lesion(
                        nets, inputs, np.array(meta["N"]), np.array(meta["W"]), meta["Wshape"]
                    )
                    bundle.update({mode + "_" + k: v for k, v in out.items()})
                np.savez_compressed(path, **bundle)
                tmp = marker.with_suffix(".tmp")
                tmp.write_text(
                    json.dumps(dict(meta=meta, conform=size, digest=sha(path)), default=int)
                )
                tmp.replace(marker)
            if sha(path) != json.loads(marker.read_text())["digest"]:
                raise ValueError(case)
            done[case] = sha(path)
            print(len(done), case, flush=True)
        if len(qc) == 96:
            break
        time.sleep(5)
    (RES / "paired_hashes.json").write_text(json.dumps(done, indent=2))
    print("COMPLETE", len(done))


if __name__ == "__main__":
    run()
