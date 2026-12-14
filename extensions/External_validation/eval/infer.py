"""Frozen stroke inference. All voxel data and checkpoints stay outside the results."""

import csv
import json
import platform
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import torch
from scipy.ndimage import affine_transform
from scipy.special import expit

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
PRIVATE = ROOT / "private"
OUT = PRIVATE / "predictions"
GEO = HERE / "geometry"
sys.path[:0] = [str(GEO), str(ROOT)]
from fit import SlicePyramid, VolumeUNet, predict
from prepare import load_images, standardize, world_grid
from sample import MODELS, SEEDS, sample_fields, sha


def models():
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    receipts = json.loads((GEO / "training.json").read_text())
    weights = {}
    nets = {}
    for name in MODELS:
        nets[name] = []
        for seed in SEEDS:
            key = name + "-" + seed
            path = PRIVATE / "weights" / (key + ".pt")
            rec = receipts[key]
            if sha(path) != rec["weights"] or (rec["model"], str(rec["seed"])) != (name, seed):
                raise ValueError(key)
            for f in ("prepare.py", "fit.py"):
                if sha(GEO / f) != rec["code"][f]:
                    raise ValueError(f)
            net = VolumeUNet() if name[0] == "U" else SlicePyramid()
            net.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
            nets[name].append(net.cuda().eval())
            weights[key] = rec["weights"]
    receipt = dict(
        weights=weights,
        python=platform.python_version(),
        numpy=np.__version__,
        torch=torch.__version__,
        cuda=torch.version.cuda,
        gpu=torch.cuda.get_device_name(),
        code={
            p.name: sha(p)
            for p in (Path(__file__), GEO / "sample.py", GEO / "fit.py", GEO / "prepare.py")
        },
    )
    return nets, receipt


@torch.inference_mode()
def forward(nets, data):
    meta, native, world, ref = data
    result = {"ref": np.packbits(ref)}
    fields = {}
    for name in MODELS:
        x = native if name[1] == "N" else world
        if x.dtype != np.float16 or list(x.shape) != [2, *reversed(meta[name[1] + "shape"])]:
            raise ValueError(f"{name}: unexpected image cache")
        xx = torch.tensor(x, dtype=torch.float32, device="cuda")
        a, b = [
            predict(net, xx, name[0] == "U").cpu().numpy().T.astype(np.float64)
            for net in nets[name]
        ]
        logits = (a + b) / 2
        if not np.isfinite(logits).all() or list(logits.shape) != list(meta[name[1] + "shape"]):
            raise ValueError("Invalid logits")
        result[name + "_avg"] = np.packbits(logits >= 0)
        if name[1] == "W":
            fields[name] = (logits, (expit(a) + expit(b)) / 2)
    return meta, result, fields


def save(state):
    meta, result, fields = state
    case = meta["case"]
    for name, (logits, probs) in fields.items():
        samples = sample_fields(logits, probs, np.array(meta["N"]), np.array(meta["W"]))
        result.update({name + "_avg_" + k: v for k, v in samples.items()})
    path = OUT / (case + ".npz")
    tmp = OUT / (case + ".tmp.npz")
    np.savez_compressed(tmp, **result)
    tmp.replace(path)
    (OUT / (case + ".json")).write_text(json.dumps(dict(meta=meta, sha256=sha(path)), default=int))
    return case


def check(nets):
    old = ROOT.parent / "advance_20261212/private"
    case = "sub-strokecase0153"
    with ZipFile(old / "ISLES-2022.zip") as z:
        images, _ = load_images(z, case)
    aff, shape = images["msk"].affine, images["msk"].shape
    shape_w, w = world_grid(shape, aff)
    x = np.stack([standardize(images[k].get_fdata(dtype=np.float32)) for k in ("dwi", "adc")])
    y = np.stack(
        [
            affine_transform(
                a, np.linalg.solve(aff, w), output_shape=shape_w, order=1, mode="grid-constant"
            )
            for a in x
        ]
    )
    ref = images["msk"].get_fdata() > 0
    data = [np.ascontiguousarray(v.transpose(0, 3, 2, 1), dtype=np.float16) for v in (x, y)]
    state = forward(nets, (dict(Nshape=shape, Wshape=shape_w), *data, ref))
    with np.load(old / "testout" / (case + ".npz")) as orig:
        return {k: int(np.count_nonzero(np.unpackbits(v ^ orig[k]))) for k, v in state[1].items()}


def qc():
    with (ROOT / "soopdata/qc.csv").open(encoding="utf-8-sig", newline="") as h:
        rows = list(csv.DictReader(h))
    return [r["case"] for r in rows if r["eligible"] == "1"], len(rows)


def main():
    nets, receipt = models()
    if "--check" in sys.argv:
        receipt["isles_0153_voxel_differences"] = check(nets)
        (HERE / "results/replay.json").write_text(json.dumps(receipt, indent=2))
        print(receipt)
        return
    from soopdata.load import load_case

    receipt["code"]["load.py"] = sha(ROOT / "soopdata/load.py")
    receipt["selection"] = sha(ROOT / "soopdata/selection.csv")
    receipt["protocol"] = sha(HERE / "PROTOCOL.md")
    lock = HERE / "results/inference.json"
    if lock.exists() and json.loads(lock.read_text()) != receipt:
        raise ValueError("Inconsistent run provenance")
    lock.write_text(json.dumps(receipt, indent=2))
    OUT.mkdir(exist_ok=True, parents=True)
    done = set()
    pending = []
    start = time.monotonic()
    with ThreadPoolExecutor(2) as writers, ThreadPoolExecutor(1) as reader:
        while True:
            if not (ROOT / "soopdata/qc.csv").exists():
                time.sleep(5)
                continue
            cases, n = qc()
            if not done.issubset(cases):
                raise ValueError("Eligibility changed")
            todo = [s for s in cases if s not in done]
            if not todo:
                if n == 256:
                    break
                time.sleep(5)
                continue
            for i, s in enumerate(todo):
                if (OUT / (s + ".json")).exists():
                    if (
                        sha(OUT / (s + ".npz"))
                        != json.loads((OUT / (s + ".json")).read_text())["sha256"]
                    ):
                        raise ValueError(s)
                    done.add(s)
            todo = [s for s in todo if s not in done]
            if not todo:
                continue
            future = reader.submit(load_case, todo[0])
            for i, s in enumerate(todo):
                data = future.result()
                if data[0]["case"] != s:
                    raise ValueError(s)
                if i + 1 < len(todo):
                    future = reader.submit(load_case, todo[i + 1])
                if len(pending) >= 2:
                    pending.pop(0).result()
                pending.append(writers.submit(save, forward(nets, data)))
                done.add(s)
                print("Inferred", len(done), s, round(time.monotonic() - start, 1), flush=True)
        for f in pending:
            f.result()
    print("COMPLETE", len(done), flush=True)


if __name__ == "__main__":
    main()
