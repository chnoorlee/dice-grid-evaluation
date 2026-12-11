"""Replay Task04 models and compare three evaluators on matched grids."""

import argparse
import csv
import gzip
import hashlib
import itertools
import json
import sys
import tarfile
from contextlib import ExitStack
from pathlib import Path

import numpy as np
import torch
from scipy.ndimage import map_coordinates

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
PREVIOUS = ROOT / "revision_20261208"
sys.path.insert(0, str(PREVIOUS / "code"))
from inputs import data, ids, models, volume
from train import Net, dataset, fmt


METHODS = ("native", "nearest", "probability", "logit")
PHASES = tuple(itertools.product((1, 3, 5, 7), repeat=3))
SPACINGS = ((2, 2, 2), (2, 2, 4))


def check_lock():
    for path, expected in json.loads((HERE / "LOCK.json").read_text())["sha256"].items():
        actual = hashlib.sha256((ROOT / path).read_bytes()).hexdigest()
        if actual != expected:
            raise ValueError(f"Locked input changed: {path}")


def fine_centers(shape, spacing):
    """Sorted union of phase centers within each source axis, in edge coordinates."""
    return [np.arange(step / 8, n, step / 4) for n, step in zip(shape, spacing)]


def trilinear_classes(fields, centers):
    """Interpolate model x channel x spatial in float64 and then discretize."""
    result = fields.double()
    for axis, edge_coordinates in enumerate(centers, start=2):
        index = torch.as_tensor(edge_coordinates - 0.5, device=fields.device)
        index = index.clamp(0, fields.shape[axis] - 1)
        lower = index.floor().long()
        upper = index.ceil().long()
        dims = [1] * result.ndim
        dims[axis] = -1
        result = torch.lerp(result.index_select(axis, lower), result.index_select(axis, upper),
                            (index - lower).reshape(dims))
    return result.argmax(1).cpu().numpy().astype(np.uint8)


def crosscheck(fields, centers, observed):
    """Independent direct interpolation and argmax at every first-volume center."""
    positions = np.meshgrid(*(axis - 0.5 for axis in centers), indexing="ij")
    for idx, channels in enumerate(fields.cpu().numpy()):
        sampled = np.stack([map_coordinates(channel.astype(np.float64), positions, order=1,
                                            mode="nearest", prefilter=False) for channel in channels])
        if not np.array_equal(observed[idx], sampled.argmax(0)):
            raise ValueError("Independent trilinear label check failed")


def dice(labels, candidates, reference):
    scores = []
    for label in labels:
        truth, masks = reference == label, candidates == label
        denom = truth.sum() + masks.sum(axis=(-3, -2, -1))
        numer = 2 * (truth & masks).sum(axis=(-3, -2, -1))
        scores.append(np.divide(numer, denom, where=denom != 0, out=np.ones_like(numer, dtype=float)))
    return scores


def score_volume(case, reference, logits, writer, verify_linear):
    native = logits.argmax(1).cpu().numpy()
    native_scores = dice((1, 2), native, reference)
    probabilities = logits.softmax(1)
    checks = 0
    for spacing in SPACINGS:
        centers = fine_centers(reference.shape, spacing)
        select = np.ix_(*(axis.astype(int) for axis in centers))
        truth = reference[select]
        nearest = native[(slice(None), *select)]
        linear_prob = trilinear_classes(probabilities, centers)
        linear_logit = trilinear_classes(logits, centers)
        if verify_linear:
            crosscheck(probabilities, centers, linear_prob)
            crosscheck(logits, centers, linear_logit)
            checks += linear_prob.size + linear_logit.size
        all_methods = np.stack((nearest, linear_prob, linear_logit))
        for phase in PHASES:
            # The original target center is at (phase/8 + 1/2) * spacing mod spacing.
            pick = tuple(slice(((f + 4) % 8 - 1) // 2, None, 4) for f in phase)
            values = dice((1, 2), all_methods[(..., *pick)], truth[pick])
            for label, sampled in enumerate(values, start=1):
                writer.writerow([case, label, "x".join(map(str, spacing)), "".join(map(str, phase)),
                                 *native_scores[label - 1], *sampled.ravel()])
    return checks


def run(output):
    check_lock()
    if len(ids[160:]) != 100 or len(set(ids)) != 260:
        raise ValueError("Unexpected evaluation split")
    images, _, crops = dataset()
    nets = []
    for name in models:
        net = Net(name).to("cuda", memory_format=fmt)
        state = torch.load(PREVIOUS / "models" / f"{name}.pt", map_location="cuda", weights_only=True)
        net.load_state_dict(state)
        nets.append(net.eval())

    output.mkdir(parents=True, exist_ok=True)
    destination = output / "scores.csv.gz"
    temporary = destination.with_suffix(".partial.gz")
    masks_checked, independent_labels = 0, 0
    with ExitStack() as stack, torch.inference_mode():
        archive = stack.enter_context(tarfile.open(data / "Task04_Hippocampus.tar"))
        masks = [stack.enter_context(np.load(PREVIOUS / "predictions" / f"{k}.npz")) for k in models]
        stream = stack.enter_context(gzip.open(temporary, "wt", newline="", encoding="utf-8"))
        writer = csv.writer(stream)
        writer.writerow(["case", "label", "family", "phase", *[f"{m}_{k}" for m in METHODS for k in models]])
        for start in range(160, 260, 4):
            batch = torch.stack([net(images[start:start + 4]) for net in nets])
            if not batch.isfinite().all():
                raise ValueError(f"Nonfinite outputs at volume offset {start}")
            for offset in range(4):
                index = start + offset
                case = ids[index]
                logits = batch[(slice(None), offset, slice(None), *crops[index])].contiguous()
                predicted = logits.argmax(1).cpu().numpy()
                if not all(np.array_equal(pred, archive_mask[case]) for pred, archive_mask in zip(predicted, masks)):
                    raise ValueError(f"Saved argmax disagrees with network at {case}")
                masks_checked += len(models)
                reference = np.asarray(volume(archive, case, True).dataobj, dtype=np.uint8)
                independent_labels += score_volume(case, reference, logits, writer, index == 160)
            if (start + 4 - 160) % 20 == 0:
                print(f"Evaluated {start + 4 - 160} volumes", flush=True)
    temporary.replace(destination)
    return {"saved_masks_matched": masks_checked, "independent_interpolated_class_checks": independent_labels,
            "device": torch.cuda.get_device_name(), "torch": str(torch.__version__), "cuda": torch.version.cuda}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=HERE / "results")
    folder = parser.parse_args().out
    audit = run(folder)
    (folder / "replay_checks.json").write_text(json.dumps(audit, indent=2) + "\n")
    print(audit, flush=True)
