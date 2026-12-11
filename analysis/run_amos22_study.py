"""Run the frozen AMOS22 validation on gzq2 once the verified inputs arrive."""

import argparse
import csv
from datetime import datetime, timedelta, timezone
import fcntl
from hashlib import file_digest
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
from time import sleep
from zipfile import ZipFile


ANALYSIS = Path("analysis")
MANIFEST = Path("amos22_inputs.json")
LOCK = Path("amos22_lock.json")
PREDICTIONS = Path("predictions")
PREDICTION_MANIFEST = Path("amos22_predictions.json")
OUTPUTS = Path("outputs")
SCORING_SHARDS = 12
CHECKPOINTS = {
    "totalseg": ("Dataset297_TotalSegmentator_total_3mm_1559subj.zip",
                 "0baa2c8de2975600eb31801dd5c1825cd2b356f794498659cf3348714c073394"),
    "swin": ("swin-small.pt", "0119f85b3bf509d1333237fb1580d378d9dc429532d0c7432b31c173df7bb312"),
}


def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def read_json(path):
    return json.loads(path.read_bytes())


def save_json(path, data):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    temporary.replace(path)


def command_output(*args):
    return subprocess.check_output(args, text=True, encoding="utf-8").strip()


def files_to_freeze():
    return {
        "input_manifest_sha256": MANIFEST,
        "protocol_sha256": ANALYSIS / "external_protocol_amos22.md",
        "scorer_sha256": ANALYSIS / "amos22.py",
        "evaluator_sha256": ANALYSIS / "evaluate.py",
        "geometry_sha256": ANALYSIS / "geometry.py",
        "ultracortex_sha256": ANALYSIS / "ultracortex.py",
        "direct_verifier_sha256": ANALYSIS / "verify_amos22_direct.py",
        "direct_helpers_sha256": ANALYSIS / "verify_mindboggle_direct.py",
        "study_runner_sha256": Path(__file__),
        "source_dataset_json_sha256": Path("dataset.json"),
        "source_archive_index_sha256": Path("official_zip_index.json"),
        "verified_ct_membership_sha256": Path("verified_ct_cases.csv"),
        "protocol_freeze_sha256": Path("amos22_protocol_freeze.json"),
        **{
            f"{model}_{role}_sha256": path
            for model, (name, _) in CHECKPOINTS.items()
            for role, path in (
                ("checkpoint", Path("weights") / name),
                ("runner", ANALYSIS / f"run_amos_{model}.py"),
            )
        },
    }


def await_inputs():
    while not MANIFEST.is_file():
        pid = int(Path("stage_amos.pid").read_text(encoding="utf-8"))
        running = Path(f"/proc/{pid}/cmdline")
        if not running.is_file() or b"stage_amos_ranges.py" not in running.read_bytes():
            if MANIFEST.is_file():
                break
            raise RuntimeError("The official archive stage exited before creating its manifest.")
        sleep(60)


def verify_inputs():
    from amos22 import load_inputs

    cases = load_inputs(MANIFEST)
    with Path("verified_ct_cases.csv").open(encoding="utf-8", newline="") as stream:
        expected = {row["case"]: row["split"] for row in csv.DictReader(stream)}
    if {case: values["split"] for case, values in cases.items()} != expected:
        raise ValueError("Manifest membership differs from the scanner-verified cohort.")
    archived = {row["path"]: row for row in read_json(Path("official_zip_index.json"))}
    for values in cases.values():
        for role in ("image", "label"):
            row = values[role]
            entry = archived[row["path"]]
            if row["bytes"] != entry["size"] or row["zip_crc32"] != f"{entry['crc']:08x}":
                raise ValueError(f"Input receipt differs from the publisher's ZIP directory: {row['path']}.")
            path = Path("raw") / row["path"]
            if path.stat().st_size != row["bytes"] or digest(path) != row["sha256"]:
                raise ValueError(f"Official input verification failed for {path}.")
    return cases


def devices():
    rows = command_output(
        "nvidia-smi", "--query-gpu=uuid,name,memory.used,driver_version", "--format=csv,noheader,nounits"
    )
    result = {}
    for row in rows.splitlines():
        fields = [field.strip() for field in row.split(",")]
        if len(fields) == 4 and fields[0].startswith("GPU-") and fields[2].isdigit():
            uuid, name, memory, driver = fields
            result[uuid] = {"name": name, "memory_used_mib": int(memory), "driver": driver}
    return result


def available(devices_by_uuid):
    assigned = command_output("nvidia-smi", "--query-compute-apps=gpu_uuid", "--format=csv,noheader")
    return [uuid for uuid, device in devices_by_uuid.items()
            if "RTX 4090" in device["name"] and uuid not in assigned.splitlines()
            and device["memory_used_mib"] <= 128]


def record_runtime(existing):
    import monai
    import torch

    hardware = devices()
    if existing:
        assignments = [detail["uuid"] for detail in existing["workers"]]
    else:
        eligible = available(hardware)
        if len(eligible) < 2:
            raise RuntimeError("Two idle RTX 4090s are required for this launch on the shared server.")
        assignments = eligible[:5]
    workers = []
    midpoint = len(assignments) // 2
    for model, selected in zip(CHECKPOINTS, (assignments[:midpoint], assignments[midpoint:]), strict=True):
        for index, uuid in enumerate(selected):
            start = index * 300 // len(selected)
            stop = (index + 1) * 300 // len(selected)
            workers.append({"model": model, "start": start, "stop": stop, "uuid": uuid,
                            "name": hardware[uuid]["name"], "driver": hardware[uuid]["driver"]})
    return {
        "hostname": platform.node(),
        "machine": platform.machine(),
        "python": platform.python_version(),
        "pytorch": torch.__version__,
        "monai": monai.__version__,
        "cuda": torch.version.cuda,
        "packages": sorted(command_output(sys.executable, "-m", "pip", "freeze", "--all").splitlines()),
        "workers": workers,
    }


def weight_members(path):
    required = {"checkpoint_final.pth", "dataset.json", "plans.json"}
    with ZipFile(path) as archived:
        members = {Path(name).name: name for name in archived.namelist() if Path(name).name in required}
        if set(members) != required:
            raise ValueError("Expected TotalSegmentator inference files are absent.")
        hashes = {}
        for name, member in members.items():
            with archived.open(member) as stream:
                hashes[name] = file_digest(stream, "sha256").hexdigest()
        return hashes


def model_command(worker):
    model = worker["model"]
    runner = ANALYSIS / f"run_amos_{model}.py"
    return [
        sys.executable, str(runner), "--data-root", "raw", "--manifest", str(MANIFEST),
        "--weights", str(Path("weights") / CHECKPOINTS[model][0]), "--output",
        str(PREDICTIONS / model), "--lock", str(LOCK), "--resume",
        "--start", str(worker["start"]), "--stop", str(worker["stop"]),
    ]


def freeze_study(clock_offset_seconds):
    hashes = {key: digest(path) for key, path in files_to_freeze().items()}
    protocol_freeze = read_json(Path("amos22_protocol_freeze.json"))
    for actual, expected in (("protocol_sha256", "protocol_sha256"),
                             ("verified_ct_membership_sha256", "checked_cohort_membership_sha256")):
        if hashes[actual] != protocol_freeze[expected]:
            raise ValueError(f"{actual} differs from the before-outcome freeze.")
    for model, (_, expected) in CHECKPOINTS.items():
        if hashes[f"{model}_checkpoint_sha256"] != expected:
            raise ValueError(f"Official checkpoint checksum differs for {model}.")
    existing = read_json(LOCK) if LOCK.exists() else None
    runtime = record_runtime(existing.get("runtime") if existing else None)
    frozen = {
        **hashes,
        "environment_receipt_sha256": digest(Path("amos_env_freeze.txt")),
        "runtime": runtime,
        "clinical_provenance": "See the frozen protocol for the scope of checkpoint training overlap verification.",
        "inference_commands": [model_command(worker) for worker in runtime["workers"]],
        "scoring_shards": SCORING_SHARDS,
        "totalseg_stage_files": weight_members(Path("weights") / CHECKPOINTS["totalseg"][0]),
    }
    if existing:
        if any(existing.get(key) != value for key, value in frozen.items()):
            raise ValueError("The environment or executable inputs differ from the existing study lock.")
        return existing
    if PREDICTIONS.exists() and any(PREDICTIONS.glob("*/*.nii.gz")):
        raise RuntimeError("Found AMOS22 predictions that predate the study lock.")
    corrected_utc = datetime.now(timezone.utc) + timedelta(seconds=clock_offset_seconds)
    frozen["frozen_at_utc"] = corrected_utc.isoformat(timespec="seconds")
    frozen["clock_correction_seconds"] = clock_offset_seconds
    save_json(LOCK, frozen)
    print(f"Execution lock committed {frozen['frozen_at_utc']} (UTC clock calibrated from local controller)", flush=True)
    return frozen


def run_models(lock):
    processes = {}
    log_dir = Path("logs")
    log_dir.mkdir(exist_ok=True)
    workers = lock["runtime"]["workers"]
    idle = available(devices())
    if any(worker["uuid"] not in idle for worker in workers):
        raise RuntimeError("A frozen inference GPU is already in use.")
    try:
        for worker, command in zip(workers, lock["inference_commands"], strict=True):
            name = f"{worker['model']}-{worker['start']:03d}-{worker['stop']:03d}"
            environment = {**os.environ, "CUDA_VISIBLE_DEVICES": worker["uuid"],
                           "OMP_NUM_THREADS": "4", "OPENBLAS_NUM_THREADS": "1",
                           "MKL_NUM_THREADS": "1"}
            with (log_dir / f"{name}.log").open("ab") as log:
                processes[name] = subprocess.Popen(command, env=environment, stdout=log,
                                                   stderr=subprocess.STDOUT)
        results = {name: process.wait() for name, process in processes.items()}
        if any(results.values()):
            raise RuntimeError(f"Inference failed; inspect the per-model logs. Exit statuses: {results}.")
    finally:
        for process in processes.values():
            if process.poll() is None:
                process.terminate()


def seal_predictions(cases):
    lock_hash = digest(LOCK)
    rows = []
    for case, inputs in cases.items():
        expected = {"case": case, "input_sha256": inputs["image"]["sha256"],
                    "lock_sha256": lock_hash}
        for model in CHECKPOINTS:
            path = PREDICTIONS / model / f"{case}.nii.gz"
            receipt = read_json(path.with_name(f"{case}.json"))
            if any(receipt.get(field) != value for field, value in expected.items()):
                raise ValueError(f"Prediction provenance differs for {model} {case}.")
            checksum = digest(path)
            if receipt.get("mask_sha256") != checksum:
                raise ValueError(f"Prediction checksum differs for {model} {case}.")
            rows.append({"case": case, "model": model, "image_sha256": receipt["input_sha256"],
                         "lock_sha256": receipt["lock_sha256"], "sha256": checksum,
                         "bytes": path.stat().st_size, "path": path.relative_to(PREDICTIONS).as_posix()})
    save_json(PREDICTION_MANIFEST, rows)


def run_evaluation(lock):
    environment = {**os.environ, "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1",
                   "MKL_NUM_THREADS": "1"}
    analysis_args = [
        "--lock", str(LOCK), "--manifest", str(MANIFEST), "--inputs", "raw",
        "--predictions", str(PREDICTIONS), "--prediction-manifest", str(PREDICTION_MANIFEST),
        "--outputs", str(OUTPUTS), "--shard-count", str(lock["scoring_shards"]),
    ]
    with (Path("logs") / "scoring.log").open("ab") as log:
        evaluator = [sys.executable, str(ANALYSIS / "amos22.py")]
        shards = [subprocess.Popen(
            [*evaluator, "score", *analysis_args, "--shard-index", str(index)],
            env=environment, stdout=log, stderr=subprocess.STDOUT,
        ) for index in range(lock["scoring_shards"])]
        exits = [process.wait() for process in shards]
        if any(exits):
            raise RuntimeError(f"Scoring failed; inspect logs/scoring.log. Exit statuses: {exits}.")
        subprocess.run([*evaluator, "merge", *analysis_args], env=environment, check=True,
                       stdout=log, stderr=subprocess.STDOUT)
        subprocess.run([
            sys.executable, str(ANALYSIS / "verify_amos22_direct.py"), "--lock", str(LOCK),
            "--inputs", "raw", "--predictions", str(PREDICTIONS), "--outputs", str(OUTPUTS),
        ], env=environment, check=True, stdout=log, stderr=subprocess.STDOUT)
        subprocess.run([*evaluator, "summarize", *analysis_args], env=environment, check=True,
                       stdout=log, stderr=subprocess.STDOUT)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    args = parser.parse_args()
    if platform.node() != "gzq2":
        raise RuntimeError("Run from the AMOS22 project directory on gzq2.")
    with Path(".amos22_single_run").open("ab") as run_file:
        fcntl.flock(run_file.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        subprocess.run(("sha256sum", "-c", "amos22_code_reviewed.sha256"), check=True)
        await_inputs()
        subprocess.run(("sha256sum", "-c", "amos22_code_reviewed.sha256"), check=True)
        if not Path("amos_env_freeze.txt").is_file():
            raise RuntimeError("The AMOS22 runtime installation has no completion receipt.")
        subprocess.run((sys.executable, "-m", "pip", "check"), check=True)
        cases = verify_inputs()
        clock_offset = read_json(Path("amos22_protocol_freeze.json"))["gzq2_clock_offset_seconds"]
        lock = freeze_study(clock_offset)
        run_models(lock)
        seal_predictions(cases)
        print(f"Verified {len(cases)} paired case predictions in {PREDICTION_MANIFEST}.", flush=True)
        run_evaluation(lock)
        print("AMOS22 score merge, independent verification and aggregate reporting passed.", flush=True)


if __name__ == "__main__":
    main()
