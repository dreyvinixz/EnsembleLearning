"""Reconstruct paired diagnostic batches and measure gradients on immutable T01 states."""
from __future__ import annotations

import argparse
import hashlib
import io
import math
import multiprocessing as mp
import os
import resource
import subprocess
import sys
import tempfile
import threading
import time
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from ensemble_learning import HORIZONS
from ensemble_learning.contracts import validate_sequence_frame
from ensemble_learning.dame_target_tasks import resolve_target_runs
from ensemble_learning.feature_contract import contract_for_snapshot, explicit_feature_matrix
from ensemble_learning.gradient_diagnostics import diagnose_batch, state_digest
from ensemble_learning.neural_training import (
    _batch_order_contract,
    _fit_normalizer,
    _new_model,
    _paired_initialization,
    _seed,
    _training_validation_split,
    _transform_features,
    _WindowDataset,
    validate_checkpoint_preprocessor,
)
from ensemble_learning.sequences import CausalWindows, build_causal_windows
from ensemble_learning.tracking import walk_forward_folds
from scripts.run_dame_t01_robustness import (
    PROTOCOL,
    ROOT,
    admission,
    choose_budgets,
    lock,
    paired_folds,
    plan,
    read_json,
    save_new,
    sha,
    verify_run,
)

DESIGN = ROOT / "experiments/dame-t02-checkpoint-gradients.json"
TARGET_COLUMNS = [f"y_{h}m" for h in HORIZONS]
SOURCE_COLUMNS = ["instrument", "session_date", "decision_time", *TARGET_COLUMNS]
WORKER = {}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def prepare_roster(root, analysis):
    config = read_json(PROTOCOL)
    campaign = read_json(root / "campaign.json")
    roster = list(plan(config))
    require(not campaign["benchmark"] and roster == campaign["jobs"]
            and config == campaign["protocol"] and sha(PROTOCOL) == campaign["protocol_sha256"],
            "Expected the frozen full T01 roster")
    selected = read_json(root / "selection.json")
    source = read_json(analysis / "analysis-manifest.json")
    require(source["campaign_sha256"] == sha(root / "campaign.json")
            and source["selection_sha256"] == sha(root / "selection.json"),
            "T01 transfer analysis belongs to a different campaign")
    probes = {}
    units = []
    for job in roster:
        key = job["id"]
        probe = root / "probe" / key
        final = root / "final" / key
        cap = selected["budgets"][f'{job["seed"]}:{job["target_horizon"]}']["epochs"]
        require(selected["probe_integrity"][key] == sha(probe / "integrity.json")
                and source["final_integrity"][key] == sha(final / "integrity.json"),
                f"Unexpected T01 integrity manifest for {key}")
        probes[key] = verify_run(probe, config, job, probe=True,
                                 epochs=config["training"]["epochs"])
        final_manifest = verify_run(final, config, job, probe=False, epochs=cap)
        paired_folds([probes[key], final_manifest],
                     ("initial_weights_sha256", "fit_batch_order_sha256"),
                     config["anchors_by_fold"])
        hashes = read_json(final / "integrity.json")["files"]
        for fold in final_manifest["folds"]:
            prior = next(p for p in probes[key]["folds"] if p["fold"] == fold["fold"])
            require(fold["refit_epochs"] == fold["best_epoch"]
                    and fold["refit_initial_weights_sha256"] == fold["initial_weights_sha256"]
                    and fold["checkpoint_selection_horizon"] == job["target_horizon"]
                    and fold["resumed_inner_epochs"] == prior["epochs_run"]
                    and prior["epochs_run"] <= fold["epochs_run"] <= cap,
                    f"Invalid checkpoint history for {key}, {fold['fold']}")
            units.append((job, fold, cap, {name: hashes[f"checkpoints/{name}"]
                                          for name in fold["checkpoints"]}))
    require(selected["budgets"] == choose_budgets(config, roster, probes),
            "T01 budget differs from frozen selection")
    return config, units


def init_worker(snapshot, root, config, design, gpu):
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    frame = validate_sequence_frame(pd.read_csv(snapshot))
    require(frame.session_date.astype(str).between("2026-01-01", "2026-05-31").all(),
            "Diagnostic input must end in May 2026")
    device = torch.device("cuda")
    require(torch.cuda.is_available(), "GPU is required")
    torch.cuda.reset_peak_memory_stats(device)
    policy = config["training"]["label_availability_policy"]
    contract = contract_for_snapshot(snapshot, manifest=ROOT / "reports/win_f1_v2/manifest.json")
    WORKER.update(
        root=root, training=config["training"], snapshot_hash=config["snapshot_sha256"],
        design=design, columns=list(explicit_feature_matrix(frame, contract).columns),
        folds={f["fold"]: f["train"] for f in
               walk_forward_folds(frame, label_availability_policy=policy)},
        device=device, gpu=gpu,
    )


@lru_cache(maxsize=8)
def partition(fold, phase):
    t = WORKER["training"]
    context = WORKER["folds"][fold]
    if phase == "fit":
        context, _ = _training_validation_split(
            context, validation_fraction=t["validation_fraction"],
            label_availability_policy=t["label_availability_policy"],
        )
    columns = WORKER["columns"]
    normalizer = _fit_normalizer(context, columns)
    windows = build_causal_windows(context, feature_columns=columns,
                                   target_columns=TARGET_COLUMNS,
                                   window_minutes=t["window_minutes"],
                                   min_observed=t["min_observed"])
    seed = WORKER["design"]["batch_sampling_seed"] + int(fold[-2:]) * 2 + (phase == "refit")
    indices = sample_indices(len(windows.anchors), t["batch_size"],
                             WORKER["design"]["batches_per_state"], seed)
    selected = CausalWindows(windows.row_indices[indices], windows.anchors.iloc[indices],
                             windows.observed_candles[indices])
    data = _WindowDataset(selected, _transform_features(context, columns, normalizer),
                          TARGET_COLUMNS)
    batches = []
    for begin in range(0, len(indices), t["batch_size"]):
        end = begin + t["batch_size"]
        batch_id = diagnostic_hash(selected.anchors.iloc[begin:end],
                                   selected.row_indices[begin:end])
        batches.append((batch_id, data.feature_tensor[begin:end], data.target_tensor[begin:end]))
    weights = {}
    for h in HORIZONS:
        y = windows.anchors[f"y_{h}m"].to_numpy(dtype=np.int64)
        counts = np.bincount(y, minlength=2)
        require(len(counts) == 2 and counts.min() > 0, "Both class weights are required")
        weights[h] = torch.tensor(len(y) / (2.0 * counts), dtype=torch.float32,
                                  device=WORKER["device"])
    return normalizer, windows, batches, weights


def sample_indices(n, batch_size, n_batches, seed):
    require(n >= batch_size * n_batches, "Insufficient diagnostic anchors")
    return np.random.default_rng(seed).permutation(n)[:batch_size * n_batches]


def diagnostic_hash(anchors, windows):
    digest = hashlib.sha256(anchors[SOURCE_COLUMNS].to_csv(index=False).encode())
    digest.update(windows.tobytes())
    return digest.hexdigest()


def load_checkpoint(path, expected):
    data = path.read_bytes()
    require(hashlib.sha256(data).hexdigest() == expected, f"Checkpoint hash mismatch: {path}")
    return torch.load(io.BytesIO(data), weights_only=True, map_location="cpu")


def verify_state(payload, model, fold, job, normalizer, state, epoch):
    require("state_dict" in payload, "Missing checkpoint state")
    if state != "fit_last":
        require(payload["fold"] == fold and payload["seed"] == job["seed"]
                and payload["snapshot_sha256"] == WORKER["snapshot_hash"]
                and payload["selected_epoch_count"] == epoch
                and payload["strategy"] == job["strategy"] and payload["architecture"] == "gru"
                and payload["target_list"] == list(resolve_target_runs(
                    job["strategy"], job["target_horizon"], tuple(job["auxiliary_horizons"]))[0]),
                "Checkpoint metadata differs from T01 manifest")
        validate_checkpoint_preprocessor(payload, WORKER["columns"], normalizer)
    else:
        # T01 last checkpoint stores only epoch and weights. Provenance comes from the
        # verified final integrity manifest; preprocessing comes from the same fit.
        require(payload["epoch"] == epoch, "Last checkpoint epoch differs")
    model.load_state_dict(payload["state_dict"], strict=True)


def frozen_measurements(model, batches, weights, horizons, target, strategy):
    before = state_digest(model)
    device = next(model.parameters()).device
    measurements = []
    for batch_id, features, all_labels in batches:
        labels = all_labels[:, [HORIZONS.index(h) for h in horizons]]
        measurements.append((batch_id, *diagnose_batch(
            model, features.to(device), labels.to(device), weights, horizons, target, strategy,
        )))
    require(before == state_digest(model) and all(p.grad is None for p in model.parameters()),
            "Diagnostic modified model state or populated .grad")
    return before, measurements


def measure_unit(unit):
    started = time.perf_counter()
    job, record, cap, hashes = unit
    fold, seed, target = record["fold"], job["seed"], job["target_horizon"]
    strategy = job["strategy"]
    horizons = list(resolve_target_runs(strategy, target, tuple(job["auxiliary_horizons"]))[0])
    training = WORKER["training"]
    columns = WORKER["columns"]
    batch_size = training["batch_size"]
    device = WORKER["device"]
    expected = {"fit": record["n_fit_anchors"], "refit": record["refit_fit_anchors"]}
    best, last, refit, refit_last = record["checkpoints"]
    checkpoints = WORKER["root"] / "final" / job["id"] / "checkpoints"
    states = {
        "fit_initial": ("fit", None, 0),
        "fit_selected": ("fit", best, record["best_epoch"]),
        "fit_last": ("fit", last, record["epochs_run"]),
        "refit_initial": ("refit", None, 0),
        "refit_final": ("refit", refit, record["refit_epochs"]),
    }
    task_rows, pair_rows, batch_rows, state_rows = [], [], [], []
    for state in WORKER["design"]["states"]:
        phase, file, epoch = states[state]
        normalizer, windows, batches, weights = partition(fold, phase)
        n = len(windows.anchors)
        require(n == expected[phase] and _batch_order_contract(
            windows, seed=seed, batch_size=batch_size, target_horizon=target
        ) == record[f"{phase}_batch_order_sha256"], f"T01 partition mismatch for {job['id']}/{fold}")
        _seed(seed)
        model = _new_model("gru", strategy, input_size=len(columns)+1,
                           hidden_size=training["hidden_size"], window_minutes=training["window_minutes"])
        initial = _paired_initialization(model, strategy, target, seed)
        initial_key = "initial_weights_sha256" if phase == "fit" else "refit_initial_weights_sha256"
        require(initial == record[initial_key], f"Initialization mismatch for {job['id']}/{fold}")
        if file:
            payload = load_checkpoint(checkpoints / file, hashes[file])
            verify_state(payload, model, fold, job, normalizer, state, epoch)
            if state == "refit_final":
                other = load_checkpoint(checkpoints / refit_last, hashes[refit_last])
                require(other["epoch"] == epoch and
                        other["state_dict"].keys() == payload["state_dict"].keys() and all(
                    torch.equal(t, other["state_dict"][k]) for k, t in payload["state_dict"].items()
                ), "Refit checkpoints differ")
        model.to(device)
        # cuDNN GRU backward requires train mode; this architecture has no dropout or BN.
        model.train()
        digest, values = frozen_measurements(model, batches, weights, horizons, target, strategy)
        meta = {"job": job["id"], "seed": seed, "fold": fold, "target": target,
                "auxiliaries": "+".join(f"b{h}" for h in job["auxiliary_horizons"]),
                "phase": phase, "state": state, "epoch": epoch,
                "updates_within_phase": epoch * math.ceil(n / batch_size), "cap": cap}
        state_rows.append(meta | {"state_sha256": digest,
                                  "source_checkpoint_sha256": hashes[file] if file else None,
                                  "initial_encoder_head_sha256": initial, "parameter_updates": 0})
        for i, (batch_id, tasks, pairs, aggregate) in enumerate(values):
            key = meta | {"batch": i, "batch_sha256": batch_id}
            task_rows.extend(key | row for row in tasks)
            pair_rows.extend(key | row for row in pairs)
            batch_rows.append(key | aggregate)
    resources = {"job": job["id"], "fold": fold, "worker_pid": os.getpid(),
                 "seconds": time.perf_counter()-started,
                 "cuda_peak_allocated_mib": torch.cuda.max_memory_allocated(device) / 2**20,
                 "cuda_peak_reserved_mib": torch.cuda.max_memory_reserved(device) / 2**20,
                 "rss_peak_mib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024}
    return task_rows, pair_rows, batch_rows, state_rows, [resources]


def telemetry(gpu, stop, rows, interval):
    started = time.perf_counter()
    query = ["nvidia-smi", "-i", gpu, "--query-gpu=utilization.gpu,memory.used,power.draw",
             "--format=csv,noheader,nounits"]
    while not stop.is_set():
        try:
            sample = subprocess.check_output(query, text=True, timeout=4).strip().split(",")
            gpu_pct, memory, watts = (float(s) for s in sample)
            rows.append({"seconds": time.perf_counter()-started, "gpu_percent": gpu_pct,
                         "device_vram_mib": memory, "watts": watts})
        except (OSError, ValueError, subprocess.SubprocessError):
            rows.append({"seconds": time.perf_counter()-started, "sample_error": True})
        stop.wait(interval)


def collect(units, args, config, design, jobs, gpu):
    os.environ.update(CUDA_VISIBLE_DEVICES=gpu, CUBLAS_WORKSPACE_CONFIG=":4096:8",
                      OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
    stop = threading.Event()
    samples = []
    monitor = threading.Thread(target=telemetry, args=(gpu, stop, samples, design["gpu_poll_seconds"]))
    started = time.perf_counter()
    monitor.start()
    try:
        with ProcessPoolExecutor(
            max_workers=jobs, mp_context=mp.get_context("spawn"), initializer=init_worker,
            initargs=(args.snapshot, args.campaign, config, design, gpu),
        ) as pool:
            tables = [pd.DataFrame([row for part in table for row in part])
                      for table in zip(*pool.map(measure_unit, units), strict=True)]
    finally:
        stop.set()
        monitor.join()
    seconds = time.perf_counter()-started
    tasks, pairs, batches, states, resources = tables
    expected = len(units)*len(design["states"])*design["batches_per_state"]
    require(len(batches) == expected and batches.groupby(
        ["fold", "phase", "batch"]).batch_sha256.nunique().eq(1).all(),
        "Diagnostic batch mismatch or omissions")
    require(len(states) == len(units)*len(design["states"]) and states.parameter_updates.eq(0).all(),
            "Missing immutability attestations")
    gpu_samples = pd.DataFrame(samples)
    require({"gpu_percent", "device_vram_mib", "watts"} <= set(gpu_samples), "GPU telemetry unavailable")
    summary = {
        "jobs": jobs, "wall_seconds": seconds, "units": len(units), "state_batches": expected,
        "state_batches_per_second": expected/seconds, "gpu_samples": int(gpu_samples.gpu_percent.count()),
        "gpu_percent_mean": float(gpu_samples.gpu_percent.mean()),
        "gpu_percent_max": float(gpu_samples.gpu_percent.max()),
        "device_vram_mib_max": float(gpu_samples.device_vram_mib.max()),
        "gpu_watts_mean": float(gpu_samples.watts.mean()),
        "worker_rss_mib_max": float(resources.rss_peak_mib.max()),
        "worker_cuda_allocated_mib_max": float(resources.cuda_peak_allocated_mib.max()),
        "worker_cuda_reserved_mib_max": float(resources.cuda_peak_reserved_mib.max()),
    }
    return {"tasks": tasks, "pairs": pairs, "batches": batches, "states": states,
            "resources": resources, "telemetry": gpu_samples}, summary


def assert_equivalent(reference, candidate):
    for key in ("tasks", "pairs", "batches", "states"):
        # Same FP32 kernels/device and deterministic pairing. Bound floating point drift
        # at about one unit roundoff relative, allowing only negligible near-zero error.
        pd.testing.assert_frame_equal(reference[key], candidate[key], check_exact=False,
                                      rtol=1e-7, atol=1e-10)


def run(args):
    config, units = prepare_roster(args.campaign, args.analysis)
    require(sha(args.snapshot) == config["snapshot_sha256"], "Unexpected T01 snapshot hash")
    design = read_json(DESIGN)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.mkdir()
    try:
        with tempfile.TemporaryDirectory(dir=args.output.parent) as tmp:
            staged = Path(tmp) / "collection"
            staged.mkdir()
            if args.benchmark:
                small = design["benchmark"]
                units = [u for u in units if u[0]["seed"] == small["seed"] and
                         u[0]["target_horizon"] == small["target"] and u[1]["fold"] in small["folds"]]
                worker_counts = small["jobs"]
            else:
                worker_counts = [args.jobs]
            gpu = admission(args.gpu, max(worker_counts), 1536, 3072)
            comparisons = []
            first = None
            manifest_inputs = {
                "protocol_sha256": sha(DESIGN), "t01_protocol_sha256": sha(PROTOCOL),
                "source_campaign_sha256": sha(args.campaign / "campaign.json"),
                "source_selection_sha256": sha(args.campaign / "selection.json"),
                "source_analysis_sha256": sha(args.analysis / "analysis-manifest.json"),
                "source_transfer_sha256": sha(args.analysis / "paired-by-seed-and-period.csv"),
                "windows": "existing T01 training partitions, no external evaluation",
                "source_snapshot_sha256": config["snapshot_sha256"],
                "device_uuid": gpu, "torch": torch.__version__, "cuda": torch.version.cuda,
                "numpy": np.__version__, "pandas": pd.__version__, "python": sys.version,
                "code_sha256": {str(p.relative_to(ROOT)): sha(p) for p in (
                    Path(__file__).resolve(), ROOT / "src/ensemble_learning/gradient_diagnostics.py",
                    ROOT / "src/ensemble_learning/neural_training.py",
                )},
            }
            with lock(Path("/tmp") / f"dame-t01-{gpu}.lock"):
                for jobs in worker_counts:
                    data, summary = collect(units, args, config, design, jobs, gpu)
                    print(summary, flush=True)
                    if first is None:
                        first = data
                    else:
                        assert_equivalent(first, data)
                    for name, frame in data.items():
                        stem = f"{name}-j{jobs}" if args.benchmark else name
                        frame.to_csv(staged / f"{stem}.csv", index=False)
                    comparisons.append(summary)
            pd.DataFrame(comparisons).to_csv(staged / "compute.csv", index=False)
            save_new(staged / "manifest.json", manifest_inputs | {
                "design": design, "benchmark": args.benchmark,
                "recommended_jobs": min(comparisons, key=lambda s: s["wall_seconds"])["jobs"],
                "measurements": comparisons, "parameter_updates": 0,
                "files": {p.name: sha(p) for p in sorted(staged.iterdir())},
            })
            os.replace(staged, args.output)
    except BaseException:
        args.output.rmdir()
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("campaign", type=Path)
    parser.add_argument("analysis", type=Path)
    parser.add_argument("snapshot", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--jobs", type=int, default=1, choices=(1, 2, 3))
    parser.add_argument("--gpu", default="0")
    parser.add_argument("--benchmark", action="store_true")
    run(parser.parse_args())


if __name__ == "__main__":
    main()
