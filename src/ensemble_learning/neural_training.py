"""Tracked causal PyTorch training for independent and multiscale B0 tasks."""
from __future__ import annotations

import hashlib
import importlib.metadata
import json
import os
import platform
import random
import shutil
import subprocess
import time
import uuid
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset

from ensemble_learning import HORIZONS
from ensemble_learning.contracts import (
    validate_sequence_frame,
)
from ensemble_learning.dame_target_tasks import resolve_target_runs, selection_loss
from ensemble_learning.feature_contract import contract_for_snapshot, explicit_feature_matrix
from ensemble_learning.sequence_models import (
    NEURAL_ARCHITECTURES,
    IndependentSequenceClassifier,
    MultiTaskSequenceClassifier,
)
from ensemble_learning.sequences import CausalWindows, build_causal_windows, summarize_eligibility
from ensemble_learning.tracking import (
    _session_bootstrap_ci,
    classification_metrics,
    walk_forward_folds,
)
from ensemble_learning.validation import (
    LABEL_AVAILABILITY_POLICIES,
    unavailable_label_mask,
    validate_label_availability,
)

STRATEGIES = ("independent", "mtl")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(True, warn_only=True)
    if hasattr(torch.backends, "cudnn"):
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def _training_validation_split(
    training_context: pd.DataFrame,
    *,
    validation_fraction: float,
    label_availability_policy: str = "snapshot",
) -> tuple[pd.DataFrame, pd.DataFrame]:
    sessions = sorted(training_context.session_date.astype(str).unique())
    if len(sessions) < 2 or not 0 < validation_fraction < 1:
        raise ValueError("Internal early-stopping split needs >=2 sessions and a fraction in (0,1)")
    validation_count = max(1, int(np.ceil(len(sessions) * validation_fraction)))
    fit_sessions, validation_sessions = sessions[:-validation_count], sessions[-validation_count:]
    fit = training_context.loc[training_context.session_date.astype(str).isin(fit_sessions)].copy()
    validation = training_context.loc[
        training_context.session_date.astype(str).isin(validation_sessions)
    ].copy()
    first_validation_decision = validation.decision_time.min()
    unavailable = unavailable_label_mask(fit, first_validation_decision, policy=label_availability_policy)
    fit.loc[unavailable, [f"y_{h}m" for h in HORIZONS]] = np.nan
    validate_label_availability(fit, first_validation_decision, policy=label_availability_policy)
    if fit.session_date.nunique() == 0 or validation.session_date.nunique() == 0:
        raise ValueError("Purging leaves an empty internal train or validation partition")
    return fit, validation


def _fit_normalizer(frame: pd.DataFrame, columns: list[str]) -> dict[str, list[float]]:
    values = frame[columns].to_numpy(dtype=np.float64, na_value=np.nan)
    medians = np.nanmedian(values, axis=0)
    if not np.isfinite(medians).all():
        missing = [columns[index] for index, value in enumerate(medians) if not np.isfinite(value)]
        raise ValueError(f"Features entirely missing in a training fold: {missing}")
    imputed = np.where(np.isfinite(values), values, medians)
    means = imputed.mean(axis=0)
    scales = imputed.std(axis=0)
    scales[scales == 0] = 1.0
    return {"median": medians.tolist(), "mean": means.tolist(), "scale": scales.tolist()}


def _transform_features(frame: pd.DataFrame, columns: list[str], normalizer) -> np.ndarray:
    values = frame[columns].to_numpy(dtype=np.float64, na_value=np.nan)
    medians = np.asarray(normalizer["median"], dtype=np.float64)
    values = np.where(np.isfinite(values), values, medians)
    values = (values - np.asarray(normalizer["mean"])) / np.asarray(normalizer["scale"])
    if not np.isfinite(values).all():
        raise ValueError("Feature normalization produced non-finite values")
    return values.astype(np.float32)


def normalizer_sha256(columns: list[str], normalizer: dict) -> str:
    """Hash the ordered feature names and exact serialized numeric parameters."""
    payload = {"feature_columns": list(columns), "normalizer": normalizer}
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"),
                         ensure_ascii=False, allow_nan=False).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def validate_checkpoint_preprocessor(checkpoint: dict, columns: list[str], normalizer: dict) -> None:
    """Reject a preprocessor that does not match the checkpoint's weights."""
    if checkpoint.get("feature_columns") != columns:
        raise ValueError("Checkpoint feature order is incompatible")
    stored = checkpoint.get("normalizer")
    if not isinstance(stored, dict) or stored != normalizer:
        raise ValueError("Checkpoint normalizer is missing or incompatible")
    for name in ("median", "mean", "scale"):
        values = np.asarray(stored.get(name, []), dtype=float)
        if values.shape != (len(columns),) or not np.isfinite(values).all():
            raise ValueError(f"Checkpoint normalizer {name} is invalid")
        if name == "scale" and (values <= 0).any():
            raise ValueError("Checkpoint normalizer scale must be positive")
    expected_hash = normalizer_sha256(columns, normalizer)
    stored_hash = checkpoint.get("normalizer_sha256")
    if stored_hash is not None and stored_hash != expected_hash:
        raise ValueError("Checkpoint normalizer hash is incompatible")


class _WindowDataset(Dataset):
    def __init__(
        self,
        windows: CausalWindows,
        feature_values: np.ndarray,
        targets: list[str],
    ):
        self.windows = windows.row_indices
        self.y = windows.anchors[targets].to_numpy(dtype=np.int64)
        self.features = np.zeros(
            (len(self.windows), self.windows.shape[1], feature_values.shape[1] + 1),
            dtype=np.float32,
        )
        for slot in range(self.windows.shape[1]):
            row_ids = self.windows[:, slot]
            present = row_ids >= 0
            self.features[present, slot, :-1] = feature_values[row_ids[present]]
            self.features[present, slot, -1] = 1.0
        self.feature_tensor = torch.from_numpy(self.features)
        self.target_tensor = torch.from_numpy(self.y)
        self.feature_tensor_bytes = self.features.nbytes

    def __len__(self):
        return len(self.windows)

    def __getitem__(self, index):
        labels = self.target_tensor[index]
        if labels.numel() == 1:
            labels = labels[0]
        return self.feature_tensor[index], labels


def _build_dataset(
    context: pd.DataFrame,
    *,
    columns: list[str],
    anchor_targets: list[str],
    output_targets: list[str],
    normalizer,
    window_minutes: int,
    min_observed: int,
) -> tuple[_WindowDataset, CausalWindows]:
    windows = build_causal_windows(
        context,
        feature_columns=columns,
        target_columns=anchor_targets,
        window_minutes=window_minutes,
        min_observed=min_observed,
    )
    if not len(windows.anchors):
        raise ValueError("No B0 target anchors pass the causal window and coverage gate")
    values = _transform_features(context, columns, normalizer)
    dataset = _WindowDataset(windows, values, output_targets)
    dataset.normalizer = normalizer
    return dataset, windows


def _class_weights(dataset: _WindowDataset, task_index: int) -> torch.Tensor:
    labels = dataset.y if dataset.y.ndim == 1 else dataset.y[:, task_index]
    counts = np.bincount(labels, minlength=2)
    if np.any(counts == 0):
        raise ValueError("Every training target needs both B0 classes")
    return torch.tensor(len(labels) / (2.0 * counts), dtype=torch.float32)


def _prediction_map(output, strategy: str, target_list: list[int]):
    if strategy == "mtl":
        return {horizon: output[horizon] for horizon in target_list}
    return {target_list[0]: output}


@torch.no_grad()
def _evaluate(model, loader, *, strategy: str, target_list: list[int], device):
    model.eval()
    probabilities = {horizon: [] for horizon in target_list}
    truths = {horizon: [] for horizon in target_list}
    losses = {horizon: [] for horizon in target_list}
    for features, labels in loader:
        features = features.to(device, non_blocking=device.type == "cuda")
        labels = labels.to(device, non_blocking=device.type == "cuda")
        with _autocast_context(device, getattr(model, "_ensemble_precision", "fp32")):
            outputs = _prediction_map(model(features), strategy, target_list)
        for index, horizon in enumerate(target_list):
            truth = labels if strategy == "independent" else labels[:, index]
            logits = outputs[horizon]
            losses[horizon].append(F.cross_entropy(logits, truth, reduction="sum").item())
            probabilities[horizon].extend(torch.softmax(logits, dim=1)[:, 1].cpu().tolist())
            truths[horizon].extend(truth.cpu().tolist())
    count = len(next(iter(truths.values())))
    return {
        horizon: {
            "y_true": np.asarray(truths[horizon], dtype=np.int64),
            "p_up": np.asarray(probabilities[horizon], dtype=np.float64),
            "loss": float(sum(losses[horizon]) / count),
        }
        for horizon in target_list
    }


def _autocast_context(device, precision: str):
    if device.type != "cuda" or precision == "fp32":
        return torch.autocast(device_type="cpu", enabled=False)
    dtype = torch.bfloat16 if precision == "bf16" else torch.float16
    return torch.autocast(device_type="cuda", dtype=dtype)


def _new_model(architecture, strategy, *, input_size, hidden_size, window_minutes):
    options = {"sequence_length": window_minutes} if architecture == "mlp" else {}
    if strategy == "independent":
        return IndependentSequenceClassifier(
            architecture, input_size, hidden_size=hidden_size, **options
        )
    return MultiTaskSequenceClassifier(
        architecture, input_size, hidden_size=hidden_size, **options
    )


def _paired_initialization(model, strategy, target_horizon, seed):
    """Reset the target head from its own CPU RNG stream and attest initial weights."""
    head = model.head if strategy == "independent" else model.heads[str(target_horizon)]
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed + 100_000 + target_horizon)
        head.reset_parameters()
    digest = hashlib.sha256()
    for module in (model.encoder, head):
        for name, value in module.state_dict().items():
            digest.update(name.encode())
            digest.update(value.detach().cpu().numpy().tobytes())
    return digest.hexdigest()


def _batch_order_contract(windows, *, seed, batch_size, target_horizon):
    """Attest the ordered population and inputs to the seeded DataLoader shuffle."""
    keys = ["instrument", "session_date", "decision_time", f"y_{target_horizon}m"]
    digest = hashlib.sha256(f"{seed}:{batch_size}:shuffle:drop_last=False".encode())
    digest.update(windows.anchors[keys].to_csv(index=False).encode())
    digest.update(windows.row_indices.tobytes())
    return digest.hexdigest()


def _encoder_task_gradients(model, losses):
    """Return detached encoder gradients without writing to parameter .grad."""
    params = tuple(model.encoder.parameters())
    return [
        torch.cat([g.detach().reshape(-1) for g in torch.autograd.grad(loss, params, retain_graph=True)])
        for loss in losses
    ]


def _log_task_gradients(model, losses, horizons, fold, arm, seed, phase, epoch, offset):
    path = os.environ.get("DAME_T02_GRAD_LOG")
    if not path or len(horizons) < 2:
        return
    gs = _encoder_task_gradients(model, losses)
    norms = [g.norm().item() for g in gs]
    with open(path, "a", encoding="utf-8") as f:
        for i in range(len(gs)):
            for j in range(i+1, len(gs)):
                denom = norms[i]*norms[j]
                cosine = torch.dot(gs[i], gs[j]).item()/denom if denom else None
                row = {"fold": fold, "arm": arm, "seed": seed, "phase": phase, "epoch": epoch, "offset": offset, "h1": horizons[i], "h2": horizons[j], "norm1": norms[i], "norm2": norms[j], "cosine": cosine}
                f.write(json.dumps(row)+chr(10))


def _train_one_fold(
    *,
    architecture: str,
    strategy: str,
    fold_name: str,
    experiment_id: str,
    fit_dataset: _WindowDataset,
    full_train_dataset: _WindowDataset,
    early_validation_dataset: _WindowDataset,
    prediction_dataset: _WindowDataset,
    target_list: list[int],
    input_size: int,
    hidden_size: int,
    window_minutes: int,
    seed: int,
    device,
    epochs: int,
    patience: int,
    batch_size: int,
    learning_rate: float,
    weight_decay: float,
    checkpoint_dir: Path,
    columns: list[str],
    normalizer,
    snapshot_sha256: str,
    precision: str,
    num_workers: int,
    compile_model: bool,
    allow_tf32: bool,
    refit_after_early_stopping: bool,
    target_horizon: int | None = None,
    paired_initialization: bool = False,
    validation_only: bool = False,
    resume_inner_dir: Path | None = None,
    gradient_observer=None,
):
    _seed(seed)
    model = _new_model(
        architecture, strategy, input_size=input_size, hidden_size=hidden_size,
        window_minutes=window_minutes,
    )
    initial_sha = (
        _paired_initialization(model, strategy, target_horizon, seed)
        if paired_initialization else None
    )
    model.to(device)
    model._ensemble_precision = precision
    uncompiled_model = model
    compile_seconds = 0.0
    if compile_model:
        compile_started = time.perf_counter()
        model = torch.compile(model)
        compile_seconds = time.perf_counter() - compile_started
    parameter_count = sum(parameter.numel() for parameter in model.parameters())
    weights = {horizon: _class_weights(fit_dataset, index).to(device)
               for index, horizon in enumerate(target_list)}
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=learning_rate, weight_decay=weight_decay,
        fused=device.type == "cuda",
    )
    scaler = torch.amp.GradScaler(
        "cuda", enabled=device.type == "cuda" and precision == "fp16"
    )
    generator = torch.Generator().manual_seed(seed)
    train_loader = DataLoader(
        fit_dataset, batch_size=batch_size, shuffle=True, generator=generator,
        num_workers=num_workers, pin_memory=device.type == "cuda",
        persistent_workers=num_workers > 0, drop_last=False,
    )
    validation_loader = DataLoader(
        early_validation_dataset, batch_size=batch_size, shuffle=False,
        num_workers=num_workers, pin_memory=device.type == "cuda",
        persistent_workers=num_workers > 0,
    )
    diagnostic_train_loader = DataLoader(
        fit_dataset, batch_size=batch_size, shuffle=False,
        num_workers=num_workers, pin_memory=device.type == "cuda",
        persistent_workers=num_workers > 0, drop_last=False,
    )
    prediction_loader = DataLoader(
        prediction_dataset, batch_size=batch_size, shuffle=False,
        num_workers=num_workers, pin_memory=device.type == "cuda",
        persistent_workers=num_workers > 0,
    )
    target_suffix = "_".join(f"{h}m" for h in target_list)
    checkpoint_base = f"{fold_name}_{architecture}_{strategy}_{target_suffix}"
    best_path = checkpoint_dir / f"{checkpoint_base}_best.pt"
    last_path = checkpoint_dir / f"{checkpoint_base}_last.pt"
    history = []
    best_loss, best_epoch, stale_epochs = float("inf"), 0, 0
    best_state = None
    started = time.perf_counter()

    epoch = 0
    if resume_inner_dir is not None:
        probe_checkpoints = resume_inner_dir / "checkpoints"
        checkpoint = torch.load(
            probe_checkpoints / f"{checkpoint_base}_resume.pt", map_location="cpu", weights_only=True
        )
        if checkpoint["initial_weights_sha256"] != initial_sha:
            raise ValueError("Probe initialization differs from the final run")
        epoch = checkpoint["epoch"]
        best_epoch, best_loss = checkpoint["best_epoch"], checkpoint["best_loss"]
        stale_epochs = checkpoint["stale_epochs"]
        if not 1 <= best_epoch <= epoch <= epochs or stale_epochs != epoch - best_epoch:
            raise ValueError("Inconsistent inner continuation state")
        source_best = probe_checkpoints / best_path.name
        best_state = torch.load(source_best, map_location="cpu", weights_only=True)["state_dict"]
        shutil.copyfile(source_best, best_path)
        shutil.copyfile(probe_checkpoints / last_path.name, last_path)
        uncompiled_model.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        scaler.load_state_dict(checkpoint["scaler"])
        generator.set_state(checkpoint["batch_rng"])
        torch.set_rng_state(checkpoint["cpu_rng"])
        if device.type == "cuda":
            torch.cuda.set_rng_state(checkpoint["cuda_rng"], device)
        prior = pd.read_csv(resume_inner_dir / "training_history.csv")
        history = prior.loc[prior.fold.eq(fold_name)].to_dict("records")
    resumed_epochs = epoch
    fit_observer = None
    if gradient_observer is not None:
        fit_observer = gradient_observer.phase(
            fold_name, "fit", model, optimizer, scaler, generator, fit_dataset,
            weights, target_list, target_horizon, strategy, batch_size,
        )
        if epoch == 0:
            fit_observer.fixed(0)

    for next_epoch in range(epoch + 1, epochs + 1):
        if stale_epochs >= patience:
            break
        epoch = next_epoch
        model.train()
        epoch_start = time.perf_counter()
        train_loss_sum, train_count = 0.0, 0
        for features, labels in train_loader:
            features = features.to(device, non_blocking=device.type == "cuda")
            labels = labels.to(device, non_blocking=device.type == "cuda")
            optimizer.zero_grad(set_to_none=True)
            with _autocast_context(device, precision):
                outputs = _prediction_map(model(features), strategy, target_list)
                task_losses = []
                for index, horizon in enumerate(target_list):
                    truth = labels if strategy == "independent" else labels[:, index]
                    task_losses.append(F.cross_entropy(
                        outputs[horizon].float(), truth, weight=weights[horizon]
                    ))
                loss = torch.stack(task_losses).mean()
            _log_task_gradients(model, task_losses, target_list, fold_name, experiment_id, seed, "fit", epoch, train_count)
            observation = (fit_observer.before_step(epoch, train_count, features, labels, task_losses)
                           if fit_observer is not None else None)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            if observation is not None:
                fit_observer.after_step(observation)
            batch_size_actual = len(features)
            train_loss_sum += loss.item() * batch_size_actual
            train_count += batch_size_actual

        if fit_observer is not None:
            fit_observer.fixed(epoch)

        validation = _evaluate(
            model, validation_loader, strategy=strategy, target_list=target_list, device=device
        )
        diagnostic_train = _evaluate(
            model, diagnostic_train_loader, strategy=strategy,
            target_list=target_list, device=device,
        )
        mean_validation_loss = float(np.mean([result["loss"] for result in validation.values()]))
        train_loss = train_loss_sum / max(train_count, 1)
        diagnostic_train_loss_mean = float(np.mean(
            [result["loss"] for result in diagnostic_train.values()]
        ))
        epoch_seconds = time.perf_counter() - epoch_start
        checkpoint_loss = selection_loss(validation, target_horizon, mean_validation_loss)
        improved = checkpoint_loss < best_loss - 1e-8
        if improved:
            best_loss, best_epoch, stale_epochs = checkpoint_loss, epoch, 0
            best_state = {name: value.detach().cpu().clone()
                          for name, value in uncompiled_model.state_dict().items()}
            torch.save({
                "state_dict": best_state, "architecture": architecture, "strategy": strategy,
                "target_protocol": "b0_retrospective", "target_list": target_list,
                "feature_columns": columns, "normalizer": normalizer,
                "normalizer_sha256": normalizer_sha256(columns, normalizer),
                "window_minutes": window_minutes, "minimum_observed": 48,
                "input_size": len(columns) + 1, "missing_candle_mask": "last_input_channel_is_1_when_present",
                "imputation": "training_median_then_training_mean_std",
                "best_epoch": best_epoch, "selected_epoch_count": best_epoch,
                "phase": "inner_early_stopping_best", "fold": fold_name,
                "seed": seed, "snapshot_sha256": snapshot_sha256,
            }, best_path)
        else:
            stale_epochs += 1
        last_state = {name: value.detach().cpu()
                      for name, value in uncompiled_model.state_dict().items()}
        torch.save({"state_dict": last_state, "epoch": epoch}, last_path)

        for horizon, result in validation.items():
            metric = classification_metrics(result["y_true"], result["p_up"])
            train_result = diagnostic_train[horizon]
            train_metric = classification_metrics(train_result["y_true"], train_result["p_up"])
            history.append({
                "fold": fold_name, "architecture": architecture, "strategy": strategy,
                "experiment_id": experiment_id, "seed": seed, "horizon": horizon,
                "epoch": epoch, "phase": "inner_early_stopping",
                "n_train": len(fit_dataset), "n_validation": len(early_validation_dataset),
                "train_loss": train_loss, "optimization_train_loss": train_loss,
                "optimization_loss_aggregation": "mean_weighted_cross_entropy_across_tasks",
                "mtl_diagnostic_train_loss_mean": (
                    diagnostic_train_loss_mean if strategy == "mtl" else None
                ),
                "mtl_diagnostic_validation_loss_mean": (
                    mean_validation_loss if strategy == "mtl" else None
                ),
                "diagnostic_loss_aggregation": "arithmetic_mean_of_unweighted_per_sample_horizon_losses",
                "diagnostic_train_loss": train_result["loss"],
                "diagnostic_validation_loss": result["loss"],
                "validation_loss": result["loss"],
                "train_mcc": train_metric["mcc"], "validation_mcc": metric["mcc"],
                "train_accuracy": train_metric["accuracy"],
                "validation_accuracy": metric["accuracy"],
                "train_macro_f1": train_metric["macro_f1"],
                "validation_macro_f1": metric["macro_f1"],
                "train_log_loss": train_metric["log_loss"],
                "validation_log_loss": metric["log_loss"],
                "train_brier": train_metric["brier"], "validation_brier": metric["brier"],
                "train_ece": train_metric["ece_10_bins"],
                "validation_ece": metric["ece_10_bins"],
                "generalization_gap_mcc": train_metric["mcc"] - metric["mcc"],
                "generalization_gap_accuracy": train_metric["accuracy"] - metric["accuracy"],
                "generalization_gap_loss": result["loss"] - train_result["loss"],
                "generalization_gap_ece": metric["ece_10_bins"] - train_metric["ece_10_bins"],
                "learning_rate": optimizer.param_groups[0]["lr"],
                "checkpoint_selection_horizon": target_horizon,
                "checkpoint_selection_loss": checkpoint_loss,
                "epoch_seconds": epoch_seconds, "best_epoch_so_far": best_epoch,
            })
        if stale_epochs >= patience:
            break

    if fit_observer is not None:
        fit_observer.selected(best_epoch, epoch)
    if best_state is None:
        raise RuntimeError("Early stopping did not produce a best checkpoint")
    if validation_only:
        torch.save({
            "epoch": epoch, "best_epoch": best_epoch, "best_loss": best_loss,
            "stale_epochs": stale_epochs, "model": uncompiled_model.state_dict(),
            "optimizer": optimizer.state_dict(), "scaler": scaler.state_dict(),
            "batch_rng": generator.get_state(), "cpu_rng": torch.get_rng_state(),
            "cuda_rng": torch.cuda.get_rng_state(device) if device.type == "cuda" else None,
            "initial_weights_sha256": initial_sha,
        }, checkpoint_dir / f"{checkpoint_base}_resume.pt")
        return {}, history, {
            "fold": fold_name, "best_epoch": best_epoch, "epochs_run": epoch,
            "best_inner_validation_loss": best_loss, "initial_weights_sha256": initial_sha,
        }
    refit_initial_sha = None
    refit_seconds = 0.0
    refit_best_path = checkpoint_dir / f"{checkpoint_base}_refit_best.pt"
    refit_last_path = checkpoint_dir / f"{checkpoint_base}_refit_last.pt"
    if refit_after_early_stopping:
        # Epoch count is selected only on the chronological inner validation
        # partition. Reinitialize and fit on the complete purged fold train;
        # neither validation nor OOF labels enter this optimization.
        _seed(seed)
        refit_model = _new_model(
            architecture, strategy, input_size=input_size,
            hidden_size=hidden_size, window_minutes=window_minutes,
        )
        if paired_initialization:
            refit_initial_sha = _paired_initialization(refit_model, strategy, target_horizon, seed)
        refit_model.to(device)
        refit_model._ensemble_precision = precision
        refit_uncompiled_model = refit_model
        if compile_model:
            refit_model = torch.compile(refit_model)
        refit_weights = {
            horizon: _class_weights(full_train_dataset, index).to(device)
            for index, horizon in enumerate(target_list)
        }
        refit_optimizer = torch.optim.AdamW(
            refit_model.parameters(), lr=learning_rate, weight_decay=weight_decay,
            fused=device.type == "cuda",
        )
        refit_scaler = torch.amp.GradScaler(
            "cuda", enabled=device.type == "cuda" and precision == "fp16"
        )
        refit_generator = torch.Generator().manual_seed(seed)
        refit_loader = DataLoader(
            full_train_dataset, batch_size=batch_size, shuffle=True,
            generator=refit_generator, num_workers=num_workers,
            pin_memory=device.type == "cuda", persistent_workers=num_workers > 0,
            drop_last=False,
        )
        refit_observer = None
        if gradient_observer is not None:
            refit_observer = gradient_observer.phase(
                fold_name, "refit", refit_model, refit_optimizer, refit_scaler, refit_generator,
                full_train_dataset, refit_weights, target_list, target_horizon, strategy, batch_size,
            )
            refit_observer.fixed(0)
        refit_started = time.perf_counter()
        refit_history = []
        for epoch_index in range(1, best_epoch + 1):
            refit_model.train()
            epoch_started = time.perf_counter()
            loss_sum, count = 0.0, 0
            for features, labels in refit_loader:
                features = features.to(device, non_blocking=device.type == "cuda")
                labels = labels.to(device, non_blocking=device.type == "cuda")
                refit_optimizer.zero_grad(set_to_none=True)
                with _autocast_context(device, precision):
                    outputs = _prediction_map(refit_model(features), strategy, target_list)
                    task_losses = []
                    for index, horizon in enumerate(target_list):
                        truth = labels if strategy == "independent" else labels[:, index]
                        task_losses.append(F.cross_entropy(
                            outputs[horizon].float(), truth,
                            weight=refit_weights[horizon],
                        ))
                    loss = torch.stack(task_losses).mean()
                _log_task_gradients(refit_model, task_losses, target_list, fold_name, experiment_id, seed, "refit", epoch_index, count)
                observation = (refit_observer.before_step(epoch_index, count, features, labels, task_losses)
                               if refit_observer is not None else None)
                refit_scaler.scale(loss).backward()
                refit_scaler.step(refit_optimizer)
                refit_scaler.update()
                if observation is not None:
                    refit_observer.after_step(observation)
                loss_sum += loss.item() * len(features)
                count += len(features)
            if refit_observer is not None:
                refit_observer.fixed(epoch_index)
            refit_history.append({
                "fold": fold_name, "architecture": architecture,
                "experiment_id": experiment_id, "strategy": strategy, "seed": seed,
                "horizon": "+".join(f"{h}m" for h in target_list),
                "phase": "full_block_refit", "epoch": epoch_index,
                "n_train": len(full_train_dataset), "n_validation": 0,
                "train_loss": loss_sum / max(count, 1),
                "optimization_train_loss": loss_sum / max(count, 1),
                "diagnostic_train_loss": None, "diagnostic_validation_loss": None,
                "train_mcc": None, "validation_mcc": None,
                "train_accuracy": None, "validation_accuracy": None,
                "train_macro_f1": None, "validation_macro_f1": None,
                "train_log_loss": None, "validation_log_loss": None,
                "train_brier": None, "validation_brier": None,
                "train_ece": None, "validation_ece": None,
                "generalization_gap_mcc": None, "generalization_gap_accuracy": None,
                "generalization_gap_loss": None, "generalization_gap_ece": None,
                "validation_loss": None,
                "learning_rate": refit_optimizer.param_groups[0]["lr"],
                "epoch_seconds": time.perf_counter() - epoch_started,
                "selected_epoch_count": best_epoch,
            })
        if refit_observer is not None:
            refit_observer.selected(best_epoch, best_epoch)
        refit_seconds = time.perf_counter() - refit_started
        refit_state = {
            name: value.detach().cpu().clone()
            for name, value in refit_uncompiled_model.state_dict().items()
        }
        checkpoint_payload = {
            "state_dict": refit_state, "architecture": architecture,
            "strategy": strategy, "target_protocol": "b0_retrospective",
            "target_list": target_list, "feature_columns": columns,
            "normalizer": getattr(full_train_dataset, "normalizer", None),
            "normalizer_sha256": normalizer_sha256(
                columns, getattr(full_train_dataset, "normalizer", None)
            ),
            "window_minutes": window_minutes, "minimum_observed": 48,
            "input_size": input_size, "missing_candle_mask": "last_input_channel_is_1_when_present",
            "imputation": "training_median_then_training_mean_std",
            "selected_epoch_count": best_epoch, "seed": seed,
            "phase": "full_purged_fold_train_refit", "fold": fold_name,
            "snapshot_sha256": snapshot_sha256,
            "training_partition": "complete_purged_fold_train",
        }
        torch.save(checkpoint_payload, refit_best_path)
        torch.save({"state_dict": refit_state, "epoch": best_epoch}, refit_last_path)
        validate_checkpoint_preprocessor(checkpoint_payload, columns, prediction_dataset.normalizer)
        refit_uncompiled_model.to(device)
        prediction_model = refit_model
        history.extend(refit_history)
    else:
        checkpoint_payload = torch.load(best_path, map_location="cpu", weights_only=True)
        validate_checkpoint_preprocessor(checkpoint_payload, columns, prediction_dataset.normalizer)
        uncompiled_model.load_state_dict(best_state)
        uncompiled_model.to(device)
        prediction_model = model
    predictions = _evaluate(
        prediction_model, prediction_loader, strategy=strategy,
        target_list=target_list, device=device
    )
    elapsed = time.perf_counter() - started
    return predictions, history, {
        "fold": fold_name, "architecture": architecture, "strategy": strategy,
        "best_epoch": best_epoch, "epochs_run": epoch, "fit_seconds": elapsed,
        "resumed_inner_epochs": resumed_epochs,
        "initial_weights_sha256": initial_sha, "refit_initial_weights_sha256": refit_initial_sha,
        "best_inner_validation_loss": best_loss, "parameter_count": parameter_count,
        "checkpoint_selection_horizon": target_horizon, "active_horizons": target_list,
        "refit_after_early_stopping": refit_after_early_stopping,
        "refit_epochs": best_epoch if refit_after_early_stopping else 0,
        "refit_fit_anchors": len(full_train_dataset) if refit_after_early_stopping else 0,
        "refit_seconds": refit_seconds,
        "compile_setup_seconds": compile_seconds, "precision": precision,
        "loader_workers": num_workers, "pin_memory": device.type == "cuda",
        "tf32_allowed": allow_tf32 and device.type == "cuda",
        "fused_adamw": device.type == "cuda",
        "checkpoints": [best_path.name, last_path.name]
        + ([refit_best_path.name, refit_last_path.name] if refit_after_early_stopping else []),
    }


def _device_info(device) -> dict:
    info = {"device": str(device), "cuda_available": torch.cuda.is_available(),
            "cuda_runtime": torch.version.cuda}
    if device.type == "cuda":
        properties = torch.cuda.get_device_properties(device)
        info.update({"gpu_name": properties.name, "gpu_total_memory_bytes": properties.total_memory,
                     "gpu_peak_allocated_bytes": torch.cuda.max_memory_allocated(device)})
    try:
        import resource
        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        info["process_peak_rss_bytes"] = int(rss * (1024 if platform.system() == "Linux" else 1))
    except (ImportError, AttributeError):
        info["process_peak_rss_bytes"] = None
    return info


def run_neural_experiment(
    frame: pd.DataFrame,
    *,
    architecture: str,
    strategy: str,
    data_path: Path,
    results_root: Path,
    seed: int = 42,
    experiment_id: str | None = None,
    device_name: str = "cuda",
    window_minutes: int = 60,
    min_observed: int = 48,
    validation_fraction: float = 0.2,
    hidden_size: int = 32,
    epochs: int = 40,
    patience: int = 6,
    batch_size: int = 256,
    learning_rate: float = 1e-3,
    weight_decay: float = 1e-4,
    precision: str = "fp32",
    num_workers: int = 0,
    compile_model: bool = False,
    allow_tf32: bool = False,
    refit_after_early_stopping: bool = True,
    target_horizon: int | None = None,
    auxiliary_horizons: tuple[int, ...] = (),
    label_availability_policy: str | None = None,
    paired_initialization: bool = False,
    validation_only: bool = False,
    resume_inner_dir: Path | None = None,
    gradient_observer=None,
) -> Path:
    """Train one neural architecture/strategy over the Stage 10 folds.

    The frame must contain all observed candles in each session, including
    unlabeled context bars, and must end no later than May 2026. B0 labels are
    supervision only; all feature selection is limited to ``x_`` columns.
    """
    if architecture not in NEURAL_ARCHITECTURES or strategy not in STRATEGIES:
        raise ValueError("Unknown architecture or learning strategy")
    target_runs = resolve_target_runs(strategy, target_horizon, auxiliary_horizons)
    if resume_inner_dir is not None and (
        validation_only or not paired_initialization or compile_model or num_workers != 0
    ):
        raise ValueError("Inner continuation requires a paired final run without compile or loader workers")
    if (paired_initialization or validation_only) and target_horizon is None:
        raise ValueError("Campaign controls require an explicit target")
    if label_availability_policy is None:
        label_availability_policy = "prior_session" if target_horizon is not None else "snapshot"
    if label_availability_policy not in LABEL_AVAILABILITY_POLICIES:
        raise ValueError("Unknown label availability policy")
    if min_observed != 48 or window_minutes != 60:
        raise ValueError("The current Stage 11 protocol fixes windows at 60 minutes and 48 candles")
    if epochs < 1 or patience < 1 or batch_size < 1 or hidden_size < 1:
        raise ValueError("Training sizes, epochs and patience must be positive")
    if gradient_observer is not None and (
        architecture != "gru" or precision != "fp32" or compile_model or num_workers != 0
        or not paired_initialization or allow_tf32 or not refit_after_early_stopping
    ):
        raise ValueError("Longitudinal observation needs the frozen T01 paired FP32 GRU")
    if precision not in {"fp32", "bf16", "fp16"} or num_workers < 0:
        raise ValueError("precision must be fp32/bf16/fp16 and num_workers cannot be negative")
    frame = validate_sequence_frame(frame)
    dates = frame.session_date.astype(str)
    if dates.min() < "2026-01-01" or dates.max() > "2026-05-31":
        raise ValueError("Neural development input must contain Jan-May 2026 only; June is reserved")
    contract = contract_for_snapshot(
        Path(data_path), manifest=Path(__file__).resolve().parents[2] / "reports/win_f1_v2/manifest.json"
    )
    columns = list(explicit_feature_matrix(frame, contract).columns)
    target_columns = [f"y_{horizon}m" for horizon in HORIZONS]
    if not frame[target_columns].notna().all(axis=1).any():
        raise ValueError("No common complete B0 target rows exist for the three scales")
    if device_name == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(device_name)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable")
    if device.type != "cuda" and (precision != "fp32" or allow_tf32):
        raise ValueError("bf16/fp16 and TF32 options require CUDA")
    if precision == "bf16" and device.type == "cuda" and not torch.cuda.is_bf16_supported():
        raise RuntimeError("This CUDA device does not support bfloat16")
    if compile_model and shutil.which("cc") is None and shutil.which("gcc") is None:
        raise RuntimeError("--compile needs a C compiler (cc or gcc) for the Triton backend")
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = allow_tf32
        torch.backends.cudnn.allow_tf32 = allow_tf32

    exp_id = experiment_id or f"EXP_{uuid.uuid4().hex[:10].upper()}"
    root = Path(results_root)
    final_dir = root / exp_id
    if final_dir.exists():
        raise FileExistsError(final_dir)
    root.mkdir(parents=True, exist_ok=True)
    building = root / f".{exp_id}.building"
    building.mkdir(exist_ok=False)
    checkpoint_dir = building / "checkpoints"
    checkpoint_dir.mkdir()
    started = time.perf_counter()
    try:
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        snapshot_sha256 = _sha256(Path(data_path))
        folds = walk_forward_folds(frame, label_availability_policy=label_availability_policy)
        predictions, histories, fits, coverage = [], [], [], []

        for fold in folds:
            fit_context, inner_validation_context = _training_validation_split(
                fold["train"], validation_fraction=validation_fraction,
                label_availability_policy=label_availability_policy,
            )
            normalizer = _fit_normalizer(fit_context, columns)
            full_train_normalizer = (
                None if validation_only else _fit_normalizer(fold["train"], columns)
            )
            prediction_normalizer = full_train_normalizer if refit_after_early_stopping else normalizer
            for configured_targets in target_runs:
                run_targets = list(configured_targets)
                output_targets = [f"y_{horizon}m" for horizon in run_targets]
                fit_dataset, fit_windows = _build_dataset(
                    fit_context, columns=columns, anchor_targets=target_columns,
                    output_targets=output_targets, normalizer=normalizer,
                    window_minutes=window_minutes, min_observed=min_observed,
                )
                full_train_dataset = full_train_windows = prediction_dataset = prediction_windows = None
                if not validation_only:
                    full_train_dataset, full_train_windows = _build_dataset(
                        fold["train"], columns=columns, anchor_targets=target_columns,
                        output_targets=output_targets, normalizer=full_train_normalizer,
                        window_minutes=window_minutes, min_observed=min_observed,
                    )
                validation_dataset, validation_windows = _build_dataset(
                    inner_validation_context, columns=columns, anchor_targets=target_columns,
                    output_targets=output_targets, normalizer=normalizer,
                    window_minutes=window_minutes, min_observed=min_observed,
                )
                if not validation_only:
                    prediction_dataset, prediction_windows = _build_dataset(
                        fold["oof"], columns=columns, anchor_targets=target_columns,
                        output_targets=output_targets, normalizer=prediction_normalizer,
                        window_minutes=window_minutes, min_observed=min_observed,
                    )
                if not validation_only and run_targets == target_runs[0]:
                    for partition, context, windows in (
                        ("fit", fit_context, fit_windows),
                        ("inner_validation", inner_validation_context, validation_windows),
                        ("oof", fold["oof"], prediction_windows),
                    ):
                        coverage.append({"fold": fold["fold"], "partition": partition,
                            **summarize_eligibility(context, windows, target_columns)})
                if device.type == "cuda":
                    torch.cuda.empty_cache()
                if gradient_observer is not None:
                    gradient_observer.bind(fold["fold"], fit_windows, full_train_windows)
                fold_predictions, fold_history, fit_manifest = _train_one_fold(
                    architecture=architecture, strategy=strategy, fold_name=fold["fold"],
                    experiment_id=exp_id,
                    fit_dataset=fit_dataset, full_train_dataset=full_train_dataset,
                    early_validation_dataset=validation_dataset,
                    prediction_dataset=prediction_dataset, target_list=run_targets,
                    input_size=len(columns) + 1, hidden_size=hidden_size,
                    window_minutes=window_minutes, seed=seed, device=device,
                    epochs=epochs, patience=patience, batch_size=batch_size,
                    learning_rate=learning_rate, weight_decay=weight_decay,
                    checkpoint_dir=checkpoint_dir, columns=columns, normalizer=normalizer,
                    snapshot_sha256=snapshot_sha256,
                    precision=precision, num_workers=num_workers,
                    compile_model=compile_model, allow_tf32=allow_tf32,
                    refit_after_early_stopping=refit_after_early_stopping,
                    target_horizon=target_horizon, paired_initialization=paired_initialization,
                    validation_only=validation_only, resume_inner_dir=resume_inner_dir,
                    gradient_observer=gradient_observer,
                )
                if paired_initialization:
                    for key, windows in (("fit", fit_windows), ("refit", full_train_windows)):
                        if windows is not None:
                            fit_manifest[f"{key}_batch_order_sha256"] = _batch_order_contract(
                                windows, seed=seed, batch_size=batch_size, target_horizon=target_horizon
                            )
                if validation_only:
                    histories.extend(fold_history)
                    fits.append(fit_manifest)
                    continue
                fit_manifest["fit_start"] = fit_windows.anchors.session_date.min()
                fit_manifest["fit_end"] = fit_windows.anchors.session_date.max()
                fit_manifest["refit_train_start"] = full_train_windows.anchors.session_date.min()
                fit_manifest["refit_train_end"] = full_train_windows.anchors.session_date.max()
                histories.extend(fold_history)
                fits.append({
                    **fit_manifest, "trained_horizons": run_targets,
                    "train_start": fold["train_start"], "train_end": fold["train_end"],
                    "inner_validation_start": inner_validation_context.session_date.min(),
                    "inner_validation_end": inner_validation_context.session_date.max(),
                    "oof_start": fold["oof_start"], "oof_end": fold["oof_end"],
                    "n_fit_anchors": len(fit_dataset),
                    "n_full_purged_train_anchors": len(full_train_dataset),
                    "n_inner_validation_anchors": len(validation_dataset),
                    "n_prediction_anchors": len(prediction_dataset),
                    "materialized_feature_bytes": (
                        fit_dataset.feature_tensor_bytes
                        + full_train_dataset.feature_tensor_bytes
                        + validation_dataset.feature_tensor_bytes
                        + prediction_dataset.feature_tensor_bytes
                    ),
                })
                for horizon, result in fold_predictions.items():
                    anchors = prediction_windows.anchors
                    predictions.append(pd.DataFrame({
                        "sample_id": anchors.instrument.astype(str) + "|" + anchors.decision_time.astype(str),
                        "architecture": architecture, "strategy": strategy,
                        "target_protocol": "b0_retrospective", "fold": fold["fold"],
                        "seed": seed, "instrument": anchors.instrument,
                        "session_date": anchors.session_date, "decision_time": anchors.decision_time,
                        "scale": f"{horizon}m", "y_true": result["y_true"],
                        "p_up": result["p_up"], "p_down": 1.0 - result["p_up"],
                        "y_pred": (result["p_up"] >= 0.5).astype(int),
                        "observed_candles": prediction_windows.observed_candles,
                    }))
                del (
                    fit_dataset, validation_dataset, prediction_dataset,
                    full_train_dataset, full_train_windows,
                    prediction_windows, fold_predictions, fold_history,
                )

        if validation_only:
            (building / "manifest.json").write_text(json.dumps({
                "experiment_id": exp_id, "seed": seed, "target_horizon": target_horizon,
                "auxiliary_horizons": list(auxiliary_horizons), "data_sha256": snapshot_sha256,
                "label_availability_policy": label_availability_policy, "validation_only": True,
                "folds": fits, "environment": _device_info(device),
                "duration_seconds": time.perf_counter() - started, "test_june_accessed": False,
            }, indent=2) + "\n")
            pd.DataFrame(histories).to_csv(building / "training_history.csv", index=False)
            os.replace(building, final_dir)
            return final_dir
        prediction_frame = pd.concat(predictions, ignore_index=True)
        pd.DataFrame(coverage).to_csv(building / "coverage.csv", index=False)
        by_fold, by_session, by_instrument = [], [], []
        for (fold_name, scale), group in prediction_frame.groupby(["fold", "scale"], sort=True):
            by_fold.append({"fold": fold_name, "scale": scale,
                            **classification_metrics(group.y_true, group.p_up)})
            for day, session in group.groupby("session_date", sort=True):
                by_session.append({"fold": fold_name, "scale": scale, "session_date": day,
                                   **classification_metrics(session.y_true, session.p_up)})
        for (scale, instrument), group in prediction_frame.groupby(
            ["scale", "instrument"], sort=True
        ):
            by_instrument.append({"scale": scale, "instrument": instrument,
                                  **classification_metrics(group.y_true, group.p_up)})

        by_horizon = []
        evaluation_sets = {
            "development_oof_feb_apr": prediction_frame.loc[prediction_frame.fold != "fold04"],
            "may_validation": prediction_frame.loc[prediction_frame.fold == "fold04"],
        }
        for evaluation_set, evaluation_frame in evaluation_sets.items():
            for scale, group in evaluation_frame.groupby("scale", sort=True):
                by_horizon.append({
                    "evaluation_set": evaluation_set, "scale": scale,
                    **classification_metrics(group.y_true, group.p_up),
                    "mcc_session_bootstrap_95ci": _session_bootstrap_ci(group, seed=seed),
                })

        prediction_frame.to_parquet(building / "predictions.parquet", index=False)
        pd.DataFrame(by_fold).to_csv(building / "metrics_by_fold_horizon.csv", index=False)
        pd.DataFrame(by_session).to_csv(building / "metrics_by_session.csv", index=False)
        pd.DataFrame(by_instrument).to_csv(building / "metrics_by_instrument.csv", index=False)
        pd.DataFrame(by_horizon).to_csv(building / "metrics_by_horizon.csv", index=False)
        pd.DataFrame(histories).to_csv(building / "training_history.csv", index=False)
        (building / "training_summary.json").write_text(
            json.dumps({"fold_fits": fits}, ensure_ascii=False, indent=2, default=str),
            encoding="utf-8",
        )

        config = {
            "target_protocol": "b0_retrospective",
            "class_mapping": {"0": "DOWNTREND", "1": "UPTREND"},
            "architecture": architecture, "strategy": strategy, "seed": seed,
            "window_minutes": window_minutes, "minimum_observed_candles": min_observed,
            "first_decision_local": "10:00", "features": columns,
            "feature_contract_id": contract.contract_id,
            "feature_contract_snapshot_sha256": contract.snapshot_sha256,
            "mask_channel": "1 if source candle observed in slot, otherwise 0",
            "horizons": sorted({h for run in target_runs for h in run}), "hidden_size": hidden_size,
            "target_horizon": target_horizon, "auxiliary_horizons": list(auxiliary_horizons),
            "checkpoint_selection": (
                "target_cross_entropy" if target_horizon is not None else "mean_cross_entropy"
            ),
            "epochs": epochs, "early_stopping_patience": patience,
            "refit_after_early_stopping": refit_after_early_stopping,
            "internal_validation_fraction_by_session": validation_fraction,
            "batch_size": batch_size, "learning_rate": learning_rate,
            "weight_decay": weight_decay, "device_requested": device_name,
            "precision": precision, "num_workers": num_workers,
            "pin_memory": device.type == "cuda", "compile_model": compile_model,
            "allow_tf32": allow_tf32, "deterministic_algorithms": True,
            "cudnn_benchmark": False,
            "optimizer_fused_on_cuda": device.type == "cuda",
            "primary_metric": "MCC (provisional)", "probability_threshold": 0.5,
            "fold_protocol": "Expanding Jan-Apr OOF; May external validation; June reserved",
            "label_availability_policy": label_availability_policy,
        }
        (building / "config.yaml").write_text(
            json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        input_path = Path(data_path)
        versions = {}
        for package in ("numpy", "pandas", "scikit-learn", "pyarrow", "torch"):
            try:
                versions[package] = importlib.metadata.version(package)
            except importlib.metadata.PackageNotFoundError:
                continue
        try:
            commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
        except (subprocess.CalledProcessError, FileNotFoundError):
            commit = None
        manifest = {
            "experiment_id": exp_id, "created_at_utc": datetime.now(UTC).isoformat(),
            "git_commit": commit, "data_file": str(input_path),
            "data_sha256": _sha256(input_path), "python": platform.python_version(),
            "platform": platform.platform(), "cpu": platform.processor(),
            "environment": _device_info(device), "versions": versions,
            "architecture": architecture, "strategy": strategy, "seed": seed,
            "target_protocol": "b0_retrospective", "target_class_mapping": {
                "0": "DOWNTREND", "1": "UPTREND",
            },
            "feature_columns": columns, "feature_columns_are_causal": True,
            "target_columns_used_as_features": False,
            "target_horizon": target_horizon, "auxiliary_horizons": list(auxiliary_horizons),
            "checkpoint_selection": config["checkpoint_selection"],
            "folds": fits, "duration_seconds": time.perf_counter() - started,
            "test_june_accessed": False,
            "label_availability_policy": label_availability_policy,
            "label_release_assumption": (
                "Retrospective B0 assumed released before the next session; "
                "strict prior-session and information-end cutoff; not historically observed."
                if label_availability_policy == "prior_session" else
                "Conservative simulated post-session B0 availability; not historically observed."
            ),
            "metric_protocol": {
                "primary": "MCC provisional", "threshold": 0.5, "ece_bins": 10,
                "bootstrap": "500 resamples of whole sessions; diagnostic percentile interval",
            },
        }
        (building / "manifest.json").write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2, default=str), encoding="utf-8"
        )
        (building / "metrics.json").write_text(json.dumps({
            "primary_metric": "mcc_provisional", "by_fold_horizon": by_fold,
            "by_evaluation_set_and_horizon": by_horizon,
            "duration_seconds": manifest["duration_seconds"],
        }, ensure_ascii=False, indent=2), encoding="utf-8")
        os.replace(building, final_dir)
    except Exception:
        shutil.rmtree(building, ignore_errors=True)
        raise
    return final_dir
