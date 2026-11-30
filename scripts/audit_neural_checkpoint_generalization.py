"""Compute in-sample/OOF diagnostics from existing refit neural checkpoints."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from ensemble_learning.contracts import feature_columns, validate_sequence_frame
from ensemble_learning.neural_training import (
    _build_dataset,
    _evaluate,
    _new_model,
    _seed,
    normalizer_sha256,
    validate_checkpoint_preprocessor,
)
from ensemble_learning.tracking import classification_metrics, walk_forward_folds

KEYS = ["instrument", "session_date", "decision_time", "scale", "fold"]
HORIZONS = (5, 10, 15)
EXPECTED_SNAPSHOT = "f9910726925950433c87ec8599f63ca5fa8726620aa28d2580b9dc7ade4069ff"


def _sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--snapshot", type=Path, required=True)
    parser.add_argument("--original-root", type=Path, required=True)
    parser.add_argument("--recovered-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    digest = _sha(args.snapshot)
    if digest != EXPECTED_SNAPSHOT:
        raise ValueError("Only the audited WIN Jan-May snapshot is allowed")
    frame = validate_sequence_frame(pd.read_csv(args.snapshot))
    if not frame.session_date.between("2026-01-01", "2026-05-31").all():
        raise ValueError("June is reserved and must not be read")
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    columns = feature_columns(frame)
    folds = {fold["fold"]: fold for fold in walk_forward_folds(frame)}
    records = []
    neural_runs = sorted(
        p for p in args.original_root.iterdir()
        if (p / "manifest.json").is_file()
        and json.loads((p / "manifest.json").read_text()).get("architecture")
        in {"mlp", "cnn1d", "lstm", "gru"}
    )
    if len(neural_runs) != 16:
        raise ValueError(f"Expected 16 original neural runs, found {len(neural_runs)}")
    for run_dir in neural_runs:
        manifest = json.loads((run_dir / "manifest.json").read_text())
        config = json.loads((run_dir / "config.yaml").read_text())
        if manifest.get("data_sha256") != digest or manifest.get("test_june_accessed") is not False:
            raise ValueError(f"Snapshot/holdout manifest mismatch in {run_dir.name}")
        if (config.get("window_minutes"), config.get("minimum_observed_candles"),
                config.get("batch_size"), config.get("epochs"),
                config.get("early_stopping_patience"), config.get("hidden_size"),
                config.get("learning_rate"), config.get("weight_decay"),
                config.get("precision"), config.get("probability_threshold")) != (
                60, 48, 256, 5, 2, 32, 0.001, 0.0001, "fp32", 0.5):
            raise ValueError(f"Frozen neural configuration mismatch in {run_dir.name}")
        arch, strategy, seed = manifest["architecture"], manifest["strategy"], manifest["seed"]
        _seed(seed)
        if args.device.startswith("cuda"):
            torch.backends.cuda.matmul.allow_tf32 = bool(config.get("allow_tf32", False))
            torch.backends.cudnn.allow_tf32 = bool(config.get("allow_tf32", False))
        corrected_dir = args.recovered_root / run_dir.name
        recovered = pd.read_parquet(corrected_dir / "recovered.parquet")
        recovered["decision_time"] = pd.to_datetime(recovered.decision_time, utc=True)
        recovered["session_date"] = recovered.session_date.astype(str)
        for fold_name, fold in folds.items():
            targets = [[h] for h in HORIZONS] if strategy == "independent" else [list(HORIZONS)]
            for horizons in targets:
                suffix = "_".join(f"{h}m" for h in horizons)
                checkpoint = run_dir / "checkpoints" / f"{fold_name}_{arch}_{strategy}_{suffix}_refit_best.pt"
                payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
                if (payload.get("architecture"), payload.get("strategy"), payload.get("seed"),
                        payload.get("target_list")) != (arch, strategy, seed, horizons):
                    raise ValueError(f"Checkpoint identity mismatch: {checkpoint}")
                if payload.get("fold", fold_name) != fold_name or payload.get("snapshot_sha256", digest) != digest:
                    raise ValueError(f"Checkpoint lineage mismatch: {checkpoint}")
                normalizer = payload["normalizer"]
                validate_checkpoint_preprocessor(payload, columns, normalizer)
                norm_hash = normalizer_sha256(columns, normalizer)
                model = _new_model(
                    arch, strategy, input_size=len(columns) + 1,
                    hidden_size=config["hidden_size"], window_minutes=60,
                ).to(args.device)
                model.load_state_dict(payload["state_dict"], strict=True)
                output_targets = [f"y_{h}m" for h in horizons]
                values = {}
                for partition in ("train", "oof"):
                    dataset, windows = _build_dataset(
                        fold[partition], columns=columns,
                        anchor_targets=[f"y_{h}m" for h in HORIZONS],
                        output_targets=output_targets, normalizer=normalizer,
                        window_minutes=60, min_observed=48,
                    )
                    values[partition] = {
                        "evaluation": _evaluate(
                            model, DataLoader(dataset, batch_size=256, shuffle=False),
                            strategy=strategy, target_list=horizons,
                            device=torch.device(args.device),
                        ),
                        "anchors": windows.anchors,
                    }
                for horizon in horizons:
                    scale = f"{horizon}m"
                    train_eval = values["train"]["evaluation"][horizon]
                    oof_eval = values["oof"]["evaluation"][horizon]
                    train_metric = classification_metrics(train_eval["y_true"], train_eval["p_up"])
                    oof_metric = classification_metrics(oof_eval["y_true"], oof_eval["p_up"])
                    selected = recovered.loc[
                        recovered.fold.eq(fold_name) & recovered.scale.eq(scale)
                    ].copy()
                    anchors = values["oof"]["anchors"]
                    expected = pd.DataFrame({
                        "instrument": anchors.instrument.astype(str),
                        "session_date": anchors.session_date.astype(str),
                        "decision_time": pd.to_datetime(anchors.decision_time, utc=True),
                    })
                    selected_keys = selected[["instrument", "session_date", "decision_time"]].copy()
                    expected_keys = expected.copy()
                    if set(map(tuple, selected_keys.to_numpy())) != set(map(tuple, expected_keys.to_numpy())):
                        raise ValueError(f"OOF key mismatch in {run_dir.name}/{fold_name}/{scale}")
                    selected = selected.merge(expected.assign(_order=np.arange(len(expected))),
                                              on=["instrument", "session_date", "decision_time"],
                                              validate="one_to_one", how="inner").sort_values("_order")
                    if not np.array_equal(
                        selected.y_true_recovered.to_numpy(dtype=int), oof_eval["y_true"]
                    ):
                        raise ValueError(f"OOF labels mismatch in {run_dir.name}/{fold_name}/{scale}")
                    records.append({
                        "experiment_id": run_dir.name, "architecture": arch,
                        "strategy": strategy, "seed": seed, "fold": fold_name,
                        "horizon": scale, "n_train": len(train_eval["y_true"]),
                        "n_oof": len(oof_eval["y_true"]),
                        "train_sessions": int(values["train"]["anchors"].session_date.nunique()),
                        "oof_sessions": int(anchors.session_date.nunique()),
                        "train_mcc": train_metric["mcc"], "oof_mcc": oof_metric["mcc"],
                        "train_accuracy": train_metric["accuracy"], "oof_accuracy": oof_metric["accuracy"],
                        "train_macro_f1": train_metric["macro_f1"], "oof_macro_f1": oof_metric["macro_f1"],
                        "train_log_loss": train_metric["log_loss"], "oof_log_loss": oof_metric["log_loss"],
                        "train_brier": train_metric["brier"], "oof_brier": oof_metric["brier"],
                        "train_ece": train_metric["ece_10_bins"], "oof_ece": oof_metric["ece_10_bins"],
                        "gap_mcc": train_metric["mcc"] - oof_metric["mcc"],
                        "gap_accuracy": train_metric["accuracy"] - oof_metric["accuracy"],
                        "gap_macro_f1": train_metric["macro_f1"] - oof_metric["macro_f1"],
                        "gap_loss": oof_metric["log_loss"] - train_metric["log_loss"],
                        "gap_brier": oof_metric["brier"] - train_metric["brier"],
                        "gap_ece": oof_metric["ece_10_bins"] - train_metric["ece_10_bins"],
                        "normalizer_sha256": norm_hash,
                        "checkpoint_sha256": _sha(checkpoint), "snapshot_sha256": digest,
                    })
    args.output.mkdir(parents=True)
    table = pd.DataFrame(records)
    if len(table) != 192:
        raise ValueError(f"Expected 192 run-fold-horizon rows, got {len(table)}")
    table.to_csv(args.output / "neural_checkpoint_generalization.csv", index=False)
    (args.output / "manifest.json").write_text(json.dumps({
        "neural_run_count": len(neural_runs), "run_fold_horizon_rows": len(table),
        "snapshots_sha256": sorted(table.snapshot_sha256.unique().tolist()),
        "checkpoint_count": int(table.checkpoint_sha256.nunique()),
        "june_accessed": False, "training_performed": False,
        "interpretation": "Checkpoint-state in-sample metrics are descriptive; no universal gap threshold is applied.",
        "epoch_curves": "Not reconstructed; historical checkpoints do not preserve diagnostic states for every epoch.",
    }, indent=2))


if __name__ == "__main__":
    main()
