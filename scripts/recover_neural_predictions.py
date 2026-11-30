"""Recover development predictions from saved refit weights; never trains."""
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
    _fit_normalizer,
    _new_model,
    _seed,
    _training_validation_split,
    normalizer_sha256,
    validate_checkpoint_preprocessor,
)
from ensemble_learning.tracking import walk_forward_folds

KEYS = ["instrument", "session_date", "decision_time", "scale", "fold"]
TARGETS = ["y_5m", "y_10m", "y_15m"]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--snapshot", type=Path, required=True)
    parser.add_argument("--experiment", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    manifest = json.loads((args.experiment / "manifest.json").read_text())
    digest = hashlib.sha256(args.snapshot.read_bytes()).hexdigest()
    if manifest.get("data_sha256") != digest or manifest.get("test_june_accessed") is not False:
        raise ValueError("Snapshot hash or holdout policy mismatch")
    frame = validate_sequence_frame(pd.read_csv(args.snapshot))
    if not frame.session_date.between("2026-01-01", "2026-05-31").all():
        raise ValueError("Snapshot must be restricted to January–May")
    columns = feature_columns(frame)
    config = json.loads((args.experiment / "config.yaml").read_text())
    arch, strategy, seed = (manifest[k] for k in ("architecture", "strategy", "seed"))
    if (config.get("window_minutes") != 60
            or config.get("minimum_observed_candles") != 48):
        raise ValueError("Experiment window configuration is not the audited 60/48 protocol")
    if int(config.get("batch_size", -1)) != 256:
        raise ValueError("Experiment batch size differs from the frozen protocol")
    _seed(seed)
    if args.device.startswith("cuda"):
        torch.backends.cuda.matmul.allow_tf32 = bool(config["allow_tf32"])
        torch.backends.cudnn.allow_tf32 = bool(config["allow_tf32"])
    original = pd.read_parquet(args.experiment / "predictions.parquet")
    records = []
    checkpoint_hashes = {}
    normalizer_hashes = {}
    for fold in walk_forward_folds(frame):
        inner, _ = _training_validation_split(fold["train"], validation_fraction=0.2)
        old_normalizer = _fit_normalizer(inner, columns)
        targets = [[h] for h in (5, 10, 15)] if strategy == "independent" else [[5, 10, 15]]
        for horizons in targets:
            suffix = "_".join(f"{h}m" for h in horizons)
            checkpoint = args.experiment / "checkpoints" / f"{fold['fold']}_{arch}_{strategy}_{suffix}_refit_best.pt"
            payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
            if (payload.get("architecture"), payload.get("strategy"), payload.get("seed"), payload.get("target_list")) != (arch, strategy, seed, horizons):
                raise ValueError(f"Checkpoint identity mismatch: {checkpoint}")
            if payload.get("fold", fold["fold"]) != fold["fold"]:
                raise ValueError(f"Checkpoint fold mismatch: {checkpoint}")
            if payload.get("snapshot_sha256", digest) != digest:
                raise ValueError(f"Checkpoint snapshot mismatch: {checkpoint}")
            normalizer = payload["normalizer"]
            validate_checkpoint_preprocessor(payload, columns, normalizer)
            normalizer_hashes[checkpoint.name] = normalizer_sha256(columns, normalizer)
            model = _new_model(arch, strategy, input_size=len(columns) + 1,
                               hidden_size=config["hidden_size"], window_minutes=60).to(args.device)
            model.load_state_dict(payload["state_dict"], strict=True)
            output_targets = [f"y_{h}m" for h in horizons]
            predictions = {}
            for label, norm in (("old", old_normalizer), ("corrected", normalizer)):
                dataset, windows = _build_dataset(fold["oof"], columns=columns,
                    anchor_targets=TARGETS, output_targets=output_targets, normalizer=norm,
                    window_minutes=60, min_observed=48)
                predictions[label] = _evaluate(model, DataLoader(dataset, batch_size=256),
                    strategy=strategy, target_list=horizons, device=torch.device(args.device))
            for horizon in horizons:
                anchors = windows.anchors
                records.append(pd.DataFrame({"instrument": anchors.instrument, "session_date": anchors.session_date,
                    "decision_time": anchors.decision_time, "scale": f"{horizon}m", "fold": fold["fold"],
                    "y_true": predictions["old"][horizon]["y_true"],
                    "p_old_reproduced": predictions["old"][horizon]["p_up"],
                    "p_corrected": predictions["corrected"][horizon]["p_up"]}))
            checkpoint_hashes[checkpoint.name] = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    recovered = pd.concat(records, ignore_index=True)
    for df in (original, recovered):
        df["decision_time"] = pd.to_datetime(df.decision_time, utc=True)
        df["session_date"] = df.session_date.astype(str)
        if df.duplicated(KEYS).any():
            raise ValueError("Duplicate prediction keys")
    merged = original[KEYS + ["y_true", "p_up"]].merge(recovered, on=KEYS, how="outer", suffixes=("_original", "_recovered"), validate="one_to_one", indicator=True)
    if not merged._merge.eq("both").all() or not merged.y_true_original.eq(merged.y_true_recovered).all():
        raise ValueError("Prediction keys or targets differ")
    difference = np.abs(merged.p_up - merged.p_old_reproduced)
    # FP32 CUDA kernels can vary slightly between runs; fail closed beyond 1e-5.
    if difference.max() > 1e-5:
        raise ValueError(f"Original reproduction exceeds tolerance: max={difference.max()}")
    args.output.mkdir(parents=True)
    output_path = args.output / "recovered.parquet"
    merged.drop(columns="_merge").to_parquet(output_path, index=False)
    prediction_hash = hashlib.sha256(output_path.read_bytes()).hexdigest()
    (args.output / "manifest.json").write_text(json.dumps({
        "original_experiment": args.experiment.name,
        "snapshot_sha256": digest,
        "checkpoint_sha256": checkpoint_hashes,
        "normalizer_sha256": normalizer_hashes,
        "recovered_predictions_sha256": prediction_hash,
        "prediction_rows": len(merged),
        "prediction_keys": KEYS,
        "recovered_columns": ["p_old_reproduced", "p_corrected"],
        "original_reproduction_max_abs_error": float(difference.max()), "tolerance": 1e-5,
        "test_june_accessed": False, "trained": False,
    }, indent=2))


if __name__ == "__main__":
    main()
