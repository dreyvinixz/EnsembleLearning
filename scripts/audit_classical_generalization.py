"""Measure in-sample versus OOF diagnostics from saved classical checkpoints."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from ensemble_learning.contracts import feature_columns, validate_sequence_frame
from ensemble_learning.sequences import build_causal_windows
from ensemble_learning.tracking import classification_metrics, walk_forward_folds
from ensemble_learning.validation import validate_feature_allowlist

MODELS = {"majority", "logreg", "random_forest", "hist_gradient_boosting", "xgboost"}
HORIZONS = (5, 10, 15)
KEYS = ["sample_id", "fold", "scale"]


def _sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--snapshot", type=Path, required=True)
    parser.add_argument("--results-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    digest = _sha(args.snapshot)
    raw = pd.read_csv(args.snapshot)
    frame = validate_sequence_frame(raw)
    if digest != "f9910726925950433c87ec8599f63ca5fa8726620aa28d2580b9dc7ade4069ff":
        raise ValueError("Only the audited WIN Jan-May snapshot is allowed")
    if not frame.session_date.between("2026-01-01", "2026-05-31").all():
        raise ValueError("June is reserved and must not be read")
    columns = feature_columns(frame)
    validate_feature_allowlist(columns, columns)
    folds = {fold["fold"]: fold for fold in walk_forward_folds(frame)}
    metric_rows, session_rows, run_ids = [], [], []
    for run_dir in sorted(args.results_root.iterdir()):
        manifest_path = run_dir / "manifest.json"
        if not manifest_path.is_file():
            continue
        manifest = json.loads(manifest_path.read_text())
        model_name = manifest.get("model")
        if model_name not in MODELS:
            continue
        if manifest.get("data_sha256") != digest or manifest.get("test_june_accessed") is not False:
            raise ValueError(f"Invalid source or holdout metadata in {run_dir.name}")
        saved = pd.read_parquet(run_dir / "predictions.parquet")
        saved["decision_time"] = pd.to_datetime(saved.decision_time, utc=True)
        run_ids.append(run_dir.name)
        for fold_name, fold in folds.items():
            train_windows = build_causal_windows(
                fold["train"], feature_columns=columns,
                target_columns=[f"y_{h}m" for h in HORIZONS],
            )
            oof_windows = build_causal_windows(
                fold["oof"], feature_columns=columns,
                target_columns=[f"y_{h}m" for h in HORIZONS],
            )
            train = train_windows.anchors
            oof = oof_windows.anchors
            if set(train.session_date.astype(str)) & set(oof.session_date.astype(str)):
                raise ValueError(f"Train/evaluation sessions overlap in {run_dir.name}/{fold_name}")
            for horizon in HORIZONS:
                scale, target = f"{horizon}m", f"y_{horizon}m"
                checkpoint = run_dir / "checkpoints" / f"{fold_name}_{scale}.joblib"
                if not checkpoint.is_file():
                    raise FileNotFoundError(checkpoint)
                model = joblib.load(checkpoint)
                y_train = train[target].to_numpy(dtype=int)
                p_train = model.predict_proba(train[columns])[:, 1]
                y_oof = oof[target].to_numpy(dtype=int)
                p_oof = model.predict_proba(oof[columns])[:, 1]
                original = saved.loc[saved.fold.eq(fold_name) & saved.scale.eq(scale)].copy()
                oof_key = oof.instrument.astype(str) + "|" + oof.decision_time.astype(str)
                expected_key = oof_key.to_numpy()
                actual_key = original.sample_id.astype(str).to_numpy()
                if len(actual_key) != len(expected_key) or set(actual_key) != set(expected_key):
                    raise ValueError(f"Saved OOF key mismatch in {run_dir.name}/{fold_name}/{scale}")
                p_saved = original.set_index("sample_id").loc[expected_key, "p_up"].to_numpy(float)
                y_saved = original.set_index("sample_id").loc[expected_key, "y_true"].to_numpy(int)
                if not np.array_equal(y_saved, y_oof) or not np.allclose(p_saved, p_oof, rtol=0, atol=1e-12):
                    raise ValueError(f"Saved classical inference reproduction failed: {run_dir.name}/{fold_name}/{scale}")
                train_metrics = classification_metrics(y_train, p_train)
                oof_metrics = classification_metrics(y_oof, p_oof)
                metric_rows.append({
                    "experiment_id": run_dir.name, "model": model_name,
                    "fold": fold_name, "horizon": scale, "seed": manifest.get("seed"),
                    "snapshot_sha256": digest, "n_train": len(train), "n_oof": len(oof),
                    "train_sessions": int(train.session_date.nunique()),
                    "oof_sessions": int(oof.session_date.nunique()),
                    **{f"train_{name}": train_metrics[name] for name in (
                        "mcc", "accuracy", "macro_f1", "log_loss", "brier", "ece_10_bins",
                        "support_by_class", "confusion_matrix",
                    )},
                    **{f"oof_{name}": oof_metrics[name] for name in (
                        "mcc", "accuracy", "macro_f1", "log_loss", "brier", "ece_10_bins",
                        "support_by_class", "confusion_matrix",
                    )},
                    "gap_mcc": train_metrics["mcc"] - oof_metrics["mcc"],
                    "gap_accuracy": train_metrics["accuracy"] - oof_metrics["accuracy"],
                    "gap_macro_f1": train_metrics["macro_f1"] - oof_metrics["macro_f1"],
                    "gap_loss": oof_metrics["log_loss"] - train_metrics["log_loss"],
                    "gap_brier": oof_metrics["brier"] - train_metrics["brier"],
                    "gap_ece": oof_metrics["ece_10_bins"] - train_metrics["ece_10_bins"],
                    "oof_reproduction_max_abs_error": float(np.max(np.abs(p_saved - p_oof))),
                })
                for partition, data, truth, probability in (
                    ("in_sample_training", train, y_train, p_train),
                    ("oof", oof, y_oof, p_oof),
                ):
                    temp = data[["session_date"]].copy()
                    temp["y_true"] = truth
                    temp["p_up"] = probability
                    for session, group in temp.groupby("session_date", sort=True):
                        session_rows.append({
                            "experiment_id": run_dir.name, "model": model_name,
                            "fold": fold_name, "horizon": scale,
                            "partition": partition, "session_date": str(session),
                            **classification_metrics(group.y_true, group.p_up),
                        })
    if len(run_ids) != 5 or len(set(run_ids)) != 5:
        raise ValueError(f"Expected five classical baselines; found {run_ids}")
    args.output.mkdir(parents=True)
    pd.DataFrame(metric_rows).to_csv(args.output / "classical_generalization_by_fold_horizon.csv", index=False)
    pd.DataFrame(session_rows).to_csv(args.output / "classical_generalization_by_session.csv", index=False)
    (args.output / "manifest.json").write_text(json.dumps({
        "classical_experiments": run_ids, "experiment_count": len(run_ids),
        "fold_horizon_rows": len(metric_rows), "snapshot_sha256": digest,
        "checkpoint_predictions_reproduced_atol": 1e-12,
        "metrics_are_in_sample_and_oof": True, "june_accessed": False,
        "interpretation": "In-sample metrics are descriptive and are not model-selection evidence.",
    }, indent=2))


if __name__ == "__main__":
    main()
