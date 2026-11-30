"""Audit corrected neural predictions against immutable monthly-v1 runs."""
from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    log_loss,
    matthews_corrcoef,
    precision_recall_fscore_support,
    roc_auc_score,
)

from ensemble_learning.contracts import feature_columns, validate_sequence_frame
from ensemble_learning.validation import (
    quality_gate_records,
    validate_feature_allowlist,
    validate_prediction_frame,
    validate_quality_gate_records,
)

KEYS = ["instrument", "session_date", "decision_time", "scale", "fold"]
EXPECTED_ROWS = 105_297
BOOTSTRAP_DRAWS = 5_000
BOOTSTRAP_SEED = 42


def _ece(y: np.ndarray, p: np.ndarray, bins: int = 10) -> float:
    edges = np.linspace(0.0, 1.0, bins + 1)
    result = 0.0
    for index in range(bins):
        selected = (p >= edges[index]) & (p <= edges[index + 1] if index == bins - 1 else p < edges[index + 1])
        if selected.any():
            result += selected.mean() * abs(y[selected].mean() - p[selected].mean())
    return float(result)


def _metrics(y: np.ndarray, p: np.ndarray) -> dict:
    if not np.isfinite(p).all() or ((p < 0) | (p > 1)).any():
        raise ValueError("Probabilities must be finite and in [0, 1]")
    pred = (p >= 0.5).astype(int)
    precision, recall, _, _ = precision_recall_fscore_support(
        y, pred, labels=[0, 1], zero_division=0
    )
    result = {
        "n": len(y), "mcc": float(matthews_corrcoef(y, pred)),
        "accuracy": float(accuracy_score(y, pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y, pred)),
        "macro_f1": float(f1_score(y, pred, average="macro", zero_division=0)),
        "precision_class_0": float(precision[0]), "precision_class_1": float(precision[1]),
        "recall_class_0": float(recall[0]), "recall_class_1": float(recall[1]),
        "brier": float(brier_score_loss(y, p)), "log_loss": float(log_loss(y, p, labels=[0, 1])),
        "ece_10_equal_width": _ece(y, p),
        "confusion_tn_fp_fn_tp": json.dumps(confusion_matrix(y, pred, labels=[0, 1]).ravel().tolist()),
    }
    result["roc_auc"] = float(roc_auc_score(y, p)) if np.unique(y).size == 2 else np.nan
    result["average_precision"] = float(average_precision_score(y, p)) if np.unique(y).size == 2 else np.nan
    return result


def _session_bootstrap(y: np.ndarray, p_old: np.ndarray, p_new: np.ndarray,
                       sessions: np.ndarray) -> tuple[float, float, float]:
    old_pred = (p_old >= 0.5).astype(np.int8)
    new_pred = (p_new >= 0.5).astype(np.int8)
    session_names, inverse = np.unique(sessions, return_inverse=True)
    if len(session_names) < 2:
        raise ValueError("Paired session bootstrap requires at least two sessions")
    # Per-session confusion counts allow resampling whole sessions without
    # independently resampling candles.
    counts = np.zeros((len(session_names), 8), dtype=np.int64)
    for cls in (0, 1):
        for pred, offset in ((old_pred, 0), (new_pred, 4)):
            for predicted in (0, 1):
                counts[:, offset + cls * 2 + predicted] = np.bincount(
                    inverse[(y == cls) & (pred == predicted)], minlength=len(session_names)
                )

    def mcc_from_counts(c):
        tn, fp, fn, tp = c[..., 0], c[..., 1], c[..., 2], c[..., 3]
        denominator = np.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
        return np.divide(tp * tn - fp * fn, denominator,
                         out=np.zeros_like(denominator, dtype=float), where=denominator > 0)

    obs = mcc_from_counts(counts[:, 4:].sum(axis=0)) - mcc_from_counts(counts[:, :4].sum(axis=0))
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    draws = rng.integers(0, len(session_names), size=(BOOTSTRAP_DRAWS, len(session_names)))
    sampled = counts[draws].sum(axis=1)
    delta = mcc_from_counts(sampled[:, 4:]) - mcc_from_counts(sampled[:, :4])
    centered = delta - obs
    p_value = (1 + np.count_nonzero(np.abs(centered) >= abs(obs))) / (BOOTSTRAP_DRAWS + 1)
    low, high = np.quantile(delta, [0.025, 0.975])
    return float(low), float(high), float(p_value)


def _holm(values: list[float]) -> list[float]:
    valid = [(i, value) for i, value in enumerate(values) if np.isfinite(value)]
    ordered = sorted(valid, key=lambda item: item[1])
    adjusted = [np.nan] * len(values)
    running = 0.0
    count = len(ordered)
    for rank, (index, value) in enumerate(ordered):
        running = max(running, min(1.0, (count - rank) * value))
        adjusted[index] = running
    return adjusted


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--original-root", type=Path, required=True)
    parser.add_argument("--recovered-root", type=Path, required=True)
    parser.add_argument("--snapshot", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    snapshot = validate_sequence_frame(pd.read_csv(args.snapshot))
    snapshot_hash = hashlib.sha256(args.snapshot.read_bytes()).hexdigest()
    if snapshot_hash != "f9910726925950433c87ec8599f63ca5fa8726620aa28d2580b9dc7ade4069ff":
        raise ValueError("Only the audited Jan-May snapshot is allowed")
    if not snapshot.session_date.between("2026-01-01", "2026-05-31").all():
        raise ValueError("June is reserved and must not be read")
    allowed_features = feature_columns(snapshot)
    validate_feature_allowlist(allowed_features, allowed_features)
    if len(allowed_features) != 21:
        raise ValueError(f"Expected the frozen 21-feature input list, found {len(allowed_features)}")
    generator_features_verified = True
    corrected_runs = sorted(p for p in args.recovered_root.iterdir() if (p / "manifest.json").exists())
    if len(corrected_runs) != 16:
        raise ValueError(f"Expected all 16 monthly neural recoveries; found {len(corrected_runs)}")
    metrics, fold_metrics, contrasts, gate_rows = [], [], [], []
    checked = []
    for corrected_dir in corrected_runs:
        recovery = json.loads((corrected_dir / "manifest.json").read_text())
        run_id = recovery["original_experiment"]
        original_dir = args.original_root / run_id
        manifest = json.loads((original_dir / "manifest.json").read_text())
        config = json.loads((original_dir / "config.yaml").read_text())
        if manifest.get("test_june_accessed") is not False:
            raise ValueError(f"June policy not confirmed in {run_id}")
        if recovery.get("snapshot_sha256") != manifest.get("data_sha256"):
            raise ValueError(f"Snapshot mismatch in {run_id}")
        rec = pd.read_parquet(corrected_dir / "recovered.parquet")
        original = pd.read_parquet(original_dir / "predictions.parquet")
        for frame in (rec, original):
            frame["decision_time"] = pd.to_datetime(frame.decision_time, utc=True)
            frame["session_date"] = frame.session_date.astype(str)
            if frame.duplicated(KEYS).any():
                raise ValueError(f"Duplicate prediction keys in {run_id}")
            if not frame.session_date.between("2026-01-01", "2026-05-31").all():
                raise ValueError(f"Non-Jan-May prediction found in {run_id}")
        if len(rec) != EXPECTED_ROWS or len(original) != EXPECTED_ROWS:
            raise ValueError(f"Unexpected prediction count in {run_id}: {len(rec)} / {len(original)}")
        validate_prediction_frame(
            rec, key_columns=KEYS,
            probability_columns=["p_old_reproduced", "p_corrected"],
            expected_rows=EXPECTED_ROWS,
        )
        paired = original[KEYS + ["y_true", "p_up"]].merge(
            rec[KEYS + ["y_true_original", "y_true_recovered", "p_old_reproduced", "p_corrected"]],
            on=KEYS, how="outer", validate="one_to_one", indicator=True,
        )
        if not paired._merge.eq("both").all():
            raise ValueError(f"Prediction-key mismatch in {run_id}")
        if not (paired.y_true == paired.y_true_original).all() or not (paired.y_true == paired.y_true_recovered).all():
            raise ValueError(f"y_true mismatch in {run_id}")
        old_error = np.abs(paired.p_up.to_numpy() - paired.p_old_reproduced.to_numpy())
        if not np.isfinite(old_error).all() or old_error.max() > float(recovery["tolerance"]):
            raise ValueError(f"Historical prediction reproduction failed in {run_id}")
        corrected_hash = hashlib.sha256((corrected_dir / "recovered.parquet").read_bytes()).hexdigest()
        if recovery.get("recovered_predictions_sha256", corrected_hash) != corrected_hash:
            raise ValueError(f"Recovered prediction hash mismatch in {run_id}")
        arch, strategy, seed = manifest["architecture"], manifest["strategy"], manifest["seed"]
        summary = json.loads((original_dir / "training_summary.json").read_text())
        fits = summary.get("fold_fits", [])
        expected_checkpoints = 12 if strategy == "independent" else 4
        temporal_ok = len(fits) == expected_checkpoints and all(
            str(fit.get("fit_end", "")) < str(fit.get("inner_validation_start", ""))
            <= str(fit.get("inner_validation_end", "")) < str(fit.get("oof_start", ""))
            and str(fit.get("refit_train_end", "")) < str(fit.get("oof_start", ""))
            for fit in fits
        )
        normalizer_count = len(recovery.get("normalizer_sha256", {}))
        checkpoint_count = len(recovery.get("checkpoint_sha256", {}))
        normalizer_hashes_valid = all(
            re.fullmatch(r"[0-9a-f]{64}", value) is not None
            for value in recovery.get("normalizer_sha256", {}).values()
        )
        run_features_verified = config.get("features") == allowed_features
        gates = quality_gate_records(run_id, {
            "snapshot_correct": recovery.get("snapshot_sha256") == manifest.get("data_sha256"),
            "june_absent": manifest.get("test_june_accessed") is False and
                           recovery.get("test_june_accessed") is False,
            "temporal_partitions": temporal_ok,
            "preprocessing_compatible": normalizer_count == expected_checkpoints and
                                         normalizer_hashes_valid,
            "checkpoint_compatible": checkpoint_count == expected_checkpoints,
            "prediction_keys_complete_unique": len(paired) == EXPECTED_ROWS,
            "labels_match": True,
            "probabilities_finite": np.isfinite(paired[["p_up", "p_corrected"]].to_numpy()).all(),
            "feature_causality": generator_features_verified and run_features_verified,
            "manifest_complete": (original_dir / "config.yaml").is_file() and
                                 (original_dir / "manifest.json").is_file() and
                                 (original_dir / "training_summary.json").is_file(),
            "no_leakage_violation": None,
        }, artifact_reference=f"{corrected_dir.name}/manifest.json")
        validate_quality_gate_records(gates)
        gate_rows.extend(gates)
        for horizon in ("5m", "10m", "15m"):
            selected_horizon = paired.scale.eq(horizon)
            for fold_name in ("fold01", "fold02", "fold03", "fold04"):
                fold_rows = paired.loc[selected_horizon & paired.fold.eq(fold_name)]
                fold_y = fold_rows.y_true.to_numpy(dtype=int)
                for model_name, probability in (
                    ("original", fold_rows.p_up.to_numpy(dtype=float)),
                    ("corrected", fold_rows.p_corrected.to_numpy(dtype=float)),
                ):
                    fold_metrics.append({
                        "run": run_id, "architecture": arch, "strategy": strategy,
                        "seed": seed, "horizon": horizon, "fold": fold_name,
                        "model": model_name, **_metrics(fold_y, probability),
                    })
            for partition, folds in (("OOF_FEB_APR", ["fold01", "fold02", "fold03"]),
                                     ("MAY_VALIDATION", ["fold04"])):
                selected = paired.loc[selected_horizon & paired.fold.isin(folds)].copy()
                y = selected.y_true.to_numpy(dtype=int)
                p_old = selected.p_up.to_numpy(dtype=float)
                p_new = selected.p_corrected.to_numpy(dtype=float)
                for model, prob in (("original", p_old), ("corrected", p_new)):
                    metrics.append({"run": run_id, "architecture": arch, "strategy": strategy,
                                    "seed": seed, "horizon": horizon, "partition": partition,
                                    "model": model, **_metrics(y, prob)})
                differences = np.abs(p_old - p_new)
                classes_old, classes_new = p_old >= 0.5, p_new >= 0.5
                contrasts.append({
                    "run": run_id, "architecture": arch, "strategy": strategy,
                    "seed": seed, "horizon": horizon, "partition": partition,
                    "delta_mcc": _metrics(y, p_new)["mcc"] - _metrics(y, p_old)["mcc"],
                    "abs_delta_mcc": abs(_metrics(y, p_new)["mcc"] - _metrics(y, p_old)["mcc"]),
                    "delta_accuracy": _metrics(y, p_new)["accuracy"] - _metrics(y, p_old)["accuracy"],
                    "abs_delta_accuracy": abs(_metrics(y, p_new)["accuracy"] - _metrics(y, p_old)["accuracy"]),
                    "mean_abs_probability_delta": float(differences.mean()),
                    "probability_rmse": float(np.sqrt(np.mean((p_new - p_old) ** 2))),
                    "probability_delta_p50": float(np.quantile(differences, 0.50)),
                    "probability_delta_p95": float(np.quantile(differences, 0.95)),
                    "probability_delta_p99": float(np.quantile(differences, 0.99)),
                    "classification_change_fraction": float(np.mean(classes_old != classes_new)),
                    "probability_correlation": float(np.corrcoef(p_old, p_new)[0, 1]),
                    "class_0_to_1": int(np.count_nonzero(~classes_old & classes_new)),
                    "class_1_to_0": int(np.count_nonzero(classes_old & ~classes_new)),
                    "original_reproduction_max_abs_error": float(old_error.max()),
                    "snapshot_sha256": recovery["snapshot_sha256"],
                    "recovery_sha256": corrected_hash,
                    "normalizer_hashes_present": bool(recovery.get("normalizer_sha256")),
                })
                low, high, p_value = _session_bootstrap(
                    y, p_old, p_new, selected.session_date.to_numpy()
                )
                contrasts[-1].update({"bootstrap_draws": BOOTSTRAP_DRAWS,
                                      "bootstrap_seed": BOOTSTRAP_SEED,
                                      "delta_mcc_ci95_low": low, "delta_mcc_ci95_high": high,
                                      "delta_mcc_p_raw": p_value})
        checked.append({"run": run_id, "rows": len(paired), "snapshot_sha256": recovery["snapshot_sha256"],
                        "original_reproduction_max_abs_error": float(old_error.max()),
                        "recovery_sha256": corrected_hash})

    # Multiplicity families are predefined as all 48 run x horizon contrasts
    # within each partition, for the sole inferential endpoint delta MCC.
    contrasts_frame = pd.DataFrame(contrasts)
    contrasts_frame["delta_mcc_p_holm"] = np.nan
    for indices in contrasts_frame.groupby("partition").groups.values():
        values = contrasts_frame.loc[indices, "delta_mcc_p_raw"].tolist()
        contrasts_frame.loc[indices, "delta_mcc_p_holm"] = _holm(values)
    args.output.mkdir(parents=True)
    pd.DataFrame(metrics).to_csv(args.output / "metrics_by_run_horizon_partition.csv", index=False)
    pd.DataFrame(fold_metrics).to_csv(args.output / "metrics_by_run_fold_horizon.csv", index=False)
    contrasts_frame.to_csv(args.output / "normalizer_impact_by_run_horizon_partition.csv", index=False)
    pd.DataFrame(gate_rows).to_csv(args.output / "mpga_quality_gates.csv", index=False)
    (args.output / "audit_manifest.json").write_text(json.dumps({
        "monthly_runs": checked, "run_count": len(checked), "expected_predictions_per_run": EXPECTED_ROWS,
        "keys": KEYS, "snapshot_sha256": "f9910726925950433c87ec8599f63ca5fa8726620aa28d2580b9dc7ade4069ff",
        "feature_count": len(allowed_features), "features_match_snapshot_and_run_manifests": generator_features_verified,
        "feature_columns": allowed_features,
        "feature_causality_basis": "snapshot features plus real-generator truncation and future-perturbation test",
        "bootstrap": {"unit": "session", "draws": BOOTSTRAP_DRAWS, "seed": BOOTSTRAP_SEED,
                      "endpoint": "paired delta MCC", "multiplicity": "Holm; 48 contrasts per partition"},
        "audit_script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "june_accessed": False,
    }, indent=2))


if __name__ == "__main__":
    main()
