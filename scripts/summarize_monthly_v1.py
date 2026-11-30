"""Recompute and summarize the corrected 21-method Jan-May development matrix."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from validate_monthly_predictions import SHA256, expected_predictions

from ensemble_learning.pairing import KEYS, paired_metrics
from ensemble_learning.tracking import classification_metrics

CLASSICAL_MODELS = {"majority", "logreg", "random_forest", "hist_gradient_boosting", "xgboost"}
ARCHITECTURES = {"mlp", "cnn1d", "lstm", "gru"}
STRATEGIES = {"independent", "mtl"}
SEEDS = {42, 43}
METRICS = (
    "mcc",
    "accuracy",
    "balanced_accuracy",
    "macro_f1",
    "roc_auc",
    "average_precision",
    "brier",
    "log_loss",
    "ece_10_bins",
)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def discover_experiments(classical_root: Path, neural_root: Path) -> list[tuple[Path, dict, str]]:
    found = []
    seen_classical = set()
    for path in sorted(classical_root.iterdir()):
        manifest_path = path / "manifest.json"
        if not manifest_path.is_file():
            continue
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        model = manifest.get("model")
        if model in CLASSICAL_MODELS:
            if model in seen_classical:
                raise ValueError(f"Duplicate classical model: {model}")
            seen_classical.add(model)
            found.append((path, manifest, model))
    if seen_classical != CLASSICAL_MODELS:
        raise ValueError(f"Classical matrix mismatch: {sorted(seen_classical)}")

    neural_identities = set()
    for path in sorted(neural_root.iterdir()):
        manifest_path = path / "manifest.json"
        if not manifest_path.is_file():
            continue
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        architecture, strategy, seed = (
            manifest.get("architecture"),
            manifest.get("strategy"),
            manifest.get("seed"),
        )
        if architecture in ARCHITECTURES and strategy in STRATEGIES and seed in SEEDS:
            identity = (architecture, strategy, seed)
            if identity in neural_identities:
                raise ValueError(f"Duplicate neural experiment: {identity}")
            if manifest.get("data_sha256") != SHA256:
                raise ValueError(f"Neural run uses the wrong snapshot: {path}")
            if manifest.get("test_june_accessed") is not False:
                raise ValueError(f"Neural run does not verify June exclusion: {path}")
            neural_identities.add(identity)
            found.append((path, manifest, f"{architecture}_{strategy}_seed{seed}"))
    expected_neural = {
        (architecture, strategy, seed)
        for architecture in ARCHITECTURES
        for strategy in STRATEGIES
        for seed in SEEDS
    }
    if neural_identities != expected_neural:
        raise ValueError(
            f"Neural matrix mismatch: missing={sorted(expected_neural - neural_identities)}"
        )
    if len(found) != 21:
        raise ValueError(f"Expected 21 methods, found {len(found)}")
    return found


def _compare_stored_metrics(path: Path, recomputed: pd.DataFrame, tolerance: float) -> list[dict]:
    stored_path = path / "metrics_by_fold_horizon.csv"
    if not stored_path.is_file():
        return [{"experiment": path.name, "status": "MISSING_STORED_METRICS", "field": None}]
    stored = pd.read_csv(stored_path)
    diffs = []
    for row in recomputed.itertuples(index=False):
        found = stored.loc[
            (stored.fold.astype(str) == str(row.fold))
            & (stored.scale.astype(str) == str(row.scale))
        ]
        if len(found) != 1:
            diffs.append(
                {
                    "experiment": path.name,
                    "fold": row.fold,
                    "scale": row.scale,
                    "status": "STORED_ROW_MISSING_OR_DUPLICATE",
                    "field": None,
                }
            )
            continue
        existing = found.iloc[0]
        for metric in METRICS:
            if metric not in stored.columns:
                continue
            old, new = existing[metric], getattr(row, metric)
            if pd.isna(old) and pd.isna(new):
                delta, status = None, "MATCH"
            elif pd.isna(old) or pd.isna(new):
                delta, status = None, "DIFFERENT_MISSINGNESS"
            else:
                delta = float(new - old)
                status = (
                    "MATCH"
                    if np.isclose(float(new), float(old), atol=tolerance, rtol=0)
                    else "DIFFERENCE"
                )
            diffs.append(
                {
                    "experiment": path.name,
                    "fold": row.fold,
                    "scale": row.scale,
                    "field": metric,
                    "stored": old,
                    "recomputed": new,
                    "difference_recomputed_minus_stored": delta,
                    "status": status,
                }
            )
    return diffs


def _plot_curves(curves: pd.DataFrame, output: Path, horizon: str, metric: str) -> None:
    fig, axes = plt.subplots(4, 2, figsize=(13, 14), sharex=True)
    for row_index, architecture in enumerate(("mlp", "cnn1d", "lstm", "gru")):
        for col_index, strategy in enumerate(("independent", "mtl")):
            ax = axes[row_index, col_index]
            part = curves.loc[
                curves.architecture.eq(architecture)
                & curves.strategy.eq(strategy)
                & curves.horizon.eq(horizon)
            ]
            for seed in (42, 43):
                seed_rows = part.loc[part.seed.eq(seed)].sort_values("epoch")
                if seed_rows.empty:
                    continue
                train_col = "diagnostic_train_loss" if metric == "loss" else "train_mcc"
                validation_col = (
                    "diagnostic_validation_loss" if metric == "loss" else "validation_mcc"
                )
                ax.plot(
                    seed_rows.epoch,
                    seed_rows[train_col],
                    marker="o",
                    linestyle="-",
                    label=f"seed {seed} train; fold n={seed_rows.n_folds.min()}–{seed_rows.n_folds.max()}",
                )
                ax.plot(
                    seed_rows.epoch,
                    seed_rows[validation_col],
                    marker="s",
                    linestyle="--",
                    label=f"seed {seed} validation; fold n={seed_rows.n_folds.min()}–{seed_rows.n_folds.max()}",
                )
            ax.set_title(f"{architecture.upper()} — {strategy}", loc="left")
            ax.set_ylabel("Diagnostic loss" if metric == "loss" else "MCC")
            ax.grid(alpha=0.25)
            ax.legend(fontsize=7)
    for ax in axes[-1, :]:
        ax.set_xlabel("Epoch selected by inner chronological early stopping")
    fig.suptitle(
        f"WIN monthly v1 — {metric} diagnostics, {horizon}; mean across folds; support varies by epoch\n"
        "Exploratory; internal train and validation partitions; no May/June selection",
        fontsize=12,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    stem = f"diagnostic_{metric}_{horizon}"
    fig.savefig(output / f"{stem}.png", dpi=200)
    fig.savefig(output / f"{stem}.pdf")
    plt.close(fig)


def summarize(
    snapshot: Path,
    classical_root: Path,
    neural_root: Path,
    output: Path,
    *,
    tolerance: float = 1e-12,
) -> Path:
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite {output}")
    expected = expected_predictions(snapshot)
    if len(expected) != 105297 or expected.duplicated(KEYS).any():
        raise ValueError("Approved snapshot did not produce 105,297 unique expected keys")
    discovered = discover_experiments(classical_root, neural_root)
    metric_rows, session_rows, all_history, stored_diffs = [], [], [], []
    for path, manifest, method in discovered:
        predictions_path = path / "predictions.parquet"
        if not predictions_path.is_file():
            raise FileNotFoundError(predictions_path)
        predictions = pd.read_parquet(predictions_path)
        paired, _ = paired_metrics(expected, predictions)
        if len(paired) != 105297:
            raise ValueError(f"{method}: incomplete prediction population ({len(paired)})")
        frame = paired[KEYS + ["y_true_left", "p_up_right"]].rename(
            columns={"y_true_left": "y_true", "p_up_right": "p_up"}
        )
        for (fold, scale), group in frame.groupby(["fold", "scale"], sort=True):
            period = "validation_may" if fold == "fold04" else "oof_feb_apr"
            record = {
                "method": method,
                "experiment_id": path.name,
                "architecture": manifest.get("architecture", "classical"),
                "strategy": manifest.get("strategy", "classical"),
                "seed": manifest.get("seed"),
                "fold": fold,
                "period": period,
                "horizon": scale,
                "n": len(group),
                "n_sessions": group.session_date.nunique(),
                **classification_metrics(group.y_true, group.p_up),
            }
            metric_rows.append(record)
            for session, session_frame in group.groupby("session_date", sort=True):
                session_rows.append(
                    {
                        "method": method,
                        "experiment_id": path.name,
                        "architecture": record["architecture"],
                        "strategy": record["strategy"],
                        "seed": record["seed"],
                        "fold": fold,
                        "period": period,
                        "horizon": scale,
                        "session_date": session,
                        **classification_metrics(session_frame.y_true, session_frame.p_up),
                    }
                )
        saved_rows = []
        stored = path / "metrics_by_fold_horizon.csv"
        if stored.is_file():
            for (fold, scale), group in frame.groupby(["fold", "scale"], sort=True):
                saved_rows.append(
                    {
                        "fold": fold,
                        "scale": scale,
                        **classification_metrics(group.y_true, group.p_up),
                    }
                )
            stored_diffs.extend(_compare_stored_metrics(path, pd.DataFrame(saved_rows), tolerance))
        else:
            stored_diffs.append(
                {"experiment": path.name, "status": "MISSING_STORED_METRICS", "field": None}
            )
        history_path = path / "training_history.csv"
        if history_path.is_file() and manifest.get("architecture") in ARCHITECTURES:
            history = pd.read_csv(history_path)
            if {
                "experiment_id",
                "architecture",
                "strategy",
                "seed",
                "fold",
                "horizon",
                "epoch",
                "phase",
            } - set(history):
                raise ValueError(f"{method}: incomplete training-history identifiers")
            for column in (
                "diagnostic_train_loss",
                "diagnostic_validation_loss",
                "train_mcc",
                "validation_mcc",
            ):
                if column not in history:
                    raise ValueError(f"{method}: missing per-epoch diagnostic {column}")
            history["method"] = method
            all_history.append(history)

    metrics = pd.DataFrame(metric_rows)
    if len(metrics) != 21 * 4 * 3:
        raise ValueError(f"Unexpected fold/horizon metric row count: {len(metrics)}")
    history = pd.concat(all_history, ignore_index=True)
    history["horizon"] = history.horizon.astype(str).map(
        lambda value: value if value.endswith("m") else f"{value}m"
    )
    epoch_history = history.loc[
        history.phase.eq("inner_early_stopping")
        & history.diagnostic_train_loss.notna()
        & history.diagnostic_validation_loss.notna()
    ].copy()
    curve_keys = ["architecture", "strategy", "seed", "horizon", "epoch"]
    curves = epoch_history.groupby(curve_keys, as_index=False).agg(
        n_folds=("fold", "nunique"),
        n_train_min=("n_train", "min"),
        n_train_max=("n_train", "max"),
        n_validation_min=("n_validation", "min"),
        n_validation_max=("n_validation", "max"),
        diagnostic_train_loss=("diagnostic_train_loss", "mean"),
        diagnostic_validation_loss=("diagnostic_validation_loss", "mean"),
        optimization_train_loss=("optimization_train_loss", "mean"),
        train_mcc=("train_mcc", "mean"),
        validation_mcc=("validation_mcc", "mean"),
        train_accuracy=("train_accuracy", "mean"),
        validation_accuracy=("validation_accuracy", "mean"),
        train_macro_f1=("train_macro_f1", "mean"),
        validation_macro_f1=("validation_macro_f1", "mean"),
        train_log_loss=("train_log_loss", "mean"),
        validation_log_loss=("validation_log_loss", "mean"),
        train_brier=("train_brier", "mean"),
        validation_brier=("validation_brier", "mean"),
        generalization_gap_mcc=("generalization_gap_mcc", "mean"),
        generalization_gap_accuracy=("generalization_gap_accuracy", "mean"),
        generalization_gap_loss=("generalization_gap_loss", "mean"),
    )
    output.mkdir(parents=True, exist_ok=False)
    metrics.to_csv(output / "metrics_recalculated_by_fold_horizon.csv", index=False)
    pd.DataFrame(session_rows).to_csv(output / "metrics_recalculated_by_session.csv", index=False)
    history.to_csv(output / "training_history_all.csv", index=False)
    curves.to_csv(output / "diagnostic_curves_by_epoch.csv", index=False)
    pd.DataFrame(stored_diffs).to_csv(output / "stored_vs_recalculated_metrics.csv", index=False)
    for horizon in ("5m", "10m", "15m"):
        _plot_curves(curves, output, horizon, "loss")
        _plot_curves(curves, output, horizon, "mcc")
    manifest = {
        "snapshot_sha256": SHA256,
        "experiment_count": len(discovered),
        "classical_count": 5,
        "neural_diagnostic_count": 16,
        "expected_predictions_per_experiment": 105297,
        "evaluation_partitions": {"oof": "fold01-fold03; February-April", "may": "fold04"},
        "june_accessed": False,
        "contains_individual_predictions": False,
        "metrics_recomputed_from_predictions": True,
        "stored_metric_tolerance": tolerance,
        "stored_metric_match_count": sum(row.get("status") == "MATCH" for row in stored_diffs),
        "stored_metric_difference_count": sum(
            row.get("status") == "DIFFERENCE" for row in stored_diffs
        ),
        "diagnostic_history_rows": len(history),
        "inner_epoch_diagnostic_rows": len(epoch_history),
        "curve_summary_rows": len(curves),
        "curve_aggregation": "arithmetic mean across available fold-level diagnostics per architecture/strategy/seed/horizon/epoch; n_folds retained; no missing epochs imputed",
        "optimization_loss_separate_from_diagnostic_loss": True,
        "methods": [method for _, _, method in discovered],
        "interpretation": "Descriptive development diagnostics; not confirmatory and not PnL evidence.",
    }
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshot", type=Path, required=True)
    parser.add_argument("--classical-results", type=Path, required=True)
    parser.add_argument("--diagnostic-neural-results", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--tolerance", type=float, default=1e-12)
    args = parser.parse_args()
    print(
        summarize(
            args.snapshot,
            args.classical_results,
            args.diagnostic_neural_results,
            args.output,
            tolerance=args.tolerance,
        )
    )


if __name__ == "__main__":
    main()
