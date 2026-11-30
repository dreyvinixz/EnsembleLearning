"""Combine the five classical baselines with corrected neural run metrics."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

CLASSICAL_MODELS = {
    "majority", "logreg", "random_forest", "hist_gradient_boosting", "xgboost",
}
NEURAL_ARCHITECTURES = {"mlp", "cnn1d", "lstm", "gru"}
EVALUATION_MAP = {
    "development_oof_feb_apr": "OOF_FEB_APR",
    "may_validation": "MAY_VALIDATION",
}


def _binary_pair(value):
    parsed = json.loads(value) if isinstance(value, str) else value
    if len(parsed) != 2:
        raise ValueError("Expected two class-specific metric values")
    return parsed


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--original-root", type=Path, required=True)
    parser.add_argument("--impact-table", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    baselines, neural_runs = [], set()
    rows = []
    for run_dir in sorted(args.original_root.iterdir()):
        manifest_path = run_dir / "manifest.json"
        metrics_path = run_dir / "metrics_by_horizon.csv"
        if not manifest_path.is_file() or not metrics_path.is_file():
            continue
        manifest = json.loads(manifest_path.read_text())
        if manifest.get("model") in CLASSICAL_MODELS:
            model = manifest["model"]
            baselines.append(model)
            metrics = pd.read_csv(metrics_path)
            if not metrics.evaluation_set.isin(EVALUATION_MAP).all():
                raise ValueError(f"Unknown evaluation partition in {run_dir}")
            for record in metrics.to_dict("records"):
                precision, recall, confusion = map(
                    _binary_pair,
                    (record["precision_by_class"], record["recall_by_class"], record["confusion_matrix"]),
                )
                rows.append({
                    "experiment_id": run_dir.name, "model_id": model,
                    "model_family": "classical", "state": "unchanged",
                    "architecture": model, "strategy": "classical", "seed": manifest.get("seed"),
                    "horizon": record["scale"],
                    "partition": EVALUATION_MAP[record["evaluation_set"]],
                    "n": record["n"], "mcc": record["mcc"], "accuracy": record["accuracy"],
                    "balanced_accuracy": record["balanced_accuracy"],
                    "macro_f1": record["macro_f1"], "precision_class_0": precision[0],
                    "precision_class_1": precision[1], "recall_class_0": recall[0],
                    "recall_class_1": recall[1], "roc_auc": record["roc_auc"],
                    "average_precision": record["average_precision"], "brier": record["brier"],
                    "log_loss": record["log_loss"], "ece": record["ece_10_bins"],
                    "confusion_tn_fp_fn_tp": json.dumps(confusion),
                    "source_manifest": f"{run_dir.name}/manifest.json",
                })
        elif manifest.get("architecture") in NEURAL_ARCHITECTURES and manifest.get("strategy") in {"independent", "mtl"}:
            neural_runs.add(run_dir.name)
    if sorted(baselines) != sorted(CLASSICAL_MODELS):
        raise ValueError(f"Expected five distinct classical baselines, found {sorted(baselines)}")
    if len(neural_runs) != 16:
        raise ValueError(f"Expected 16 neural experiments in original root, found {len(neural_runs)}")

    impact = pd.read_csv(args.impact_table)
    neural_metrics = impact.loc[impact.model.isin({"original", "corrected"})]
    if neural_metrics.run.nunique() != 16 or len(neural_metrics) != 192:
        raise ValueError("Neural metrics do not cover 16 runs x 3 horizons x 2 partitions x 2 states")
    for record in neural_metrics.to_dict("records"):
        model_id = f"{record['architecture']}_{record['strategy']}_seed{record['seed']}"
        rows.append({
            "experiment_id": record["run"], "model_id": model_id,
            "model_family": "neural",
            "state": "pre_correction" if record["model"] == "original" else "normalizer_corrected",
            "architecture": record["architecture"], "strategy": record["strategy"],
            "seed": record["seed"], "horizon": record["horizon"],
            "partition": record["partition"], "n": record["n"],
            "mcc": record["mcc"], "accuracy": record["accuracy"],
            "balanced_accuracy": record["balanced_accuracy"], "macro_f1": record["macro_f1"],
            "precision_class_0": record["precision_class_0"],
            "precision_class_1": record["precision_class_1"],
            "recall_class_0": record["recall_class_0"],
            "recall_class_1": record["recall_class_1"], "roc_auc": record["roc_auc"],
            "average_precision": record["average_precision"], "brier": record["brier"],
            "log_loss": record["log_loss"], "ece": record["ece_10_equal_width"],
            "confusion_tn_fp_fn_tp": record["confusion_tn_fp_fn_tp"],
            "source_manifest": f"{record['run']}/manifest.json",
        })
    matrix = pd.DataFrame(rows)
    if matrix.model_id.nunique() != 21 or len(matrix) != 222:
        raise ValueError(f"Unexpected 21-experiment matrix size: {matrix.model_id.nunique()} / {len(matrix)}")
    args.output.mkdir(parents=True)
    matrix.to_csv(args.output / "metrics_matrix_21_experiments.csv", index=False)
    network_summary = (
        matrix.loc[matrix.model_family.eq("neural") & matrix.state.eq("normalizer_corrected")]
        .groupby(["architecture", "strategy", "horizon", "partition"], as_index=False)
        .agg(seed_count=("seed", "nunique"), mcc_mean=("mcc", "mean"), mcc_sd=("mcc", "std"),
             accuracy_mean=("accuracy", "mean"), accuracy_sd=("accuracy", "std"),
             macro_f1_mean=("macro_f1", "mean"), brier_mean=("brier", "mean"),
             log_loss_mean=("log_loss", "mean"), ece_mean=("ece", "mean"))
    )
    if not network_summary.seed_count.eq(2).all():
        raise ValueError("Each neural configuration must contain both original seeds")
    network_summary.to_csv(args.output / "corrected_neural_seed_summary.csv", index=False)
    (args.output / "matrix_manifest.json").write_text(json.dumps({
        "classical_baselines": sorted(CLASSICAL_MODELS), "classical_count": len(set(baselines)),
        "neural_run_count": len(neural_runs), "unique_experiment_count": matrix.experiment_id.nunique(),
        "unique_method_count": matrix.model_id.nunique(), "rows": len(matrix),
        "states": {"classical": "unchanged from monthly-v1", "neural": "corrected recovered predictions"},
        "partitions": list(EVALUATION_MAP.values()), "june_accessed": False,
    }, indent=2))


if __name__ == "__main__":
    main()
