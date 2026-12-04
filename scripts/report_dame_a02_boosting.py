"""Verify the fixed monthly population and summarize A02.2–A02.3 artifacts."""

import argparse
import hashlib
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd

from ensemble_learning.pairing import KEYS, paired_metrics
from ensemble_learning.tracking import classification_metrics
from scripts.validate_monthly_predictions import SHA256, expected_predictions

MODELS = {
    "majority": "Majority", "gaussian_nb": "GaussianNB", "logreg": "Logistic Regression",
    "decision_tree": "Decision Tree", "random_forest": "Random Forest",
    "hist_gradient_boosting": "HistGradientBoosting", "xgboost": "XGBoost",
    "catboost": "CatBoost", "lightgbm": "LightGBM",
}
PERIODS = {"development_oof_feb_apr": "February–April OOF", "may_validation": "May validation"}
SCORES = ("mcc", "accuracy", "macro_f1", "roc_auc", "average_precision", "brier", "log_loss")
COSTS = ("fit_seconds", "inference_seconds", "checkpoint_bytes")


def read_json(path, *, parse_constant=None):
    return json.loads(path.read_text(encoding="utf-8"), parse_constant=parse_constant)


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def verify(path, expected, known_hash=None, *, corrected=False):
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if known_hash is not None and digest != known_hash:
        raise ValueError(f"Reference predictions changed: {path}")
    if corrected:
        columns = KEYS + ["y_true_recovered", "p_corrected"]
        predictions = pd.read_parquet(path, columns=columns).rename(
            columns={"y_true_recovered": "y_true", "p_corrected": "p_up"}
        )
    else:
        predictions = pd.read_parquet(path, columns=KEYS + ["y_true", "p_up"])
    paired, _ = paired_metrics(expected, predictions)
    return predictions, {"rows": len(paired), "sha256": digest, "file": str(path)}


def summarize(model, path, predictions):
    history = pd.read_csv(path / "training_history.csv")
    if set(zip(history.fold, history.horizon, strict=True)) != {
        (fold, int(horizon[:-1])) for fold, horizon in zip(
            predictions.fold, predictions.scale, strict=True
        )
    } or len(history) != 12:
        raise ValueError(f"Unexpected timing rows: {path}")
    history["checkpoint_bytes"] = [
        (path / "checkpoints" / f"{row.fold}_{row.horizon}m.joblib").stat().st_size
        for row in history.itertuples()
    ]
    summary = []
    for period in PERIODS:
        may = period == "may_validation"
        period_rows = []
        for horizon, group in predictions.loc[predictions.fold.eq("fold04") == may].groupby("scale"):
            scores = classification_metrics(group.y_true, group.p_up)
            costs = history.loc[
                (history.fold.eq("fold04") == may) & history.horizon.eq(int(horizon[:-1]))
            ]
            period_rows.append({
                "model": model, "period": period, "horizon": horizon, "n": len(group),
                **{key: scores[key] for key in SCORES},
                **{key: float(costs[key].sum()) for key in COSTS},
            })
        summary.extend(period_rows)
        summary.append({
            "model": model, "period": period, "horizon": "macro", "n": None,
            **{key: sum(row[key] for row in period_rows) / 3 for key in SCORES + COSTS},
        })
    efficiency = {
        "model": model, "fits": len(history),
        **{key: float(history[key].sum()) for key in COSTS},
    }
    return summary, efficiency


def plot_mcc(comparison, output):
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.5), sharex=True, sharey=True)
    markers = {"5m": "o", "10m": "^", "15m": "s", "macro": "D"}
    labels = list(reversed(MODELS.values()))
    offsets = {"5m": 0.17, "10m": 0.05, "15m": -0.05, "macro": -0.17}
    for (period, title), axis in zip(PERIODS.items(), axes, strict=True):
        data = comparison.loc[comparison.period.eq(period)]
        for horizon, marker in markers.items():
            scores = data.loc[data.horizon.eq(horizon)]
            positions = [labels.index(MODELS[name]) + offsets[horizon] for name in scores.model]
            style = {"facecolors": "none", "edgecolors": "#292f3a"} if horizon == "macro" else {}
            axis.scatter(scores.mcc, positions, marker=marker, label=horizon, zorder=3, **style)
        axis.set(title=title, xlabel="Matthews correlation coefficient", yticks=range(len(labels)),
                 yticklabels=labels, xlim=(-0.03, 0.60))
        axis.grid(axis="x", alpha=0.25)
    handles, legend_labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, legend_labels, loc="lower center", ncols=4, frameon=False)
    fig.suptitle("Monthly WIN F0 · Classical baseline comparison")
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    for extension in ("pdf", "png"):
        fig.savefig(output / f"mcc_comparison.{extension}", dpi=200)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("snapshot", "classical-root", "corrected-neural-root", "reference-alignment",
                 "gaussian-nb", "decision-tree", "catboost", "lightgbm", "output"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    args = parser.parse_args()
    known = {row["name"]: row["sha256"] for row in read_json(args.reference_alignment)["comparisons"]}
    paths = {
        name: args.classical_root / ("LR_42" if name == "logreg" else name)
        for name in ("majority", "logreg", "random_forest", "hist_gradient_boosting", "xgboost")
    }
    paths.update({name: getattr(args, name) for name in ("gaussian_nb", "decision_tree", "catboost",
                                                        "lightgbm")})
    expected = expected_predictions(args.snapshot)
    if len(expected) != 105_297 or expected.duplicated(KEYS).any():
        raise ValueError("Unexpected monthly F0 prediction population")

    runs, alignment, records, efficiencies, metrics = {}, {}, [], [], {}
    new_models = {"catboost", "lightgbm"}
    for model in MODELS:
        path = paths[model]
        manifest = read_json(path / "manifest.json")
        if (manifest["model"], manifest["data_sha256"], manifest["test_june_accessed"]) != (
            model, SHA256, False
        ):
            raise ValueError(f"Unexpected experiment manifest: {path}")
        predictions, alignment[model] = verify(
            path / "predictions.parquet", expected, None if model in new_models else known[model]
        )
        rows, efficiency = summarize(model, path, predictions)
        records.extend(rows)
        efficiencies.append(efficiency)
        if model in new_models:
            runs[model] = {
                "manifest": manifest,
                "config": read_json(path / "config.yaml", parse_constant=str),
                "artifact_root": str(path), "prediction_sha256": alignment[model]["sha256"],
            }
            metrics[model] = {
                "by_period_and_horizon": rows, "total_efficiency": efficiency,
                "by_fold": read_json(path / "metrics.json")["by_fold"],
            }

    neural = {p.parent.name: p for p in args.corrected_neural_root.glob("EXP_*/recovered.parquet")}
    if len(neural) != 16 or set(neural) != set(known) - (set(MODELS) - new_models):
        raise ValueError("Unexpected corrected neural reference inventory")
    for name, path in sorted(neural.items()):
        manifest = read_json(path.parent / "manifest.json")
        if (manifest["snapshot_sha256"], manifest["test_june_accessed"]) != (SHA256, False):
            raise ValueError(f"Unexpected neural manifest: {path}")
        _, alignment[name] = verify(path, expected, known[name], corrected=True)

    args.output.mkdir(parents=True, exist_ok=True)
    comparison = pd.DataFrame(records)
    comparison["n"] = comparison.n.astype("Int64")
    comparison.to_csv(args.output / "comparison.csv", index=False)
    pd.DataFrame(efficiencies).to_csv(args.output / "efficiency.csv", index=False)
    write_json(args.output / "metrics.json", metrics)
    write_json(args.output / "manifest.json", {
        "snapshot_sha256": SHA256, "b0_historical_availability": "NOT_EVALUATED",
        "test_june_accessed": False, "runs": runs,
    })
    write_json(args.output / "alignment.json", {
        "keys": KEYS, "reference_rows": len(expected), "labels_match": True,
        "classical_references": 7, "corrected_neural_references": 16, "files": alignment,
    })
    plot_mcc(comparison, args.output)


if __name__ == "__main__":
    main()
