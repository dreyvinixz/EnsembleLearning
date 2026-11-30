"""Summarize immutable WIN monthly experiments and render development figures."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    records, histories = [], []
    paths = sorted(p for p in args.results.iterdir() if p.is_dir() and (p / "manifest.json").exists())
    if len(paths) != 21:
        raise ValueError(f"Expected 21 completed experiments, got {len(paths)}")
    for path in paths:
        manifest = json.loads((path / "manifest.json").read_text())
        if manifest.get("test_june_accessed") is not False:
            raise ValueError(f"June gate failed: {path}")
        arch = manifest.get("architecture", manifest.get("model", "majority"))
        strategy = manifest.get("strategy", "classical")
        seed = manifest.get("seed", 42)
        metrics = pd.read_csv(path / "metrics_by_horizon.csv")
        metrics["experiment"] = path.name
        metrics["architecture"] = arch
        metrics["strategy"] = strategy
        metrics["seed"] = seed
        records.append(metrics)
        history_path = path / "training_history.csv"
        if history_path.exists():
            history = pd.read_csv(history_path)
            if {"fold", "epoch", "train_loss"}.issubset(history.columns):
                history["experiment"] = path.name
                history["architecture"] = arch
                history["strategy"] = strategy
                history["seed"] = seed
                histories.append(history)
    all_metrics = pd.concat(records, ignore_index=True)
    all_history = pd.concat(histories, ignore_index=True)
    args.output.mkdir(parents=True)
    all_metrics.to_csv(args.output / "metrics_all.csv", index=False)
    all_history.to_csv(args.output / "training_history_all.csv", index=False)
    neural = all_metrics.loc[all_metrics.architecture.isin(["mlp", "cnn1d", "lstm", "gru"])]
    grouped = neural.groupby(["evaluation_set", "architecture", "strategy", "scale"], as_index=False).agg(
        mcc_mean=("mcc", "mean"), mcc_sd=("mcc", "std"), accuracy_mean=("accuracy", "mean"),
        accuracy_sd=("accuracy", "std"),
        macro_f1_mean=("macro_f1", "mean"), roc_auc_mean=("roc_auc", "mean"),
        average_precision_mean=("average_precision", "mean"), brier_mean=("brier", "mean"),
        log_loss_mean=("log_loss", "mean"), n_mean=("n", "mean"))
    grouped.to_csv(args.output / "neural_summary_by_architecture_strategy_scale.csv", index=False)

    for metric in ("mcc", "accuracy"):
        fig, axes = plt.subplots(2, 1, figsize=(12, 8), sharex=True)
        for ax, evaluation, title in zip(axes, ["development_oof_feb_apr", "may_validation"],
                                         ["OOF February–April", "May development validation"], strict=True):
            part = grouped.loc[grouped.evaluation_set.eq(evaluation)]
            labels, vals, errs = [], [], []
            for arch in ["mlp", "cnn1d", "lstm", "gru"]:
                for strategy in ["independent", "mtl"]:
                    for scale in ["5m", "10m", "15m"]:
                        row = part.loc[(part.architecture == arch) & (part.strategy == strategy) & (part.scale == scale)]
                        if row.empty:
                            continue
                        labels.append(f"{arch.upper()} {strategy} {scale}")
                        vals.append(float(row[f"{metric}_mean"].iloc[0]))
                        errs.append(float(row[f"{metric}_sd"].iloc[0]) if pd.notna(row[f"{metric}_sd"].iloc[0]) else 0)
            ax.bar(range(len(vals)), vals, yerr=errs, color=["#2878B5" if "independent" in x else "#E07A2D" for x in labels], capsize=2)
            ax.set_title(title, loc="left")
            ax.set_ylabel("MCC" if metric == "mcc" else "Accuracy")
            ax.set_xticks(range(len(labels)), labels, rotation=70, ha="right", fontsize=7)
            ax.grid(axis="y", alpha=.25)
        fig.suptitle(f"WIN monthly v1 — {metric.upper()} (mean of seeds 42/43; error bars SD)")
        fig.tight_layout()
        fig.savefig(args.output / f"{metric}.png", dpi=200)
        fig.savefig(args.output / f"{metric}.pdf")
        plt.close(fig)

    val = all_history.loc[all_history.phase.isna() | all_history.phase.eq("")]
    curves = val.groupby(["architecture", "strategy", "seed", "epoch"], as_index=False).agg(
        train_loss=("train_loss", "mean"), validation_loss=("validation_loss", "mean"))
    curves.to_csv(args.output / "learning_curves_mean.csv", index=False)
    fig, axes = plt.subplots(2, 2, figsize=(11, 7), sharex=True)
    for ax, arch in zip(axes.flat, ["mlp", "cnn1d", "lstm", "gru"], strict=True):
        part = curves.loc[curves.architecture.eq(arch)]
        for (strategy, seed), group in part.groupby(["strategy", "seed"]):
            ax.plot(group.epoch, group.validation_loss, marker="o", label=f"{strategy} seed {seed}")
        ax.set_title(arch.upper())
        ax.set_xlabel("Época")
        ax.set_ylabel("Perda de validação interna")
        ax.grid(alpha=.25)
    axes.flat[0].legend(fontsize=7)
    fig.suptitle("Curvas de treino — média por fold e horizonte")
    fig.tight_layout()
    fig.savefig(args.output / "learning_curves.png", dpi=200)
    fig.savefig(args.output / "learning_curves.pdf")
    plt.close(fig)
    (args.output / "manifest.json").write_text(json.dumps({"experiments": [p.name for p in paths],
        "experiment_count": len(paths), "June_accessed": False,
        "summary": "mean across seeds 42/43; standard deviation is descriptive only",
        "neural_figures": ["mcc.png", "accuracy.png", "learning_curves.png"]}, indent=2))


if __name__ == "__main__":
    main()
