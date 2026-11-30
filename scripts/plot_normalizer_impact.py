"""Render corrected-model comparison plots from aggregate audit tables."""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--matrix", type=Path, required=True)
    parser.add_argument("--contrasts", type=Path, required=True)
    parser.add_argument("--fold-metrics", type=Path, required=True)
    parser.add_argument("--neural-generalization", type=Path, required=True)
    parser.add_argument("--original-root", type=Path, required=True)
    parser.add_argument("--recovered-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    matrix = pd.read_csv(args.matrix)
    contrasts = pd.read_csv(args.contrasts)
    fold_metrics = pd.read_csv(args.fold_metrics)
    generalization = pd.read_csv(args.neural_generalization)
    neural = matrix.loc[matrix.model_family.eq("neural")]
    corrected = neural.loc[neural.state.eq("normalizer_corrected")]
    if corrected.experiment_id.nunique() != 16 or len(contrasts) != 96:
        raise ValueError("Plots require the complete corrected 16-run matrix and paired contrasts")
    args.output.mkdir(parents=True)

    fig, axes = plt.subplots(2, 3, figsize=(17, 9), sharey=True)
    for row, partition in enumerate(("OOF_FEB_APR", "MAY_VALIDATION")):
        for col, horizon in enumerate(("5m", "10m", "15m")):
            ax = axes[row, col]
            subset = matrix.loc[
                matrix.partition.eq(partition) & matrix.horizon.eq(horizon)
                & (matrix.state.eq("unchanged") | matrix.state.eq("normalizer_corrected"))
            ]
            if subset.model_id.nunique() != 21:
                raise ValueError(f"Incomplete 21-method view for {partition}/{horizon}")
            subset = subset.sort_values(["model_family", "architecture", "strategy", "seed"])
            labels = [
                f"{r.architecture}\n{r.strategy}\n{r.seed if r.model_family == 'neural' else ''}"
                for r in subset.itertuples()
            ]
            colors = ["#8C9AA8" if r.model_family == "classical" else "#2676B8"
                      for r in subset.itertuples()]
            ax.bar(np.arange(len(subset)), subset.mcc, color=colors)
            ax.set_xticks(np.arange(len(subset)), labels, rotation=90, fontsize=6)
            ax.set_title(f"{partition} · {horizon}")
            ax.set_ylabel("MCC")
            ax.grid(axis="y", alpha=0.25)
    fig.suptitle("21 monthly-v1 experiments (corrected neural checkpoints)")
    fig.tight_layout()
    fig.savefig(args.output / "mcc_matrix_21_experiments.png", dpi=180)
    fig.savefig(args.output / "mcc_matrix_21_experiments.pdf")
    plt.close(fig)

    pivot = contrasts.pivot(index="run", columns=["partition", "horizon"], values="delta_mcc")
    limit = float(np.nanmax(np.abs(pivot.to_numpy())))
    fig, ax = plt.subplots(figsize=(12, 8))
    image = ax.imshow(pivot.to_numpy(), aspect="auto", cmap="coolwarm",
                      vmin=-limit, vmax=limit)
    ax.set_yticks(np.arange(len(pivot.index)), pivot.index, fontsize=7)
    ax.set_xticks(np.arange(len(pivot.columns)),
                  [f"{partition}\n{horizon}" for partition, horizon in pivot.columns], fontsize=8)
    ax.set_title("MCC change: corrected minus original preprocessing")
    fig.colorbar(image, ax=ax, label="Δ MCC")
    fig.tight_layout()
    fig.savefig(args.output / "delta_mcc_heatmap.png", dpi=180)
    fig.savefig(args.output / "delta_mcc_heatmap.pdf")
    plt.close(fig)

    paired = neural.pivot_table(
        index=["experiment_id", "horizon", "partition"], columns="state", values="mcc"
    ).reset_index()
    fig, ax = plt.subplots(figsize=(7, 7))
    ax.scatter(paired.pre_correction, paired.normalizer_corrected, s=20, alpha=0.65)
    lower = float(min(paired.pre_correction.min(), paired.normalizer_corrected.min()))
    upper = float(max(paired.pre_correction.max(), paired.normalizer_corrected.max()))
    ax.plot([lower, upper], [lower, upper], linestyle="--", color="black", linewidth=1)
    ax.set_xlabel("Original MCC")
    ax.set_ylabel("Corrected MCC")
    ax.set_title("Paired MCC per run, horizon and partition")
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(args.output / "mcc_original_vs_corrected.png", dpi=180)
    fig.savefig(args.output / "mcc_original_vs_corrected.pdf")
    plt.close(fig)

    accuracy = neural.pivot_table(
        index=["experiment_id", "horizon", "partition"], columns="state", values="accuracy"
    ).reset_index()
    fig, ax = plt.subplots(figsize=(7, 7))
    ax.scatter(accuracy.pre_correction, accuracy.normalizer_corrected, s=20, alpha=0.65)
    lower = float(min(accuracy.pre_correction.min(), accuracy.normalizer_corrected.min()))
    upper = float(max(accuracy.pre_correction.max(), accuracy.normalizer_corrected.max()))
    ax.plot([lower, upper], [lower, upper], linestyle="--", color="black", linewidth=1)
    ax.set_xlabel("Original accuracy")
    ax.set_ylabel("Corrected accuracy")
    ax.set_title("Paired accuracy per run, horizon and partition")
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(args.output / "accuracy_original_vs_corrected.png", dpi=180)
    fig.savefig(args.output / "accuracy_original_vs_corrected.pdf")
    plt.close(fig)

    fold_corrected = fold_metrics.loc[fold_metrics.model.eq("corrected")]
    fold_pivot = fold_corrected.pivot(
        index=["run", "seed"], columns=["fold", "horizon"], values="mcc"
    )
    limit = float(np.nanmax(np.abs(fold_pivot.to_numpy())))
    fig, ax = plt.subplots(figsize=(13, 8))
    image = ax.imshow(fold_pivot.to_numpy(), aspect="auto", cmap="viridis", vmin=0, vmax=limit)
    ax.set_yticks(np.arange(len(fold_pivot.index)),
                  [f"{run} · seed {seed}" for run, seed in fold_pivot.index], fontsize=6)
    ax.set_xticks(np.arange(len(fold_pivot.columns)),
                  [f"{fold}\n{horizon}" for fold, horizon in fold_pivot.columns], fontsize=8)
    ax.set_title("Corrected MCC by run, seed, fold and horizon")
    fig.colorbar(image, ax=ax, label="MCC")
    fig.tight_layout()
    fig.savefig(args.output / "mcc_by_fold_seed.png", dpi=180)
    fig.savefig(args.output / "mcc_by_fold_seed.pdf")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 7))
    ax.scatter(generalization.train_mcc, generalization.oof_mcc, s=18, alpha=0.55)
    lower = float(min(generalization.train_mcc.min(), generalization.oof_mcc.min()))
    upper = float(max(generalization.train_mcc.max(), generalization.oof_mcc.max()))
    ax.plot([lower, upper], [lower, upper], linestyle="--", color="black", linewidth=1)
    ax.set_xlabel("In-sample train MCC")
    ax.set_ylabel("OOF MCC")
    ax.set_title("Checkpoint-state train versus OOF MCC")
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(args.output / "train_vs_oof_mcc.png", dpi=180)
    fig.savefig(args.output / "train_vs_oof_mcc.pdf")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(12, 6))
    grouped_gap = generalization.assign(
        configuration=generalization.architecture + " · " + generalization.strategy
    )
    categories = sorted(grouped_gap.configuration.unique())
    positions = np.arange(len(categories))
    for offset, horizon in enumerate(("5m", "10m", "15m")):
        values = [
            grouped_gap.loc[
                grouped_gap.configuration.eq(category) & grouped_gap.horizon.eq(horizon), "gap_mcc"
            ].to_numpy()
            for category in categories
        ]
        ax.boxplot(values, positions=positions + (offset - 1) * 0.22,
                   widths=0.18, patch_artist=True,
                   boxprops={"facecolor": ("#4477AA", "#66CCEE", "#228833")[offset], "alpha": 0.65},
                   medianprops={"color": "black"}, showfliers=False)
    ax.axhline(0, color="black", linewidth=0.8, linestyle="--")
    ax.set_xticks(positions, categories, rotation=25, ha="right")
    ax.set_ylabel("Train MCC − OOF MCC")
    ax.set_title("Descriptive checkpoint-state generalization gap by model and horizon")
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(args.output / "generalization_gap.png", dpi=180)
    fig.savefig(args.output / "generalization_gap.pdf")
    plt.close(fig)

    paired_strategies = corrected.pivot_table(
        index=["architecture", "seed", "horizon", "partition"],
        columns="strategy", values="mcc",
    ).dropna()
    fig, ax = plt.subplots(figsize=(7, 7))
    ax.scatter(paired_strategies.independent, paired_strategies.mtl, s=28, alpha=0.7)
    lower = float(min(paired_strategies.independent.min(), paired_strategies.mtl.min()))
    upper = float(max(paired_strategies.independent.max(), paired_strategies.mtl.max()))
    ax.plot([lower, upper], [lower, upper], linestyle="--", color="black", linewidth=1)
    ax.set_xlabel("Independent MCC")
    ax.set_ylabel("MTL MCC")
    ax.set_title("Paired Independent versus MTL (same architecture, seed, horizon and period)")
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(args.output / "independent_vs_mtl.png", dpi=180)
    fig.savefig(args.output / "independent_vs_mtl.pdf")
    plt.close(fig)

    calibration_rows = []
    for recovered_dir in sorted(args.recovered_root.iterdir()):
        recovery_manifest_path = recovered_dir / "manifest.json"
        recovered_path = recovered_dir / "recovered.parquet"
        if not recovery_manifest_path.is_file() or not recovered_path.is_file():
            continue
        recovery_manifest = pd.read_json(recovery_manifest_path, typ="series")
        run_id = recovery_manifest["original_experiment"]
        run_manifest = pd.read_json(args.original_root / run_id / "manifest.json", typ="series")
        predictions = pd.read_parquet(recovered_path)
        predictions["session_date"] = predictions.session_date.astype(str)
        for horizon in ("5m", "10m", "15m"):
            for partition, folds in (("OOF_FEB_APR", ["fold01", "fold02", "fold03"]),
                                     ("MAY_VALIDATION", ["fold04"])):
                group = predictions.loc[predictions.scale.eq(horizon) & predictions.fold.isin(folds)]
                p = group.p_corrected.to_numpy(float)
                y = group.y_true_recovered.to_numpy(int)
                bins = np.minimum(np.digitize(p, np.linspace(0, 1, 11)[1:-1]), 9)
                for bin_id in range(10):
                    selected = bins == bin_id
                    if selected.any():
                        calibration_rows.append({
                            "architecture": run_manifest["architecture"],
                            "strategy": run_manifest["strategy"], "seed": run_manifest["seed"],
                            "horizon": horizon, "partition": partition, "bin": bin_id,
                            "mean_probability": float(p[selected].mean()),
                            "observed_fraction": float(y[selected].mean()),
                            "n": int(selected.sum()),
                        })
    calibration = pd.DataFrame(calibration_rows)
    fig, axes = plt.subplots(2, 3, figsize=(14, 9), sharex=True, sharey=True)
    for row, partition in enumerate(("OOF_FEB_APR", "MAY_VALIDATION")):
        for col, horizon in enumerate(("5m", "10m", "15m")):
            ax = axes[row, col]
            ax.plot([0, 1], [0, 1], linestyle="--", color="black", linewidth=1)
            subset = calibration.loc[
                calibration.partition.eq(partition) & calibration.horizon.eq(horizon)
            ]
            for key, curve in subset.groupby(["architecture", "strategy", "seed"], sort=True):
                curve = curve.sort_values("bin")
                ax.plot(curve.mean_probability, curve.observed_fraction, marker=".",
                        markersize=3, linewidth=0.8,
                        label=f"{key[0]}-{key[1]}-{key[2]}")
            ax.set_title(f"{partition} · {horizon}")
            ax.set_xlabel("Mean predicted probability")
            ax.set_ylabel("Observed positive fraction")
            ax.grid(alpha=0.2)
    axes[0, 2].legend(fontsize=5, loc="upper left", bbox_to_anchor=(1.02, 1.0))
    fig.suptitle("Corrected neural probability calibration (10 equal-width bins)")
    fig.tight_layout()
    fig.savefig(args.output / "calibration.png", dpi=180)
    fig.savefig(args.output / "calibration.pdf")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.hist(contrasts.mean_abs_probability_delta, bins=20, color="#2676B8", alpha=0.85)
    ax.set_xlabel("Mean absolute probability change")
    ax.set_ylabel("Run × horizon × partition contrasts")
    ax.set_title("Probability impact of corrected normalization")
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(args.output / "probability_delta_distribution.png", dpi=180)
    fig.savefig(args.output / "probability_delta_distribution.pdf")
    plt.close(fig)


if __name__ == "__main__":
    main()
