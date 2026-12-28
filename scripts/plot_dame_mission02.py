"""Render reproducible scientific figures from Mission 02 summaries."""
import argparse
from pathlib import Path

import matplotlib
import pandas as pd

matplotlib.use("Agg")
from matplotlib import pyplot as plt


def diagnostics(root, figpath):
    df = pd.read_csv(root / "summary.csv")
    df = df[(df.scheme == "forward") & (df.penalty == .1)
            & (df.outcome == "equal_day") & ~df.ablation]
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6), layout="constrained", sharey=True)
    for mode, ax in zip(("early", "retrospective"), axes, strict=True):
        p = df[df.moment.eq(mode)].pivot(index="family", columns="period", values="rmse")
        p = p.rename(columns={"feb_apr_oof": "OOF (folds 02–03)", "may_dev": "Maio"})
        p.plot.bar(ax=ax, color=["#285b8d", "#b85c32"], rot=0)
        ax.set(title="Até época 3" if mode == "early" else "Após o treinamento",
               xlabel=None, ylabel="RMSE de ΔBrier")
    fig.savefig(figpath, dpi=150)
    plt.close(fig)


def inference(root, figpath):
    df = pd.read_csv(root / "metrics.csv")
    fig, axes = plt.subplots(1, 2, figsize=(12, 5), layout="constrained", sharex=True)
    for design, ax in zip(("A", "B"), axes, strict=True):
        sub = df[(df.design == design) & df.method.isin(
            ["moving5", "CBB_student", "HAC", "oracle_variance", "E00_basic10"])]
        for (method, variant), g in sub.groupby(["method", "variant"]):
            ax.plot(g.joint, g.scenario + " / " + g.family, linestyle="none",
                    marker="o" if variant == "raw" else "x", label=f"{method} ({variant})",
                    markersize=4)
        ax.axvline(.95, color="#444444", linestyle="--", linewidth=1)
        ax.set(title=f"Desenho {design}", xlabel="Cobertura conjunta")
        ax.legend(fontsize=6, loc="lower left")
    fig.savefig(figpath, dpi=150)
    plt.close(fig)


def aggregation(root, figpath):
    df = pd.read_csv(root / "summary.csv")
    sub = df[df.method.isin(["uniform", "best_dev", "P1", "RAW", "STRUCTURED", "RAW_target"])]
    pivot = sub.pivot(index="scenario", columns="method", values="delta_static")
    fig, ax = plt.subplots(figsize=(9.5, 5), layout="constrained")
    pivot.plot.barh(ax=ax, width=.85)
    ax.axvline(0, color="#444444", linewidth=1)
    ax.set(xlabel="ΔBrier vs C01 simplex", ylabel=None)
    ax.legend(fontsize=8)
    fig.savefig(figpath, dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("figure", choices=("diagnostics", "inference", "aggregation"))
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    {"diagnostics": diagnostics, "inference": inference,
     "aggregation": aggregation}[args.figure](args.source, args.output)
