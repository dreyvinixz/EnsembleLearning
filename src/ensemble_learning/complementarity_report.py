"""Write B01 complementarity tables and figures from A04's OOF partition only."""

from __future__ import annotations

import argparse
import importlib.metadata
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from ensemble_learning import complementarity as b01
from ensemble_learning.predictive_tensor import ARCHITECTURES, SCALES, SEEDS, sha256

COLORS = ("#176c8c", "#ab5036", "#604485")
ADV = "Brier advantage Δ (MTL loss − IL loss)"
FIGURE_NAMES = (
    "correlation_heatmaps", "session_advantage", "advantage_distributions",
    "disagreement_vs_advantage", "oracle_comparison",
)


def save(fig, output, name, caption):
    fig.text(0.02, 0.025, caption, fontsize=9, color="#374151")
    fig.tight_layout(rect=(0, 0.065, 1, 0.96))
    for extension in ("png", "pdf"):
        fig.savefig(output / f"{name}.{extension}", dpi=190)
    plt.close(fig)


def correlations(table, output, caption):
    selected = table.query("seed == 'mean' and weighting == 'observation'")
    names = [*ARCHITECTURES, "group"]
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 4.1), layout=None)
    floor = np.floor(selected[["prediction_pearson", "residual_pearson"]].min().min() * 10) / 10
    for axis, column, title in zip(axes, ("prediction_pearson", "residual_pearson"),
                                   ("Probability correlation", "Residual correlation"), strict=True):
        cells = selected.pivot(index="scope", columns="horizon", values=column).loc[
            names, list(SCALES)
        ].to_numpy()
        image = axis.imshow(cells, vmin=floor, vmax=1, cmap="Blues")
        for i, j in np.ndindex(cells.shape):
            axis.text(j, i, f"{cells[i, j]:.3f}", ha="center", va="center",
                      color="white" if cells[i, j] > (floor + 1) / 2 + 0.01 else "#111827")
        axis.set(title=title, xticks=range(3), xticklabels=SCALES, yticks=range(len(names)),
                 yticklabels=[n.upper() if n != "group" else "Group" for n in names], xlabel="Horizon")
        fig.colorbar(image, ax=axis, shrink=0.77, label="Pearson r")
    save(fig, output, "correlation_heatmaps", caption + " · Observation weighted")


def session_figure(sessions, output, caption):
    fig, axes = plt.subplots(3, 1, figsize=(10, 7), sharex=True, sharey=True)
    for axis, scale, color in zip(axes, SCALES, COLORS, strict=True):
        subset = sessions.loc[sessions.horizon.eq(scale)]
        sessions_utc = pd.to_datetime(subset.session_date)
        axis.axhline(0, color="#677787", lw=0.8)
        axis.plot(sessions_utc, subset.delta_mean, color=color, marker="o", ms=3, lw=1)
        axis.set_title(scale, loc="left")
        axis.grid(axis="y", alpha=0.2)
    axes[-1].xaxis.set_major_locator(mdates.WeekdayLocator(interval=2))
    axes[-1].xaxis.set_major_formatter(mdates.DateFormatter("%d %b"))
    axes[-1].set_xlabel("Trading session, 2026")
    fig.supylabel(ADV, x=0.03)
    fig.suptitle("Group relative advantage by trading session")
    save(fig, output, "session_advantage", caption + " · Each point is one session mean")


def distributions(curves, output, caption):
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.75), sharex=True, sharey=True)
    bound = max(float(np.max(np.abs(delta))) for _, delta in curves)
    edges = np.linspace(-bound, bound, 81)
    for axis, (_, delta), scale, color in zip(axes, curves, SCALES, COLORS, strict=True):
        axis.hist(delta, bins=edges, weights=np.full(len(delta), 100 / len(delta)), color=color)
        axis.axvline(0, color="#475569", lw=0.8)
        axis.axvline(delta.mean(), color="#0f172a", ls="--", lw=1.2)
        axis.set(title=scale, xlabel="Brier advantage Δ")
    axes[0].set_ylabel("Anchors per bin (%)")
    fig.suptitle("Group relative advantage distributions")
    save(fig, output, "advantage_distributions", caption + " · Observation weighted · Dashed = mean")


def disagreement(curves, sessions, output, caption):
    fig, axes = plt.subplots(2, 3, figsize=(11, 6.4), sharex="row", sharey="row")
    for j, ((d, delta), scale, color) in enumerate(zip(curves, SCALES, COLORS, strict=True)):
        obs, session = axes[:, j]
        obs.hexbin(np.abs(d), delta, gridsize=36, mincnt=10, cmap="Blues", bins="log")
        obs.axhline(0, color="#64748b", lw=0.8)
        obs.set(title=scale, xlabel="Anchor |pIL − pMTL|")
        subset = sessions.loc[sessions.horizon.eq(scale)]
        session.scatter(subset.mean_abs_d, subset.delta_mean, color=color, s=14, alpha=0.75)
        session.axhline(0, color="#64748b", lw=0.8)
        session.set_xlabel("Session mean |pIL − pMTL|")
    axes[0, 0].set_ylabel("Anchor Brier advantage Δ")
    axes[1, 0].set_ylabel("Session mean Brier advantage Δ")
    fig.suptitle("Group probability disagreement versus relative advantage")
    save(fig, output, "disagreement_vs_advantage",
         caption + " · Top: anchor |pIL − pMTL|, log count, ≥10 per bin · Bottom: one point per session")


def oracles(table, output, caption):
    names = {
        "il_group": "IL", "mtl_group": "MTL", "uniform": "Uniform",
        "best_fixed_retrospective": "Best fixed (retro)",
        "session_oracle_retrospective": "Session oracle (retro)",
        "observation_oracle_retrospective": "Anchor oracle (retro)",
    }
    table = table.loc[table.weighting.eq("observation")]
    fig, axis = plt.subplots(figsize=(9, 4.6))
    y = np.arange(len(names))
    for offset, scale, marker, color in zip((-0.20, 0, 0.20), SCALES,
                                            ("o", "s", "^"), COLORS, strict=True):
        values = table.loc[table.horizon.eq(scale)].set_index("method").loc[list(names), "brier"]
        axis.scatter(values, y + offset, marker=marker, color=color, label=scale)
    axis.set(yticks=y, yticklabels=list(names.values()), xlabel="Brier score (lower is better)")
    axis.invert_yaxis()
    axis.grid(axis="x", alpha=0.25)
    axis.legend()
    fig.suptitle("Retrospective oracle comparisons · group probabilities")
    save(fig, output, "oracle_comparison", caption + " · Observation weighted · Retro uses outcomes")


def write_json(path, data):
    path.write_text(json.dumps(data, allow_nan=False, indent=2) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--partition", type=Path)
    source.add_argument("--tensor-root", type=Path)
    parser.add_argument("--a04-manifest", "--manifest", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    partition = args.partition if args.partition is not None else args.tensor_root / b01.PARTITION
    anchors, arrays, hashes = b01.load_oof(partition, args.a04_manifest)
    tables, max_error = b01.analyze(anchors, arrays)
    args.output.mkdir(parents=True, exist_ok=True)
    frames = {name: pd.DataFrame(rows) for name, rows in tables.items()}
    for name, frame in frames.items():
        if name == "oracle_comparison":
            stats = pd.DataFrame(
                [row or {} for row in frame.observation_weighted_scores], index=frame.index
            ).drop(columns="brier")
            frame = frame.drop(columns="observation_weighted_scores").join(stats)
        frame.to_csv(args.output / f"{name}.csv", index=False)
    n_sessions = int(anchors.session_date.nunique())
    caption = f"Feb–Apr 2026 OOF · {len(anchors):,} anchors per horizon · {n_sessions} sessions"
    correlations(frames["complementarity"], args.output, caption)
    group_sessions = frames["session_advantage"].query("scope == 'group' and seed == 'mean'")
    session_figure(group_sessions, args.output, caption)
    curves = []
    for i, _scale in enumerate(SCALES):
        il, mtl = arrays["P_group"][:, :, i].T
        curves.append(b01.advantage(arrays["y_true"][:, i], il, mtl)[:2])
    distributions(curves, args.output, caption)
    disagreement(curves, group_sessions, args.output, caption)
    oracles(frames["oracle_comparison"], args.output, caption)
    summary = {
        "anchors_per_horizon": len(anchors), "trading_sessions": n_sessions,
        "max_delta_identity_absolute_error": max_error,
        **{name: rows for name, rows in tables.items() if name != "session_advantage"},
    }
    write_json(args.output / "metrics.json", summary)
    output_files = [*(f"{name}.csv" for name in tables), "metrics.json",
                    *(f"{name}.{ext}" for name in FIGURE_NAMES for ext in ("png", "pdf"))]
    write_json(args.output / "manifest.json", {
        "a04_base_commit": "1b5b0d732283180017e60ea9f9cbf63344974b31",
        "a04_manifest_sha256": sha256(args.a04_manifest),
        "partition": b01.PARTITION, "input_sha256": hashes,
        "b0_historical_availability": "NOT_EVALUATED",
        "test_june_accessed": False, "may_validation_loaded": False, "legacy_loaded": False,
        "seed_identities": list(SEEDS), "seeds_pooled_as_observations": False,
        "classification_threshold": 0.5, "log_loss_probability_clip": [1e-7, 1 - 1e-7],
        "brier": "raw probabilities", "ranking_metrics": "raw probabilities",
        "oracle_tie_strategy": "IL", "oracle_objective": "Brier loss",
        "weighting": {"observation": "one vote per anchor",
                      "equal_session": "one vote per session, equal per anchor within session"},
        "max_delta_identity_absolute_error": max_error,
        "analysis_sha256": sha256(Path(b01.__file__)),
        "report_script_sha256": sha256(Path(__file__)),
        "versions": {name: importlib.metadata.version(name)
                     for name in ("numpy", "pandas", "scikit-learn", "matplotlib", "pyarrow")},
        "output_sha256": {name: sha256(args.output / name) for name in output_files},
    })


if __name__ == "__main__":
    main()
