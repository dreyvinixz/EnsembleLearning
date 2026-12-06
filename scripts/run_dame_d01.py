"""Generate D01 diagnostics from read-only A04, C02 and C03 OOF archives."""

import argparse
import importlib.metadata
import tempfile
from pathlib import Path

import dame_d01_diagnostics as diag
import numpy as np
import pandas as pd
from run_dame_c02 import C02, assert_aligned
from run_dame_c03 import MODELS, REPRESENTATION_PAIRS, VARIANTS, oof_partition
from run_dame_c03 import STAGE as C03

from ensemble_learning.complementarity import load_oof
from ensemble_learning.dame_verification import B03_SHA256, temporal_audit
from ensemble_learning.predictive_tensor import (
    SCALES,
    SEEDS,
    check_file,
    read_json,
    require,
    sha256,
)
from ensemble_learning.static_aggregation_report import KEYS, expected_panel, write_json

BASE = "6689d76b4e65f52440cd4cf8f6e9d74805ea756b"
PROTOCOL_COMMIT = "3ac30649a4451a60921fc5ee5e1895db0034380c"
STAGE = "dame-d01-aggregation-limits"
C02_HASH = "a77b59405dca82641e170a25501522eeec6de792515400175487f3dbdd30e473"
C03_HASH = "78c678f2124bbadd547f3b26741cff7eeae952054a04dc849118c7c8a3dd9224"
PRESTAGES = ("dame-b01-complementarity", "dame-b02-structured-disagreement", "dame-b03-linear",
             "dame-b04-shared", "dame-b05-verification", "dame-c01-static-aggregation", C02, C03)
DAME_OLD = ("dame_l", "dame_s_full_raw_structured")
STATIC = "static_eight"


def diagnostics_a04(anchors, tensors, labels):
    matrices, experts, spectra, oracles, trajectories, rankings = [], [], [], [], [], []
    advantages, rank_stability, historical = [], [], []
    dates = anchors.session_date.to_numpy()
    folds = anchors.fold.to_numpy()
    for variant, tensor in tensors.items():
        for index, horizon in enumerate(SCALES):
            p = tensor[:, :, :, index].reshape(len(anchors), len(diag.EXPERTS))
            groups = tensor[:, :, :, index].mean(axis=1)
            y = labels[:, index]
            for period in ("fold01", "fold02", "fold03", "pooled"):
                mask = folds != "fold01" if period == "pooled" else folds == period
                pairs, expert, spectrum, oracle = diag.diversity(
                    p[mask], y[mask], groups[mask], dates[mask],
                    {"variant": variant, "horizon": horizon, "period": period, "n": int(mask.sum())},
                )
                matrices.extend(pairs)
                experts.extend(expert)
                spectra.extend(spectrum)
                oracles.append(oracle)
            losses = (np.column_stack((p, groups)) - y[:, None])**2
            daily, ranking, stability, ranks, hist = diag.temporal_tables(losses, dates, folds, variant, horizon)
            trajectories.append(daily)
            rankings.append(ranking)
            advantages.extend(stability)
            rank_stability.extend(ranks)
            historical.extend(hist)
    trajectories = pd.concat(trajectories, ignore_index=True)
    return {
        "diversity.csv": pd.DataFrame(matrices), "expert_contribution.csv": pd.DataFrame(experts),
        "singular_spectra.csv": pd.DataFrame(spectra), "oracles.csv": pd.DataFrame(oracles),
        "session_advantages.csv": trajectories, "session_rankings.csv": pd.concat(rankings, ignore_index=True),
        "temporal_advantages.csv": pd.DataFrame(advantages), "rank_stability.csv": pd.DataFrame(rank_stability),
        "historical_next.csv": pd.DataFrame(historical),
        "horizon_seed_stability.csv": diag.agreement_between_daily_series(trajectories),
    }


def load_archives(args, expected, manifests):
    frames, hashes = [], {}
    for stage, root, methods, variants in (
        (C02, args.c02_root, (*DAME_OLD, STATIC), ("seed_mean",)),
        (C03, args.c03_root, MODELS, VARIANTS),
    ):
        file = root / "predictions.parquet"
        digest = manifests[stage]["private_output_sha256"][file.name]
        check_file(file, digest)
        hashes[f"{stage}/{file.name}"] = digest
        table = pd.read_parquet(file, columns=[*KEYS, "method", "variant", "p_up", "y_pred"],
                                filters=[("method", "in", list(methods)), ("variant", "in", list(variants))])
        require(len(table) == len(expected) * len(methods) * len(variants)
                and set(table.method) == set(methods) and set(table.variant) == set(variants),
                f"Unexpected frozen panel coverage: {stage}")
        for _, part in table.groupby(["method", "variant"]):
            assert_aligned(part, expected)
        frames.append(table)
    return frames, hashes


def consolidate_c03(directory, public, checkpoints):
    fit = pd.read_csv(directory / "fits.csv", float_precision="round_trip",
                      dtype={"variant": str})
    weights = pd.read_csv(directory / "weight_summary.csv", float_precision="round_trip",
                          dtype={"variant": str})
    expert = pd.read_csv(directory / "expert_weights.csv", float_precision="round_trip",
                         dtype={"variant": str})
    columns = ["variant", "fold", "horizon", "method"]
    peaks = expert.groupby(columns, as_index=False).agg(
        max_between_session_sd=("between_session_sd", "max"),
        max_within_session_rms_sd=("within_session_rms_sd", "max"),
    )
    consolidated = fit.merge(weights, on=columns, validate="one_to_one").merge(
        peaks, on=columns, validate="one_to_one"
    )
    require(len(consolidated) == len(checkpoints) == 126, "Missing C03 fit diagnostics")
    grid = public["config"]["slope_penalties"]
    consolidated["lower_grid_edge"] = consolidated.selected_lambda.eq(min(grid))
    consolidated["upper_grid_edge"] = consolidated.selected_lambda.eq(max(grid))
    consolidated["alternate_minus_primary_objective"] = (
        consolidated.alternate_objective - consolidated.primary_objective
    )
    return consolidated


def figures(tables, output):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    expert = tables["expert_contribution.csv"].query("variant == 'seed_mean' and period == 'pooled'")
    palette = {"mlp": "#a94b48", "cnn1d": "#b27028", "lstm": "#345c91", "gru": "#247a72"}
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.6), sharey=True, layout="constrained")
    for ax, horizon in zip(axes, SCALES, strict=True):
        sub = expert.loc[expert.horizon.eq(horizon)]
        for row in sub.itertuples():
            architecture, strategy = row.expert.split("__")
            ax.scatter(row.brier, row.envelope_oracle_cost_of_removal,
                       color=palette[architecture], marker="o" if strategy == "independent" else "^",
                       s=45)
        ax.set(title=horizon, xlabel="Brier individual")
        ax.grid(alpha=.2)
    axes[0].set_ylabel("Custo da remoção no oráculo (Brier)")
    architecture_handles = [Line2D([], [], color=color, marker="s", linestyle="None",
                                   label=name.upper()) for name, color in palette.items()]
    strategy_handles = [Line2D([], [], color="#333333", marker=marker, linestyle="None", label=label)
                        for marker, label in (("o", "IL"), ("^", "MTL"))]
    fig.legend(handles=architecture_handles + strategy_handles, loc="outside lower center",
               ncols=6, frameon=False)
    fig.suptitle("Diversidade retrospectiva e qualidade individual · março–abril")
    fig.savefig(output / "diversity.png", dpi=145)
    plt.close(fig)

    daily = tables["session_advantages.csv"]
    fig, ax = plt.subplots(figsize=(11, 4.4), layout="constrained")
    for horizon in SCALES:
        sub = daily.loc[daily.variant.eq("seed_mean") & daily.horizon.eq(horizon)]
        ax.plot(pd.to_datetime(sub.session_date), sub["IL_group__vs__MTL_group"], label=horizon, lw=1.4)
    ax.axhline(0, color="#a0a0a0")
    ax.legend(frameon=False)
    ax.set_xlim(pd.Timestamp(daily.session_date.min()), pd.Timestamp(daily.session_date.max()))
    ax.set(title="Vantagem Brier diária de IL sobre MTL", ylabel="Brier MTL − Brier IL", xlabel="Pregão")
    ax.grid(alpha=.2)
    fig.savefig(output / "session_advantage.png", dpi=145)
    plt.close(fig)

    brier = tables["brier_decomposition.csv"].query(
        "variant == 'seed_mean' and period == 'pooled' and reference == 'C01' and horizon == 'macro'"
    ).sort_values("brier_delta")
    names = brier.method.replace({"dame_l": "DAME-L", "dame_s_full_raw_structured": "DAME-S"})
    fig, ax = plt.subplots(figsize=(10, 5.5), layout="constrained")
    ax.scatter(brier.linear, names, label="Termo cruzado", color="#247a72")
    ax.scatter(brier.quadratic, names, label="Custo quadrático", color="#ba6843")
    ax.scatter(brier.brier_delta, names, label="Diferença total", marker="|", color="#242b3a", s=110)
    ax.axvline(0, color="#999999")
    ax.set(title="Decomposição da diferença de Brier frente à C01", xlabel="Diferença em Brier macro")
    ax.legend(frameon=False)
    ax.grid(axis="x", alpha=.2)
    fig.savefig(output / "brier_decomposition.png", dpi=145)
    plt.close(fig)

    inference = tables["temporal_inference.csv"].query(
        "metric == 'brier' and horizon == 'macro' and right_method == 'static_eight'"
    )
    fig, ax = plt.subplots(figsize=(10, 5.5), layout="constrained")
    names = list(inference.left_method.unique())
    for offset, size, color in ((-.20, 1, "#247a72"), (0, 3, "#ba6843"), (.20, 5, "#51627e")):
        sub = inference.loc[inference.block_sessions.eq(size)].set_index("left_method").loc[names]
        x = sub.difference_left_minus_right.to_numpy()
        low, high = sub.ci95_low.to_numpy(), sub.ci95_high.to_numpy()
        ax.errorbar(x, np.arange(len(x))+offset, xerr=[x-low, high-x],
                    fmt="o", color=color, label=f"{size} pregão" if size == 1 else f"{size} pregões")
    ax.axvline(0, color="#999999")
    labels = {"dame_l": "DAME-L", "dame_s_full_raw_structured": "DAME-S"}
    ax.set(yticks=range(len(names)), yticklabels=[labels.get(name, name) for name in names],
           xlabel="Diferença de Brier macro",
           title="ICs simultâneos diante da agregação estática C01")
    ax.legend(frameon=False)
    ax.grid(axis="x", alpha=.2)
    fig.savefig(output / "temporal_intervals.png", dpi=145)
    plt.close(fig)


def run(args):
    require(not args.output.exists(), "Output already exists")
    hashes, manifests = {}, {}
    for stage, digest in ((C02, C02_HASH), (C03, C03_HASH)):
        root = args.reports / stage
        check_file(root / "manifest.json", digest)
        manifest = read_json(root / "manifest.json")
        manifests[stage] = manifest
        hashes[f"{stage}/manifest.json"] = digest
        for name, checksum in manifest["output_sha256"].items():
            check_file(root / name, checksum)
            hashes[f"{stage}/{name}"] = checksum
    anchors, arrays, a04 = load_oof(
        oof_partition(args.a04_root), args.reports / "dame-a04-predictive-tensor/manifest.json"
    )
    c02, c03 = manifests[C02], manifests[C03]
    require(all(a04[name] == c02["a04_sha256"][name] == c03["input_sha256"][name] for name in a04),
            "A04 source differs from the frozen comparisons")
    schedule = c03["splits"]
    b03 = args.reports / "dame-b03-linear/manifest.json"
    check_file(b03, B03_SHA256)
    require(schedule == read_json(b03)["splits"], "Outer or inner schedule differs from B03")
    audit = temporal_audit(anchors, [schedule, c02["splits"]])
    expected = expected_panel(anchors, arrays["y_true"], schedule)
    require(len(expected) == 19120 * len(SCALES), "Unexpected paired anchor count")
    (prior, gates), private_hashes = load_archives(args, expected, manifests)
    fit_file = args.c03_root / "fits.json"
    fit_hash = c03["private_output_sha256"][fit_file.name]
    check_file(fit_file, fit_hash)
    checkpoints = read_json(fit_file)
    tensors = {"seed_mean": arrays["P_avg"]} | {
        str(seed): arrays["P"][..., index] for index, seed in enumerate(SEEDS)
    }
    tables = diagnostics_a04(anchors, tensors, arrays["y_true"])
    static = prior.loc[prior.method.eq(STATIC)].set_index(["anchor_index", "horizon"]).p_up
    panel = pd.concat([prior, gates], ignore_index=True)
    adaptive = panel.loc[panel.method.ne(STATIC)].copy()
    adaptive["static_p"] = static.reindex(pd.MultiIndex.from_frame(
        adaptive[["anchor_index", "horizon"]]
    )).to_numpy()
    require(adaptive.static_p.notna().all(), "Static C01 control failed alignment")
    same_seed = diag.frozen_static_panel(gates.loc[gates.variant.ne("seed_mean")], expected,
                                         tensors, checkpoints)
    tables["brier_decomposition.csv"] = pd.concat(
        [diag.summarize_decomposition(adaptive, "C01"),
         diag.summarize_decomposition(same_seed, "C03_same_seed_static")], ignore_index=True
    )
    pairs = [(m, STATIC) for m in (*DAME_OLD, *MODELS)] + list(REPRESENTATION_PAIRS)
    tables["temporal_inference.csv"] = diag.temporal_inference(panel, pairs)
    tables["c03_diagnostics.csv"] = consolidate_c03(args.reports / C03, c03, checkpoints)
    for stage in PRESTAGES:
        hashes[f"{stage}/REPORT.md"] = sha256(args.reports / stage / "REPORT.md")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.output.parent) as temp:
        staged = Path(temp) / "report"
        staged.mkdir()
        for name, data in tables.items():
            data.to_csv(staged / name, index=False, float_format="%.10g")
        figures(tables, staged)
        write_json(staged / "manifest.json", {
            "base_commit": BASE, "local_protocol_commit": PROTOCOL_COMMIT,
            "protocol_sha256": sha256(args.reports / STAGE / "PROTOCOL.md"),
            "source_sha256": {code.name: sha256(code) for code in (Path(__file__), Path(diag.__file__))},
            "a04_sha256": a04, "frozen_report_sha256": hashes,
            "frozen_private_sha256": private_hashes | {f"{C03}/fits.json": fit_hash},
            "versions": {package: importlib.metadata.version(package) for package in
                         ("numpy", "scipy", "pandas", "scikit-learn", "pyarrow", "matplotlib")},
            "evaluation_anchors_per_horizon": len(expected) // len(SCALES),
            "evaluation_sessions": 42, "temporal_audit": audit, "variants": VARIANTS,
            "inference": {"pairs": pairs, "block_sessions": [1, 3, 5], "iterations": 5000, "seed": 42,
                          "point_estimates_per_family": 112},
            "model_fits_or_tuning_performed": False, "may_or_june_accessed": False,
            "legacy_loaded": False, "b0_historical_availability": "NOT_EVALUATED",
            "output_sha256": {file.name: sha256(file) for file in sorted(staged.iterdir())},
        })
        staged.rename(args.output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("a04-root", "c02-root", "c03-root", "reports", "output"):
        parser.add_argument("--" + option, required=True, type=Path)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
