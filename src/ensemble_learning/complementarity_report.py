"""Aggregate B01 reporting and figures; never persist observation-level predictions."""

import json

import numpy as np

from ensemble_learning.complementarity import BASE, HORIZONS, PARTITION, advantage, sha256


def figures(root, anchors, arrays, comp, sessions, oracle):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    primary = comp.loc[comp.seed.eq("seed_average")]
    group = sessions.loc[sessions.seed.eq("seed_average") & sessions.architecture.eq("group")]
    n = len(anchors)
    ns = anchors.session_date.nunique()

    def save(fig, name):
        fig.tight_layout()
        for extension in ("png", "pdf"):
            fig.savefig(root / f"{name}.{extension}", dpi=200)
        plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(10, 4.5))
    for ax, metric, title in zip(
        axes, ("probability_correlation", "residual_correlation"),
        ("Prediction Pearson r", "Residual Pearson r"), strict=True,
    ):
        mat = primary.pivot(index="architecture", columns="horizon", values=metric)
        mat = mat.reindex(index=["mlp", "cnn1d", "lstm", "gru", "group"],
                          columns=list(HORIZONS))
        image = ax.imshow(mat.to_numpy(dtype=float), vmin=-1, vmax=1, cmap="coolwarm")
        for i in range(len(mat)):
            for j in range(3):
                ax.text(j, i, f"{mat.iloc[i, j]:.2f}", ha="center", va="center")
        ax.set(xticks=range(3), xticklabels=HORIZONS, yticks=range(len(mat)),
               yticklabels=mat.index, title=title)
        fig.colorbar(image, ax=ax)
    fig.suptitle(f"IL versus MTL, seed averages; {n:,} matched anchors per cell")
    save(fig, "correlation_heatmaps")

    fig, ax = plt.subplots(figsize=(11, 4))
    for h in HORIZONS:
        s = group.loc[group.horizon.eq(h)].sort_values("session_date")
        ax.plot(range(len(s)), s.delta_mean, label=h)
    ax.axhline(0, color="gray", linewidth=1)
    ax.set(xlabel="Trading session index (chronological)", ylabel="Mean Brier difference (IL gain)",
           title=f"Relative advantage within session; {ns} sessions, {n:,} anchors per horizon")
    ax.legend()
    save(fig, "session_advantage")

    fig, axes = plt.subplots(1, 3, figsize=(12, 4), sharey=True)
    y, p = arrays["y_true"].astype(float), arrays["P_group"]
    for h, ax in enumerate(axes):
        _, delta = advantage(y[:, h], p[:, 0, h], p[:, 1, h])
        ax.hist(delta, bins=50, range=(-1, 1), weights=np.ones(n) / n)
        ax.axvline(0, color="gray", linewidth=1)
        ax.set(title=HORIZONS[h], xlabel="Brier difference (IL gain)")
    axes[0].set_ylabel("Fraction of observations per bin")
    fig.suptitle(f"Group relative advantage; observation weighted, {n:,} anchors per horizon")
    save(fig, "advantage_distributions")

    fig, ax = plt.subplots(figsize=(7, 5))
    for h in HORIZONS:
        s = group.loc[group.horizon.eq(h)]
        ax.scatter(s.mean_abs_probability_disagreement, s.delta_mean, label=h, alpha=.65)
    ax.axhline(0, color="gray", linewidth=1)
    ax.set(xlabel="Session mean absolute probability disagreement",
           ylabel="Session mean Brier difference (IL gain)",
           title=f"One point per session and horizon ({ns} sessions)")
    ax.legend()
    save(fig, "disagreement_advantage")

    fig, ax = plt.subplots(figsize=(10, 5))
    o = oracle.loc[oracle.seed.eq("seed_average")]
    methods = ["il", "mtl", "uniform", "best_fixed", "session_oracle", "observation_oracle"]
    for i, method in enumerate(methods):
        subset = o.loc[o.method.eq(method)].set_index("horizon").reindex(HORIZONS)
        ax.bar(np.arange(3) + (i - 2.5) * .12, subset.brier, width=.12, label=method)
    ax.set(xticks=range(3), xticklabels=HORIZONS, ylabel="Observation-weighted Brier loss",
           title=f"Retrospective group oracles (non-deployable); {n:,} anchors per horizon")
    ax.legend(fontsize=8)
    save(fig, "oracle_comparison")


def write_report(root, anchors, arrays, tables, hashes, manifest_hash):
    root.mkdir(parents=True, exist_ok=True)
    if (root / "metrics.json").exists():
        raise FileExistsError("Refusing to overwrite completed B01 results")
    comp, sessions, months, dependence, oracle = tables
    names = ("complementarity", "session_advantage", "month_advantage",
             "cross_horizon_dependence", "oracle_comparison")
    for name, table in zip(names, tables, strict=True):
        table.to_csv(root / f"{name}.csv", index=False)
    metrics = {name: json.loads(table.to_json(orient="records", double_precision=15))
               for name, table in zip(names, tables, strict=True)}
    (root / "metrics.json").write_text(json.dumps(metrics, indent=2, allow_nan=False) + "\n")
    figures(root, anchors, arrays, comp, sessions, oracle)
    primary = comp.loc[comp.seed.eq("seed_average") & comp.architecture.eq("group")]
    o = oracle.loc[oracle.seed.eq("seed_average")]
    n, ns = len(anchors), anchors.session_date.nunique()
    text = [
        "# B01 — IL/MTL predictive complementarity",
        "",
        f"OOF only: {n:,} anchors per horizon across {ns} trading sessions. "
        "Positive delta means lower IL Brier loss. All values are descriptive.",
        "",
        "| Horizon | IL MCC | MTL MCC | Prob. r | Residual r | Disagreement | "
        "Double fault | Mean delta | Equal-session delta |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in primary.itertuples():
        text.append(f"| {row.horizon} | {row.il_mcc:.6f} | {row.mtl_mcc:.6f} | "
                    f"{row.probability_correlation} | {row.residual_correlation} | "
                    f"{row.classification_disagreement:.6f} | {row.double_fault:.6f} | "
                    f"{row.delta_mean:.6f} | {row.equal_session_delta_mean:.6f} |")
    text += ["", "## Hindsight comparisons", "",
             "| Horizon | Method | Brier | Gain vs fixed | Gain vs uniform |",
             "|---|---|---:|---:|---:|"]
    for row in o.itertuples():
        text.append(f"| {row.horizon} | {row.method} | {row.brier:.6f} | "
                    f"{row.gain_over_best_fixed:.6f} | {row.gain_over_uniform:.6f} |")
    text += [
        "", "## Interpretation and definitions", "",
        "See the full tables for architecture/horizon variation, the two separate seed "
        "sensitivity analyses, and month/session summaries. The main analysis uses seed "
        "averages, not pooled seed observations. Group probabilities weight architectures "
        "uniformly. Residuals are y minus p. Hard classifications use p >= 0.5. Joint "
        "correctness columns are proportions; double fault means both predictions are wrong. "
        "Constant-vector correlations are undefined. Dispersion uses population SD.",
        "",
        "Brier and relative advantage use raw probabilities; log loss clips to [1e-7, 1-1e-7]. "
        "Observation-weighted statistics weight each matched anchor equally. Equal-session "
        "statistics average within-session quantities over sessions. Lag-one correlation "
        "uses chronologically consecutive observed trading sessions, including fold transitions. "
        "Cross-horizon correlations pair the same anchors or the same session means.",
        "",
        "Best fixed selects a single strategy for each horizon retrospectively using all OOF "
        "observations. Session and observation oracles use realized Brier losses at their "
        "respective granularity; exact ties select IL. None is deployable. Positive oracle "
        "gains describe hindsight opportunity only, not prospectively learnable gains. "
        "Comparisons do not identify causal negative transfer. Weak or negative results "
        "are retained. B0 historical availability remains NOT_EVALUATED. No May, June, "
        "legacy predictions, model fitting, or gate implementation.",
        "",
        "## Reproduce", "",
        "```bash",
        "PYTHONPATH=src python -m ensemble_learning.complementarity \\",
        "  --tensor-root results/dame-a04-predictive-tensor \\",
        "  --manifest reports/dame-a04-predictive-tensor/manifest.json \\",
        "  --output reports/dame-b01-complementarity",
        "```", "",
    ]
    (root / "REPORT.md").write_text("\n".join(text), encoding="utf-8")
    resumo = [
        "# B01 — Resumo", "",
        f"Análise descritiva OOF de {n:,} âncoras por horizonte e {ns} sessões.",
        "", "Delta positivo favorece IL em Brier; valores negativos favorecem MTL.", "",
    ]
    for row in primary.itertuples():
        resumo.append(f"- {row.horizon}: delta médio = {row.delta_mean:.6f}; "
                      f"discordância = {row.classification_disagreement:.6f}; "
                      f"delta por sessão = {row.equal_session_delta_mean:.6f}.")
    resumo += ["", "Oráculos retrospectivos não são métodos implantáveis. "
               "Não demonstram ganho prospectivo de um gate nem transferência negativa causal. "
               "B0 permanece NOT_EVALUATED; maio e junho não foram acessados.", ""]
    (root / "RESUMO.md").write_text("\n".join(resumo), encoding="utf-8")
    manifest = {
        "base_commit": BASE, "partition": PARTITION, "anchors_per_horizon": n,
        "sessions": int(ns), "a04_manifest_sha256": manifest_hash, "inputs_sha256": hashes,
        "b0_historical_availability": "NOT_EVALUATED", "may_accessed": False,
        "test_june_accessed": False, "legacy_accessed": False, "trained": False,
        "identity_absolute_tolerance": 1e-15, "threshold": 0.5, "log_loss_clip": 1e-7,
        "output_sha256": {p.name: sha256(p) for p in sorted(root.iterdir())
                          if p.is_file() and p.name != "manifest.json"},
    }
    (root / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
