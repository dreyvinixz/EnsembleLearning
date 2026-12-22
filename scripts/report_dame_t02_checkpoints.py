"""Join immutable T02 checkpoint diagnostics with the frozen T01 contrasts."""
from __future__ import annotations

import argparse
import tempfile
from itertools import combinations
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

from scripts.run_dame_t01_robustness import ROOT, read_json, save_new, sha

matplotlib.use("Agg")
from matplotlib import pyplot as plt

PERIODS = {"feb_apr_oof": "Fevereiro–abril · OOF", "may_dev": "Maio · desenvolvimento"}
INDEX = ["job", "seed", "fold", "target", "auxiliaries", "phase", "state",
         "epoch", "updates_within_phase", "cap"]
GEOMETRY = [
    "target_cosine", "target_conflict", "aux_cosine", "aux_conflict", "aux_ratio",
    "target_norm", "mean_gradient_norm", "mean_projection_relative_to_target", "cancellation",
    "target_norm_vs_il",
]
CORE = ["target_cosine", "target_conflict", "aux_ratio",
        "mean_projection_relative_to_target", "cancellation"]


def digest_files(root, record):
    if any(sha(root / name) != digest for name, digest in record["files"].items()):
        raise ValueError(f"Output integrity mismatch: {root}")


def fold_summary(root):
    batches = pd.read_csv(root / "batches.csv", keep_default_na=False)
    for col in ["target_norm", "mean_gradient_norm", "mean_projection_relative_to_target",
                "cancellation"]:
        batches[col] = pd.to_numeric(batches[col])
    groups = batches.groupby(INDEX, as_index=False).agg(
        batches=("batch", "size"), target_norm=("target_norm", "mean"),
        mean_gradient_norm=("mean_gradient_norm", "mean"),
        mean_projection_relative_to_target=("mean_projection_relative_to_target", "mean"),
        cancellation=("cancellation", "mean"),
    )
    pairs = pd.read_csv(root / "pairs.csv")
    roles = pairs.groupby(["job", "fold", "state", "pair_role"], as_index=False).agg(
        cosine=("cosine", "mean"), conflict=("conflict", "mean"), valid=("cosine", "count"),
    )
    for role, prefix in (("target_aux", "target"), ("aux_aux", "aux")):
        role_frame = roles[roles.pair_role.eq(role)].drop(columns="pair_role")
        groups = groups.merge(role_frame.rename(columns={k: f"{prefix}_{k}" for k in
                                                         ("cosine", "conflict", "valid")}),
                              on=["job", "fold", "state"], how="left", validate="one_to_one")
    tasks = pd.read_csv(root / "tasks.csv")
    aux = tasks[tasks.horizon.ne(tasks.target)].groupby(
        ["job", "fold", "state"], as_index=False
    ).norm_ratio_to_target.mean().rename(columns={"norm_ratio_to_target": "aux_ratio"})
    groups = groups.merge(aux, on=["job", "fold", "state"], how="left", validate="one_to_one")
    il = groups[groups.auxiliaries.eq("")][
        ["seed", "fold", "target", "state", "target_norm", "epoch", "updates_within_phase"]
    ].rename(columns={k: f"il_{k}" for k in ("target_norm", "epoch", "updates_within_phase")})
    groups = groups.merge(il, on=["seed", "fold", "target", "state"], validate="many_to_one")
    groups["target_norm_vs_il"] = groups.target_norm / groups.il_target_norm.replace(0, np.nan)
    groups["epoch_delta_vs_il"] = groups.epoch - groups.il_epoch
    groups["updates_delta_vs_il"] = groups.updates_within_phase - groups.il_updates_within_phase
    groups["period"] = np.where(groups.fold.eq("fold04"), "may_dev", "feb_apr_oof")
    groups["contrast"] = [f"b{t}<-{a}" if a else f"b{t}<-il"
                          for t, a in zip(groups.target, groups.auxiliaries, strict=True)]
    return groups


def period_summary(folds, transfer):
    experimental = folds[folds.auxiliaries.ne("")].copy()
    fold_effects = transfer[transfer.period.str.startswith("fold")][
        ["seed", "contrast", "period", "days", "delta_brier_day"]
    ].rename(columns={"period": "fold", "delta_brier_day": "fold_delta_brier_day"})
    joined = experimental.merge(fold_effects, on=["seed", "contrast", "fold"],
                                 validate="many_to_one")
    if len(joined) != len(experimental) or not joined.days.notna().all():
        raise ValueError("Missing T01 fold effects")
    columns = GEOMETRY + ["epoch", "il_epoch", "updates_within_phase", "il_updates_within_phase",
                          "epoch_delta_vs_il", "updates_delta_vs_il", "fold_delta_brier_day"]
    records = []
    for key, frame in joined.groupby(["period", "seed", "contrast", "state"]):
        weighted = {}
        for name in columns:
            valid = frame[name].notna()
            weighted[name] = (np.average(frame.loc[valid, name], weights=frame.loc[valid, "days"])
                              if valid.any() else np.nan)
        row = dict(zip(["period", "seed", "contrast", "state"], key, strict=True))
        records.append(row | weighted | {"folds": len(frame)})
    primary = transfer[transfer.period.isin(PERIODS) & transfer.contrast.str.startswith("b")]
    periods = pd.DataFrame(records).merge(primary, on=["period", "seed", "contrast"],
                                          validate="many_to_one")
    if len(periods) != len(records) or not np.allclose(periods.fold_delta_brier_day,
                                                      periods.delta_brier_day, atol=1e-14, rtol=0):
        raise ValueError("Transfer effects do not reconcile across folds")
    return joined, periods.drop(columns="fold_delta_brier_day")


def asymmetry_summary(primary, transfer, by_fold=False):
    rows = []
    index = ["period", "seed", "state", "fold"] if by_fold else ["period", "seed", "state"]
    for a, b in combinations((5, 10, 15), 2):
        left = primary[primary.contrast.eq(f"b{a}<-b{b}")].set_index(index)
        right = primary[primary.contrast.eq(f"b{b}<-b{a}")].set_index(index)
        values = GEOMETRY + ["epoch_delta_vs_il", "updates_delta_vs_il", "delta_brier_day"]
        delta = left[values].subtract(right[values]).reset_index()
        delta["contrast"] = f"asym_b{a}_b{b}"
        rows.append(delta)
    result = pd.concat(rows, ignore_index=True)
    if by_fold:
        frozen = transfer.rename(columns={"period": "fold"})
        join = ["fold", "seed", "contrast"]
    else:
        frozen = transfer
        join = ["period", "seed", "contrast"]
    check = result.merge(frozen, on=join, suffixes=("", "_frozen"), validate="many_to_one")
    if len(check) != len(result) or not np.allclose(
        check.delta_brier_day, check.delta_brier_day_frozen, atol=1e-14, rtol=0
    ):
        raise ValueError("T01 asymmetry does not reconcile")
    return result


def extra_auxiliary(primary):
    rows = []
    for target, aux in ((5, (10, 15)), (10, (5, 15)), (15, (5, 10))):
        triple = primary[primary.contrast.eq(f"b{target}<-b{aux[0]}+b{aux[1]}")].set_index(
            ["period", "seed", "state"])
        for single in aux:
            duet = primary[primary.contrast.eq(f"b{target}<-b{single}")].set_index(
                ["period", "seed", "state"])
            fields = CORE + ["delta_brier_day", "epoch", "updates_within_phase"]
            delta = triple[fields].subtract(duet[fields]).reset_index()
            rows.append(delta.assign(contrast=f"b{target}:+b{next(h for h in aux if h != single)}|b{single}"))
    return pd.concat(rows, ignore_index=True)


def correlations(frame, family):
    results = []
    for key, group in frame.groupby(["period", "state", "contrast"]):
        for name in CORE + ["epoch_delta_vs_il", "updates_delta_vs_il"]:
            paired = group[[name, "delta_brier_day"]].dropna()
            coefficient = np.nan
            if len(paired) > 2 and paired.nunique().min() > 1:
                coefficient = paired.rank().corr().iloc[0, 1]
            results.append(dict(zip(["period", "state", "contrast"], key, strict=True)) | {
                "family": family, "metric": name, "seeds": len(paired), "spearman": coefficient,
            })
    return pd.DataFrame(results)


def pooled_correlations(frame, family):
    # A descriptive centered-rank summary: remove contrast-level means before
    # computing correlation, without a p value or an independence assumption.
    rows = []
    for (period, state), group in frame.groupby(["period", "state"]):
        for name in CORE:
            sample = group[["contrast", name, "delta_brier_day"]].dropna()
            ranks = sample.groupby("contrast")[[name, "delta_brier_day"]].rank(pct=True)
            centered = ranks - ranks.groupby(sample.contrast).transform("mean")
            rows.append({"period": period, "state": state, "family": family, "metric": name,
                         "seed_contrasts": len(sample), "contrasts": sample.contrast.nunique(),
                         "spearman_centered_ranks": centered.corr().iloc[0, 1]})
    return pd.DataFrame(rows)


def historical_pilot(source):
    records = []
    reference = read_json(ROOT / "reports/dame-t01-t02-consolidation/source-sha256.json")
    for seed in (42, 43):
        path = source / f"grad{seed}.jsonl"
        expected = reference[f"results/dame-t02-b5-gradient-20261217/{path.name}"]
        if sha(path) != expected:
            raise ValueError("Unexpected historical pilot hash")
        df = pd.read_json(path, lines=True)
        df["conflict"] = df.cosine.lt(0).where(df.cosine.notna())
        records.append(df)
    keys = ["seed", "arm", "fold", "phase", "epoch", "h1", "h2"]
    return pd.concat(records).groupby(keys, as_index=False).agg(
        records=("cosine", "size"), valid=("cosine", "count"), cosine_mean=("cosine", "mean"),
        conflict_fraction=("conflict", "mean"), norm1_median=("norm1", "median"),
        norm2_median=("norm2", "median"),
    ).assign(source_policy="snapshot", scope="pilot_historical_only")


def render_figures(primary, asym, pair_groups, collection, out):
    order = read_json(collection / "manifest.json")["design"]["states"]
    fig, axes = plt.subplots(2, 2, figsize=(12, 9), layout="constrained")
    for (period, title), row in zip(PERIODS.items(), axes, strict=True):
        for ax, data, metric, legend in (
            (row[0], primary, "target_cosine", "Cosseno alvo–auxiliar"),
            (row[1], asym, "mean_projection_relative_to_target", "Diferença de projeção relativa"),
        ):
            d = data[data.period.eq(period) & data.state.eq("fit_selected")]
            for contrast, part in d.groupby("contrast"):
                ax.scatter(part[metric], part.delta_brier_day, s=15, alpha=.65, label=contrast)
            ax.axhline(0, linewidth=1, color="#777777")
            ax.set(title=title, xlabel=legend, ylabel="ΔBrier ou assimetria")
            ax.legend(fontsize=7, ncol=2)
    fig.savefig(out / "gradientes-e-transferencia.png", dpi=155)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(12, 6), layout="constrained")
    for (period, title), ax in zip(PERIODS.items(), axes, strict=True):
        table = primary[primary.period.eq(period)].pivot_table(
            index="contrast", columns="state", values="target_cosine").reindex(columns=order)
        image = ax.imshow(table, cmap="RdBu", aspect="auto", vmin=-1, vmax=1)
        ax.set(yticks=range(len(table)), yticklabels=table.index,
               xticks=range(len(order)), xticklabels=order, title=title)
        ax.tick_params(axis="x", labelrotation=35)
    fig.colorbar(image, ax=axes, label="Cosseno médio alvo–auxiliar")
    fig.savefig(out / "compatibilidade.png", dpi=155)
    plt.close(fig)

    fig, axes = plt.subplots(2, 3, figsize=(10, 6), layout="constrained")
    for (period, title), row in zip(PERIODS.items(), axes, strict=True):
        for target, ax in zip((5, 10, 15), row, strict=True):
            selected = pair_groups[pair_groups.period.eq(period)
                                   & pair_groups.state.eq("fit_selected")
                                   & pair_groups.target.eq(target)
                                   & pair_groups.auxiliaries.str.contains("+", regex=False)]
            pair_means = selected.groupby(["h1", "h2"]).cosine_mean.mean()
            matrix = np.eye(3)
            for (h1, h2), value in pair_means.items():
                i, j = [5, 10, 15].index(h1), [5, 10, 15].index(h2)
                matrix[i, j] = matrix[j, i] = value
            image = ax.imshow(matrix, cmap="RdBu", vmin=-1, vmax=1)
            for i in range(3):
                for j in range(3):
                    ax.text(j, i, f"{matrix[i, j]:.2f}", ha="center", va="center",
                            color="white" if abs(matrix[i, j]) > .65 else "black")
            ax.set(xticks=range(3), yticks=range(3), xticklabels=[5, 10, 15],
                   yticklabels=[5, 10, 15], title=f"{title} / B{target}")
    fig.colorbar(image, ax=axes, label="Cosseno médio")
    fig.savefig(out / "matrizes-pares-triplos.png", dpi=155)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4), layout="constrained")
    for (period, title), ax in zip(PERIODS.items(), axes, strict=True):
        data = primary[primary.period.eq(period)]
        for contrast, part in data.groupby("contrast"):
            stat = part.groupby("state").mean(numeric_only=True).reindex(order)
            ax.plot(order, stat.cancellation, marker=".", label=contrast)
        ax.axvline(2.5, color="#888888", linestyle=":")
        ax.set(title=title, ylabel="Cancelamento médio")
        ax.tick_params(axis="x", labelrotation=35)
    axes[1].legend(fontsize=7, ncol=2)
    fig.savefig(out / "cancelamento-por-estado.png", dpi=155)
    plt.close(fig)

    def plot_resource(ax, label, values, field):
        ax.plot(values.seconds, values[field], lw=.7)
        ax.set(xlabel="Tempo (s)", ylabel=label)

    values = pd.read_csv(collection / "telemetry.csv")
    fig, axes = plt.subplots(2, 1, figsize=(11, 5), layout="constrained", sharex=True)
    plot_resource(axes[0], "Utilização GPU (%)", values, "gpu_percent")
    plot_resource(axes[1], "VRAM do dispositivo (MiB)", values, "device_vram_mib")
    fig.savefig(out / "telemetria-gpu.png", dpi=155)
    plt.close(fig)


def table(frame):
    header = "| " + " | ".join(frame.columns) + " |"
    divider = "| " + " | ".join("---" for _ in frame.columns) + " |"
    rows = ["| " + " | ".join(str(v).replace("|", r"\|") for v in row) + " |"
            for row in frame.itertuples(index=False, name=None)]
    return "\n".join([header, divider, *rows])


def write_report(out, tables, manifest, benchmark):
    primary, asym = tables["transfer-by-period"], tables["asymmetry-by-period"]
    blocks = ["# DAME T02.1 · Geometria dos gradientes nos checkpoints GRU",
              """A análise é exploratória e observacional. Os diagnósticos usam os 12 braços, 10 seeds e
quatro folds do T01. Os dois recortes de desenvolvimento são fevereiro–abril (OOF) e maio. O piloto
histórico de B5, seeds 42–43 e política snapshot, foi preservado em tabela separada.

## Método

Para cada fold foram sorteadas oito bateladas de 256 âncoras sem reposição em cada fase, com seed
fixa por fold e fase. Os lotes e seus hashes são comuns às estratégias e tarefas. O ajuste interno
usa o normalizador e pesos por classe dessa fase. O refit usa os seus próprios. A inicialização
do encoder e da cabeça do alvo foi reconstruída e conferida contra as assinaturas de T01. As cinco
medições são inicialização interna, época selecionada, última época interna, inicialização do
refit e refit final. Os pontos de ajuste interno e refit representam otimizações distintas.

Os gradientes são obtidos com autograd sobre a entropia cruzada ponderada por tarefa. A média
uniforme continua sendo a regra do T01. Cancelamento é 1 − ||Σg||/Σ||g||.
A projeção relativa da média sobre o alvo é o produto interno da média com o gradiente-alvo
dividido pela norma do alvo ao quadrado. A referência geométrica IL é 1 quando a norma é positiva.
Um conflito é cosseno menor que zero. Normas nulas não entram no denominador dos cossenos ou
razões correspondentes, e as contagens ficam no CSV.
Os hashes dos checkpoints e estados conferem, os pesos permanecem iguais antes e depois de
cada diagnóstico e nenhum parâmetro recebe .grad. Nenhum otimizador é executado.

As médias primeiro resumem lotes por seed, fold, braço e estado. No nível do período, folds são
ponderados pelo número de pregões usado no Brier. As correlações de Spearman por contraste usam
as seeds como unidades descritivas. O resumo conjunto centra os ranks dentro de cada contraste
para evitar que diferenças de nível dominem a associação. Nenhuma correlação é usada como teste
confirmatório. A associação por fold e as diferenças de épocas e atualizações versus IL estão
nos CSVs. Estados selecionados em épocas diferentes podem refletir estágios de convergência
distintos. Gradientes locais não identificam o efeito da atualização AdamW, a causa da
transferência, ou o efeito de mudar a ponderação. A cobertura dos intervalos no T01 ficou
abaixo do nominal e maio permanece desenvolvimento.

## Recursos"""]
    total = pd.DataFrame(manifest["measurements"]).round(3)
    benchmarks = pd.DataFrame(benchmark["measurements"]).round(3)
    fields = ["jobs", "wall_seconds", "state_batches", "state_batches_per_second",
              "gpu_percent_mean", "gpu_percent_max", "device_vram_mib_max",
              "worker_rss_mib_max", "worker_cuda_allocated_mib_max"]
    blocks.extend([f"Benchmark curto ({benchmarks.units.iloc[0]} unidades por configuração):",
                   table(benchmarks[fields]), "Coleta completa:", table(total[fields]),
                   ("A telemetria amostra o dispositivo inteiro, incluindo processos de fundo. "
                   "O pico RSS é por processo. Os tempos incluem inicialização dos workers e "
                   "coleta. A verificação prévia dos hashes fica fora da janela do benchmark.")])
    for period, title in PERIODS.items():
        blocks.append(f"## {title}\n\nEstado interno selecionado. Médias sobre as dez seeds.")
        columns = ["delta_brier_day", "target_cosine", "target_conflict", "aux_ratio",
                   "mean_projection_relative_to_target", "cancellation", "epoch_delta_vs_il",
                   "updates_delta_vs_il"]
        for label, data in (("Transferência", primary), ("Assimetria", asym)):
            d = data[data.state.eq("fit_selected") & data.period.eq(period)]
            summary = d.groupby("contrast")[columns].mean().round(6).reset_index()
            blocks.extend([f"### {label}", table(summary)])
    blocks.append("## Leitura dos resultados")
    fit = primary[primary.state.eq("fit_selected")]
    for period, title in PERIODS.items():
        effects = fit[fit.period.eq(period)].groupby("contrast").mean(numeric_only=True)
        best = effects.delta_brier_day.idxmin()
        aligned = effects.target_cosine.idxmax()
        blocks.append(
            f"Em **{title}**, o maior ganho médio foi {best} "
            f"(ΔBrier {effects.loc[best, 'delta_brier_day']:+.6f}, "
            f"cosseno {effects.loc[best, 'target_cosine']:.3f}). "
            f"O braço de maior cosseno foi {aligned} "
            f"(cosseno {effects.loc[aligned, 'target_cosine']:.3f}, "
            f"ΔBrier {effects.loc[aligned, 'delta_brier_day']:+.6f})."
        )
    evolution = primary.groupby(["period", "state"])[CORE].mean().reset_index().round(4)
    blocks.extend([
        ("A tabela resume a evolução observada nos estados salvos. Os resultados permitem "
         "comparar alinhamento e cancelamento entre estados, sem identificar quando as mudanças surgiram."),
        table(evolution),
        ("Diferenças de épocas efetivas também afetam a comparação entre estados selecionados. "
         "A interpretação usa as diferenças registradas de épocas e atualizações por seed e fold."),
    ])
    blocks.append("## Associação e interferência no estado interno selecionado")
    centered = tables["associations-pooled"]
    centered = centered[centered.state.eq("fit_selected")].pivot(
        index=["period", "family"], columns="metric", values="spearman_centered_ranks",
    )
    blocks.extend([
        ("Correlação dos ranks centrados dentro do contraste. Para a família primária, "
         "valores negativos relacionam valores maiores da métrica a Brier mais favorável ao MTL."),
        table(centered.reset_index().round(3)),
        "### Acréscimo de uma segunda auxiliar",
        ("Cada linha subtrai a geometria do braço de auxiliar único da geometria do braço triplo. "
         "O ΔBrier incremental é a diferença dos dois efeitos estimados no T01."),
    ])
    extra = tables["second-auxiliary"]
    columns = ["delta_brier_day", "target_cosine", "target_conflict", "cancellation",
               "mean_projection_relative_to_target", "updates_within_phase"]
    blocks.append(table(extra[extra.state.eq("fit_selected")].groupby(
        ["period", "contrast"])[columns].mean().round(6).reset_index()))
    blocks.extend(["## Figuras e tabelas", """- [Compatibilidade](compatibilidade.png) e [matrizes dos braços triplos](matrizes-pares-triplos.png)
- [Gradientes e transferência](gradientes-e-transferencia.png)
- [Cancelamento por estado](cancelamento-por-estado.png)
- [Telemetria GPU](telemetria-gpu.png)
- [Associações por contraste](associations.csv) e [resumo centrado](associations-pooled.csv)
- [Comparações da segunda auxiliar](second-auxiliary.csv)
- [Piloto histórico separado](historical-pilot.csv)
- [Manifesto da análise](analysis-manifest.json)
- Reprodução e comandos em docs/dame-t02-checkpoint-gradients.md."""])
    (out / "RELATORIO.md").write_text("\n\n".join(blocks) + "\n")


def verify_benchmark_overlap(collection, benchmark, workers):
    benchmark_keys = pd.read_csv(benchmark / f"states-j{workers}.csv")[["job", "fold"]].drop_duplicates()
    sort_keys = ["job", "fold", "state"]
    expected = {"tasks": 38400, "pairs": 24000, "batches": 19200, "states": 2400}
    for name, count in expected.items():
        full = pd.read_csv(collection / f"{name}.csv")
        small = pd.read_csv(benchmark / f"{name}-j{workers}.csv")
        if len(full) != count:
            raise ValueError(f"Incomplete collection: {name}")
        matched = full.merge(benchmark_keys, on=["job", "fold"], validate="many_to_one")
        keys = sort_keys + [k for k in ("batch", "horizon", "h1", "h2") if k in small]
        pd.testing.assert_frame_equal(
            matched.sort_values(keys).reset_index(drop=True),
            small.sort_values(keys).reset_index(drop=True),
            check_exact=False, rtol=1e-7, atol=1e-10,
        )


def generate(args, out):
    manifest = read_json(args.collection / "manifest.json")
    benchmark = read_json(args.benchmark / "manifest.json")
    digest_files(args.collection, manifest)
    digest_files(args.benchmark, benchmark)
    if (manifest["benchmark"] or not benchmark["benchmark"]
            or manifest["source_transfer_sha256"] != sha(args.transfer)):
        raise ValueError("Collection or transfer provenance mismatch")
    for key in ("source_campaign_sha256", "source_selection_sha256", "source_analysis_sha256",
                "source_snapshot_sha256", "source_transfer_sha256", "design", "device_uuid"):
        if manifest[key] != benchmark[key]:
            raise ValueError(f"Benchmark/collection mismatch: {key}")
    verify_benchmark_overlap(args.collection, args.benchmark, manifest["measurements"][0]["jobs"])
    groups = fold_summary(args.collection)
    if len(groups) != 2400 or not groups.batches.eq(8).all():
        raise ValueError("Expected all T02 state measurements")
    transfer = pd.read_csv(args.transfer)
    by_fold, primary = period_summary(groups, transfer)
    asym = asymmetry_summary(primary, transfer)
    asym_folds = asymmetry_summary(
        by_fold.rename(columns={"fold_delta_brier_day": "delta_brier_day"}), transfer, by_fold=True,
    )
    pairs = pd.read_csv(args.collection / "pairs.csv")
    pair_groups = pairs.groupby(INDEX + ["h1", "h2", "pair_role"], as_index=False).agg(
        cosine_mean=("cosine", "mean"), cosine_median=("cosine", "median"),
        conflict_fraction=("conflict", "mean"), valid_cosines=("cosine", "count"),
    )
    pair_groups["period"] = np.where(pair_groups.fold.eq("fold04"), "may_dev", "feb_apr_oof")
    tables = {
        "diagnostics-by-fold": groups, "transfer-by-fold": by_fold,
        "transfer-by-period": primary, "asymmetry-by-period": asym,
        "asymmetry-by-fold": asym_folds, "pairs-by-fold": pair_groups,
        "second-auxiliary": extra_auxiliary(primary),
        "associations": pd.concat([correlations(primary, "primary"), correlations(asym, "asymmetry")]),
        "associations-pooled": pd.concat([pooled_correlations(primary, "primary"),
                                          pooled_correlations(asym, "asymmetry")]),
        "historical-pilot": historical_pilot(args.pilot),
    }
    for name, frame in tables.items():
        frame.to_csv(out / f"{name}.csv", index=False)
    render_figures(primary, asym, pair_groups, args.collection, out)
    write_report(out, tables, manifest, benchmark)
    save_new(out / "analysis-manifest.json", {
        "collection_manifest_sha256": sha(args.collection / "manifest.json"),
        "benchmark_manifest_sha256": sha(args.benchmark / "manifest.json"),
        "transfer_sha256": sha(args.transfer), "analysis_code_sha256": sha(Path(__file__)),
        "pilot_sha256": {p.name: sha(p) for p in (args.pilot / "grad42.jsonl", args.pilot / "grad43.jsonl")},
        "status": "exploratory_observational", "parameter_updates": 0,
        "output_sha256": {p.name: sha(p) for p in sorted(out.iterdir())},
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("collection", "benchmark", "transfer", "pilot", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.mkdir()
    try:
        with tempfile.TemporaryDirectory(dir=args.output.parent) as tmp:
            staged = Path(tmp) / "analysis"
            staged.mkdir()
            generate(args, staged)
            staged.replace(args.output)
    except BaseException:
        args.output.rmdir()
        raise


if __name__ == "__main__":
    main()
