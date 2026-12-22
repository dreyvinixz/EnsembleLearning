"""Validate the T02.2 pilot against archived T01/T02.1 and report longitudinal evidence."""
from __future__ import annotations

import argparse
import json
import tempfile
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
import torch

from scripts.run_dame_t01_robustness import read_json, save_new, sha
from scripts.run_dame_t02_dynamics import DESIGN, verify_attempt

matplotlib.use("Agg")
from matplotlib import pyplot as plt


def check(condition, message):
    if not condition:
        raise ValueError(message)


def exact(a, b, context):
    check(type(a) is type(b), f"Type changed: {context}")
    if isinstance(a, torch.Tensor):
        check(a.dtype == b.dtype and torch.equal(a, b), f"Tensor changed: {context}")
    elif isinstance(a, dict):
        check(a.keys() == b.keys(), f"Keys changed: {context}")
        for key in a:
            exact(a[key], b[key], f"{context}/{key}")
    elif isinstance(a, (tuple, list)):
        check(len(a) == len(b), f"Length changed: {context}")
        for i, (v, w) in enumerate(zip(a, b, strict=True)):
            exact(v, w, f"{context}/{i}")
    else:
        check(a == b, f"Value changed: {context}")


def metrics_json(value):
    if isinstance(value, list):
        return [metrics_json(x) for x in value]
    if isinstance(value, dict):
        return {k: metrics_json(v) for k, v in value.items() if not k.endswith("_seconds")}
    return value


def compare_run(original, replay):
    a, b = (read_json(p / "manifest.json") for p in (original, replay))
    exact(metrics_json(a["folds"]), metrics_json(b["folds"]), f"{replay.name}/folds")
    history = [pd.read_csv(p / "training_history.csv", float_precision="round_trip").drop(
        columns="epoch_seconds") for p in (original, replay)]
    pd.testing.assert_frame_equal(*history, check_exact=True)
    names = sorted(p.name for p in (original / "checkpoints").glob("*.pt"))
    check(names == sorted(p.name for p in (replay / "checkpoints").glob("*.pt")),
          "Checkpoint roster differs")
    for name in names:
        x, y = (torch.load(p / "checkpoints" / name, map_location="cpu", weights_only=True)
                for p in (original, replay))
        exact(x, y, f"{replay.name}/{name}")
    if (original / "predictions.parquet").exists():
        pd.testing.assert_frame_equal(pd.read_parquet(original / "predictions.parquet"),
                                      pd.read_parquet(replay / "predictions.parquet"), check_exact=True)
        exact(*(metrics_json(read_json(p / "metrics.json")) for p in (original, replay)),
              f"{replay.name}/metrics")
    return b["folds"], len(names)


def trace(arm, folds):
    records = []
    for source_phase in ("probe", "final"):
        path = arm / f"{source_phase}-gradients.jsonl"
        with path.open() as stream:
            for line in stream:
                r = json.loads(line)
                if r["kind"] == "selection":
                    continue
                records.append({"job": arm.name, **r})
    groups = {(f["fold"], phase): f[key] for f in folds for phase, key in
              (("fit", "epochs_run"), ("refit", "refit_epochs"))}
    for (fold, phase), cap in groups.items():
        subset = [r for r in records if r["fold"] == fold and r["phase"] == phase]
        fixed = [r for r in subset if r["kind"] == "fixed"]
        guards = [r for r in subset if r["kind"] == "guard"]
        actual = [r for r in subset if r["kind"] == "actual"]
        check(len(fixed) == (cap+1)*8 and len(guards) == cap+1 and actual,
              "Incomplete longitudinal observation")
        check([r["epoch"] for r in guards] == list(range(cap+1)), "Missing epoch guard")
        check(actual[-1]["step"] == guards[-1]["adamw_steps"][0], "Final update count differs")
        check(len({(r["epoch"], r["batch"]) for r in fixed}) == len(fixed),
              "Duplicate fixed observation")
    return records


def flatten(records):
    groups, tasks, pairs = [], [], []
    for record in records:
        if record["kind"] == "guard":
            continue
        meta = {k: v for k, v in record.items() if k not in ("pairs", "tasks", "geometry")}
        groups.append(meta | record["geometry"])
        tasks.extend(meta | row for row in record["tasks"])
        pairs.extend(meta | row for row in record["pairs"])
    return [pd.DataFrame(rows) for rows in (groups, tasks, pairs)]


def reconcile(groups, tasks, pairs, folds, reference, design):
    keys = ["job", "fold", "phase", "epoch", "batch", "batch_sha256"]
    mapping = []
    for arm, fold in folds:
        for state, phase, epoch in (
            ("fit_initial", "fit", 0), ("fit_selected", "fit", fold["best_epoch"]),
            ("fit_last", "fit", fold["epochs_run"]), ("refit_initial", "refit", 0),
            ("refit_final", "refit", fold["refit_epochs"]),
        ):
            mapping.append({"job": arm, "fold": fold["fold"], "phase": phase,
                            "epoch": epoch, "state": state})
    mapframe = pd.DataFrame(mapping)
    counts = {}
    for name, table, extra, numeric in (
        ("batches", groups, [], ["target_norm", "mean_gradient_norm", "cancellation",
                                  "mean_projection_relative_to_target", "mean_projection_on_target"]),
        ("tasks", tasks, ["horizon"], ["norm", "norm_ratio_to_target", "projection_on_target",
                                       "coefficient_on_target"]),
        ("pairs", pairs, ["h1", "h2", "pair_role", "conflict"], ["cosine"]),
    ):
        base = pd.read_csv(reference / f"{name}.csv")
        base = base[base.job.isin(mapframe.job)]
        current = table[table.kind.eq("fixed")].merge(mapframe, on=keys[:4], validate="many_to_many")
        joint = current.merge(base, on=[*keys, "state", *extra], validate="one_to_one",
                              suffixes=("", "_reference"))
        check(len(joint) == len(base) == len(current), f"Unmatched T02.1 {name}")
        for col in numeric:
            np.testing.assert_allclose(joint[col], joint[f"{col}_reference"],
                                       equal_nan=True, **design["numeric_reference"])
        if name == "batches":
            state_index = pd.read_csv(reference / "states.csv")
            states = joint.merge(state_index[["job", "fold", "state", "state_sha256"]],
                                 on=["job", "fold", "state"], validate="many_to_one",
                                 suffixes=("", "_reference"))
            check(states.state_sha256.eq(states.state_sha256_reference).all(), "T02.1 state differs")
        counts[name] = len(joint)
    return counts


def write_tables(out, groups, tasks, pairs, effects, jobs):
    for name, frame in (("batches", groups), ("tasks", tasks), ("pairs", pairs)):
        frame.assign(period=np.where(frame.fold.eq("fold04"), "may_dev", "feb_apr_oof")).to_csv(
            out / f"{name}.csv", index=False)
    fixed_pairs = pairs[pairs.kind.eq("fixed")].copy()
    fixed_pairs["prior_conflict"] = fixed_pairs.groupby(
        ["job", "fold", "phase", "batch", "h1", "h2"]).conflict.shift()
    fixed_pairs["persisted"] = fixed_pairs.conflict.where(fixed_pairs.prior_conflict.eq(True))
    summary = fixed_pairs.groupby(["job", "fold", "phase", "epoch"], as_index=False).agg(
        cosine=("cosine", "mean"), conflict=("conflict", "mean"), persistence=("persisted", "mean"),
    )
    summary["period"] = np.where(summary.fold.eq("fold04"), "may_dev", "feb_apr_oof")
    geometry = groups[groups.kind.eq("fixed")].groupby(
        ["job", "fold", "phase", "epoch"], as_index=False).agg(
            cancellation=("cancellation", "mean"),
            relative_projection=("mean_projection_relative_to_target", "mean"),
        )
    summary = geometry.merge(summary, on=["job", "fold", "phase", "epoch"], how="left",
                             validate="one_to_one")
    summary["period"] = np.where(summary.fold.eq("fold04"), "may_dev", "feb_apr_oof")
    job_meta = []
    for name, job in jobs.items():
        target = int(job["target_horizon"])
        auxiliaries = [int(h) for h in job["auxiliary_horizons"]]
        job_meta.append({"job": name, "seed": int(job["seed"]), "target": target,
                         "contrast": (f"b{target}<-" + "+".join(f"b{h}" for h in auxiliaries)
                                      if auxiliaries else None)})
    summary = summary.merge(pd.DataFrame(job_meta), on="job", how="left", validate="many_to_one")
    total = summary.groupby(["job", "fold", "phase"]).epoch.transform("max")
    summary["fraction_completed"] = summary.epoch / total
    summary.to_csv(out / "by-fold-epoch.csv", index=False)
    effect_rows = pd.read_csv(effects)
    reduced = summary[summary.contrast.notna()].groupby(
        ["job", "seed", "fold", "phase", "period", "contrast"], as_index=False).agg(
            mean_cosine=("cosine", "mean"), mean_conflict=("conflict", "mean"),
            persistence=("persistence", "mean"), final_epoch=("epoch", "max"),
            mean_cancellation=("cancellation", "mean"),
            relative_projection=("relative_projection", "mean"),
        )
    source = effect_rows[["seed", "period", "contrast", "delta_brier_day"]]
    reduced.merge(source, on=["seed", "period", "contrast"], validate="many_to_one").to_csv(
        out / ("transfer-gradient-by-seed-fold.csv" if len(jobs) > 4
               else "pilot-transfer-by-fold.csv"), index=False)

    fig, axes = plt.subplots(2, 2, figsize=(11, 7), layout="constrained")
    for col, phase in enumerate(("fit", "refit")):
        for row, metric in enumerate(("cosine", "relative_projection")):
            ax = axes[row, col]
            selected = summary[summary.phase.eq(phase) & summary.contrast.notna()]
            for (contrast, period), frame in selected.groupby(["contrast", "period"]):
                values = frame.groupby("epoch")[metric].mean()
                if values.notna().any():
                    ax.plot(values.index, values, label=f"{contrast} {period}",
                            linestyle="--" if period == "may_dev" else "-")
            ax.set(title=f"{phase} / {metric}", xlabel="Época efetiva")
    axes[0, 0].legend(fontsize=7)
    fig.savefig(out / "trajetorias-piloto.png", dpi=150)
    plt.close(fig)

    actual = groups[groups.kind.eq("actual")].copy()
    actual["period"] = np.where(actual.fold.eq("fold04"), "may_dev", "feb_apr_oof")
    columns = ["update_norm", "update_cosine_target_negative", "update_cosine_mean_negative",
               "mean_gradient_norm"]
    profile = actual.groupby(["job", "period", "phase", "epoch"], as_index=False)[columns].mean()
    profile = profile.merge(summary[["job", "period", "contrast"]].drop_duplicates(),
                            on=["job", "period"], validate="many_to_one")
    profile.to_csv(out / "adamw-by-epoch.csv", index=False)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), layout="constrained")
    for phase, ax in zip(("fit", "refit"), axes, strict=True):
        selected = profile[profile.phase.eq(phase) & profile.contrast.notna()]
        for (contrast, period), frame in selected.groupby(["contrast", "period"]):
            ax.plot(frame.epoch, frame.update_cosine_target_negative,
                    linestyle="--" if period == "may_dev" else "-",
                    label=f"{contrast} {period}")
        ax.set(xlabel="Época efetiva", ylabel="Cosseno do deslocamento com −gradiente-alvo",
               title=phase)
    axes[0].legend(fontsize=6)
    fig.savefig(out / "trajetorias-adamw.png", dpi=150)
    plt.close(fig)


def write_transfer_analysis(out, effects):
    """Summarize gradient/transfer associations at the seed level, not anchor level."""
    gradients = pd.read_csv(out / "transfer-gradient-by-seed-fold.csv")
    effects = pd.read_csv(effects)
    metrics = ["mean_cosine", "mean_conflict", "persistence", "mean_cancellation",
               "relative_projection", "final_epoch"]
    seed = gradients.groupby(["seed", "period", "phase", "contrast"], as_index=False)[
        [*metrics, "delta_brier_day"]].mean()
    seed.to_csv(out / "seed-level-transfer-gradients.csv", index=False)
    summary = seed.groupby(["period", "phase", "contrast"], as_index=False).agg(
        n_seeds=("seed", "nunique"), delta_brier_mean=("delta_brier_day", "mean"),
        delta_brier_sd=("delta_brier_day", "std"),
        mtl_worse_seeds=("delta_brier_day", lambda x: int((x > 0).sum())),
        mtl_better_seeds=("delta_brier_day", lambda x: int((x < 0).sum())),
        mean_cosine=("mean_cosine", "mean"), cosine_sd=("mean_cosine", "std"),
        conflict_rate=("mean_conflict", "mean"), conflict_sd=("mean_conflict", "std"),
        persistence=("persistence", "mean"), cancellation=("mean_cancellation", "mean"),
        relative_projection=("relative_projection", "mean"),
        effective_epochs=("final_epoch", "mean"),
    )
    summary.to_csv(out / "transfer-gradient-summary.csv", index=False)
    corr_rows = []
    for (period, phase, contrast), frame in seed.groupby(["period", "phase", "contrast"]):
        for metric in metrics[:-1]:
            aligned = frame[[metric, "delta_brier_day"]].dropna()
            rho = (aligned[metric].corr(aligned.delta_brier_day, method="spearman")
                   if aligned[metric].nunique() > 1 and aligned.delta_brier_day.nunique() > 1
                   else np.nan)
            corr_rows.append({"period": period, "phase": phase, "contrast": contrast,
                              "metric": metric, "n_seeds": len(aligned),
                              "spearman_rho": rho})
    pd.DataFrame(corr_rows).to_csv(out / "seed-level-associations.csv", index=False)

    directions = {
        "asym_b5_b10": ("b5<-b10", "b10<-b5"),
        "asym_b5_b15": ("b5<-b15", "b15<-b5"),
        "asym_b10_b15": ("b10<-b15", "b15<-b10"),
    }
    wide = gradients.pivot(index=["seed", "fold", "phase", "period"], columns="contrast",
                           values=metrics)
    asym_rows = []
    for name, (forward, reverse) in directions.items():
        for metric in metrics:
            col_a, col_b = (wide[(metric, forward)], wide[(metric, reverse)])
            diff = col_a - col_b
            for index, value in diff.items():
                asym_rows.append(dict(zip(["seed", "fold", "phase", "period"], index,
                                          strict=True)) | {"asymmetry": name, "metric": metric,
                                                            "gradient_difference": value})
    asym = pd.DataFrame(asym_rows)
    brier_asym = effects[effects.contrast.str.startswith("asym_")][
        ["seed", "period", "contrast", "delta_brier_day"]].rename(
            columns={"contrast": "asymmetry"})
    asym = asym.merge(brier_asym, on=["seed", "period", "asymmetry"], how="left",
                      validate="many_to_one")
    asym.to_csv(out / "directional-asymmetry.csv", index=False)
    asym_seed = asym.groupby(["seed", "period", "phase", "asymmetry", "metric"],
                             as_index=False).agg(
        gradient_difference=("gradient_difference", "mean"),
        delta_brier_asymmetry=("delta_brier_day", "mean"))
    asym_seed.to_csv(out / "directional-asymmetry-by-seed.csv", index=False)
    asym_seed.groupby(["period", "phase", "asymmetry", "metric"], as_index=False).agg(
        n_seeds=("seed", "nunique"), mean_gradient_difference=("gradient_difference", "mean"),
        sd_gradient_difference=("gradient_difference", "std"),
        mean_delta_brier_asymmetry=("delta_brier_asymmetry", "mean"),
        sd_delta_brier_asymmetry=("delta_brier_asymmetry", "std"),
    ).to_csv(out / "directional-asymmetry-summary.csv", index=False)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4), layout="constrained", sharey=True)
    for period, ax in zip(("feb_apr_oof", "may_dev"), axes, strict=True):
        subset = summary[(summary.period.eq(period)) & summary.phase.eq("refit")]
        for contrast, frame in subset.groupby("contrast"):
            ax.errorbar(frame.conflict_rate, frame.delta_brier_mean,
                        xerr=frame.conflict_sd, yerr=frame.delta_brier_sd,
                        fmt="o", capsize=2, label=contrast)
        ax.axhline(0, color="black", linewidth=.8)
        ax.set(title=period, xlabel="Conflito médio (SD entre seeds)")
    axes[0].set_ylabel("ΔBrier MTL − IL, média (SD entre seeds)")
    axes[1].legend(fontsize=7)
    fig.savefig(out / "transfer-vs-gradient-conflict.png", dpi=150)
    plt.close(fig)

    text = """# T02.3 — Associação longitudinal e transferência

Os 9 contrastes direcionais são apresentados em `transfer-gradient-summary.csv`; os 3
contrastes de assimetria estão em `directional-asymmetry-summary.csv`. OOF de fevereiro–abril
e maio de desenvolvimento estão separados. A unidade de resumo é a seed: as três folds OOF
são primeiro agregadas dentro da seed; âncoras intradiárias não são tratadas como IID.

`seed-level-associations.csv` registra correlações de Spearman descritivas entre a dinâmica
de gradientes agregada e ΔBrier. Há dez seeds por contraste e período, mas essas estimativas
são exploratórias, sem interpretação confirmatória, sem p-valores e sem ajuste de multiplicidade.
Gradientes e desempenho vêm do mesmo pipeline e o T01 é observacional em relação aos diagnósticos;
as associações não identificam causalidade nem validam uma intervenção.

ΔBrier positivo indica que MTL ficou pior que IL; negativo indica melhora relativa. As contagens,
dispersões e magnitudes são preservadas por seed para mostrar instabilidade. Maio continua sendo
desenvolvimento e não holdout confirmatório. Não há regra de seleção de configuração baseada
nesses resultados.
"""
    (out / "T02.3.md").write_text(text)


def report(args, out):
    design = read_json(DESIGN)
    campaign = read_json(args.campaign / "campaign.json")
    observation = read_json(args.pilot / "manifest.json")
    check(observation["design"] == design, "Observation design differs")
    check(observation["source_t01_sha256"] == sha(args.campaign / "campaign.json")
          and observation["source_t02_sha256"] == sha(args.static / "manifest.json"), "Provenance differs")
    input_static = read_json(args.static / "manifest.json")
    for p, digest in input_static["files"].items():
        check(sha(args.static / p) == digest, "T02.1 output hash differs")
    check(sha(args.transfer) == input_static["source_transfer_sha256"], "Transfer source differs")
    jobs = {job["id"]: job for job in campaign["jobs"]}
    names = sorted(jobs) if args.full_campaign else design["pilot_arms"]
    if args.full_campaign:
        check(len(names) == 120 and observation["source_t01_selection_sha256"] ==
              sha(args.campaign / "selection.json"), "Full T02.2 roster differs from T01")
    all_folds, records = [], []
    count_checkpoints = 0
    for name in names:
        arm = args.pilot / name
        verify_attempt(arm, jobs[name], read_json(arm / "pilot-integrity.json")["caps"],
                       campaign["protocol"])
        for phase in ("probe", "final"):
            folds, count = compare_run(args.campaign / phase / name, arm / phase / name)
            count_checkpoints += count
        all_folds.extend((name, f) for f in folds)
        records.extend(trace(arm, folds))
    groups, tasks, pairs = flatten(records)
    overlap = reconcile(groups, tasks, pairs, all_folds, args.static, design)
    write_tables(out, groups, tasks, pairs, args.transfer, jobs)
    if args.full_campaign:
        write_transfer_analysis(out, args.transfer)
    manifest = {
        "observation_sha256": sha(args.pilot / "manifest.json"),
        "analysis_code_sha256": sha(Path(__file__)),
        "transfer_sha256": sha(args.transfer), "checkpoints_exact": count_checkpoints,
        "arms": len(names), "folds": len(all_folds),
        "counts": groups.kind.value_counts().to_dict(), "overlap_t02_1": overlap,
        "status": "full_campaign_validated" if args.full_campaign else "fidelity_pilot_only",
        "fidelity": "exact",
        "t02_1_tolerances": design["numeric_reference"],
        "benchmark": "skipped_by_request", "full_campaign": args.full_campaign,
        "parallelism": ({"initial_workers": 2, "resumed_workers": 4,
                         "completed_before_change": 29, "total_jobs": 120,
                         "worker_comparison_benchmark": False}
                        if args.full_campaign else {"workers": 2}),
    }
    text = f"""# T02.2 · {'Campanha longitudinal' if args.full_campaign else 'Piloto de fidelidade'}

Foram reproduzidos {'os doze braços e dez seeds' if args.full_campaign else 'quatro braços da seed 42'}
em quatro folds. **{count_checkpoints} checkpoints**
têm conteúdo idêntico ao T01, incluindo tensores, otimizador e RNG no estado de retomada.
As previsões, métricas e históricos sem tempos também são idênticos.
Os hashes das partições e das inicializações conferem. O T01 registra a assinatura da população
ordenada e a seed do loader, além do RNG terminal da sondagem. Os logits de cada passo original
e a sequência bruta de lotes do arquivo T01 não estão disponíveis como logs separados.

Foram coletados **{manifest['counts']['fixed']} lotes fixos** sem passo de otimizador
e **{manifest['counts']['actual']} passos reais amostrados**. As verificações por época
cobriram pesos, buffers, gradientes armazenados, estados do otimizador e scaler, RNG CPU/CUDA,
gerador do loader e modo dos módulos. No estado comum com o T02.1, **{overlap['batches']}**
lotes, **{overlap['tasks']}** linhas de tarefa e **{overlap['pairs']}** linhas de pares
reconciliaram com os hashes e as tolerâncias fixadas antes do piloto.

A análise {'abrange os doze braços, dez seeds e quatro folds' if args.full_campaign else 'tem dois contrastes e uma seed'}. As trajetórias permitem inspecionar mudanças de
cosseno e projeção ao longo das fases, sem estabelecer causalidade ou valor incremental
sobre o T02.1. Fevereiro–abril e maio continuam recortes separados de desenvolvimento.
A persistência é a fração de conflitos que permanecem no mesmo lote fixo e par na época seguinte.
Os passos reais medem a alteração AdamW após a atualização original, incluindo momentos
e weight decay. Seus alinhamentos são descrições associativas.

O benchmark comparativo de paralelismo foi omitido. A campanha foi executada inicialmente
com dois workers e retomada com quatro por solicitação do pesquisador; a interrupção preservou
29 braços completos e os dois parciais foram reiniciados. A integridade e a equivalência com
T01 são verificadas para todos os braços antes da interpretação.
"""
    (out / "RELATORIO.md").write_text(text)
    save_new(out / "manifest.json", manifest | {"files": {p.name: sha(p) for p in sorted(out.iterdir())}})
    print(manifest)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("campaign", "static", "transfer", "pilot", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--full-campaign", action="store_true")
    args = parser.parse_args()
    args.output.mkdir()
    try:
        with tempfile.TemporaryDirectory(dir=args.output.parent) as tmp:
            stage = Path(tmp) / "report"
            stage.mkdir()
            report(args, stage)
            stage.replace(args.output)
    except BaseException:
        args.output.rmdir()
        raise


if __name__ == "__main__":
    main()
