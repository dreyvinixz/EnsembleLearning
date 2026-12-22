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


def write_tables(out, groups, tasks, pairs, effects):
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
    total = summary.groupby(["job", "fold", "phase"]).epoch.transform("max")
    summary["fraction_completed"] = summary.epoch / total
    summary.to_csv(out / "by-fold-epoch.csv", index=False)
    effect_rows = pd.read_csv(effects)
    arms = {"s42-b15-5": "b15<-b5", "s42-b10-15": "b10<-b15"}
    summary["contrast"] = summary.job.map(arms)
    reduced = summary[summary.contrast.notna()].groupby(
        ["job", "fold", "phase", "period", "contrast"], as_index=False).agg(
            mean_cosine=("cosine", "mean"), mean_conflict=("conflict", "mean"),
            persistence=("persistence", "mean"), final_epoch=("epoch", "max"),
            mean_cancellation=("cancellation", "mean"),
            relative_projection=("relative_projection", "mean"),
        )
    source = effect_rows[effect_rows.seed.eq(42)][["period", "contrast", "delta_brier_day"]]
    reduced.merge(source.rename(columns={"period": "fold"}), on=["fold", "contrast"],
                  validate="many_to_one").to_csv(out / "pilot-transfer-by-fold.csv", index=False)

    fig, axes = plt.subplots(2, 2, figsize=(11, 7), layout="constrained")
    for col, phase in enumerate(("fit", "refit")):
        for row, metric in enumerate(("cosine", "relative_projection")):
            ax = axes[row, col]
            for (job, period), frame in summary[summary.phase.eq(phase)].groupby(["job", "period"]):
                values = frame.groupby("epoch")[metric].mean()
                if values.notna().any():
                    ax.plot(values.index, values, label=f"{job[4:]} {period}",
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
    profile.to_csv(out / "adamw-by-epoch.csv", index=False)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), layout="constrained")
    for phase, ax in zip(("fit", "refit"), axes, strict=True):
        for (job, period), frame in profile[profile.phase.eq(phase)].groupby(["job", "period"]):
            ax.plot(frame.epoch, frame.update_cosine_target_negative,
                    linestyle="--" if period == "may_dev" else "-", label=f"{job[4:]} {period}")
        ax.set(xlabel="Época efetiva", ylabel="Cosseno do deslocamento com −gradiente-alvo",
               title=phase)
    axes[0].legend(fontsize=6)
    fig.savefig(out / "trajetorias-adamw.png", dpi=150)
    plt.close(fig)


def report(args, out):
    design = read_json(DESIGN)
    campaign = read_json(args.campaign / "campaign.json")
    pilot = read_json(args.pilot / "manifest.json")
    check(pilot["design"] == design, "Pilot design differs")
    check(pilot["source_t01_sha256"] == sha(args.campaign / "campaign.json")
          and pilot["source_t02_sha256"] == sha(args.static / "manifest.json"), "Provenance differs")
    input_static = read_json(args.static / "manifest.json")
    for p, digest in input_static["files"].items():
        check(sha(args.static / p) == digest, "T02.1 output hash differs")
    check(sha(args.transfer) == input_static["source_transfer_sha256"], "Transfer source differs")
    jobs = {job["id"]: job for job in campaign["jobs"]}
    all_folds, records = [], []
    count_checkpoints = 0
    for name in design["pilot_arms"]:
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
    write_tables(out, groups, tasks, pairs, args.transfer)
    manifest = {
        "pilot_sha256": sha(args.pilot / "manifest.json"),
        "analysis_code_sha256": sha(Path(__file__)),
        "transfer_sha256": sha(args.transfer), "checkpoints_exact": count_checkpoints,
        "arms": len(design["pilot_arms"]), "folds": len(all_folds),
        "counts": groups.kind.value_counts().to_dict(), "overlap_t02_1": overlap,
        "status": "fidelity_pilot_only", "fidelity": "exact",
        "t02_1_tolerances": design["numeric_reference"],
        "benchmark": "skipped_by_request", "full_campaign": "not_started",
    }
    text = f"""# T02.2 · Piloto de fidelidade

Foram reproduzidos quatro braços da seed 42 em quatro folds. **{count_checkpoints} checkpoints**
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

A análise tem dois contrastes e uma seed. As trajetórias permitem inspecionar mudanças de
cosseno e projeção ao longo das fases, sem estabelecer valor incremental sobre o T02.1
para o conjunto das tarefas. Fevereiro–abril e maio continuam recortes separados de desenvolvimento.
A persistência é a fração de conflitos que permanecem no mesmo lote fixo e par na época seguinte.
Os passos reais medem a alteração AdamW após a atualização original, incluindo momentos
e weight decay. Seus alinhamentos são descrições associativas.

O benchmark foi omitido. A campanha completa não foi iniciada e a cadência aqui é do piloto.
"""
    (out / "RELATORIO.md").write_text(text)
    save_new(out / "manifest.json", manifest | {"files": {p.name: sha(p) for p in sorted(out.iterdir())}})
    print(manifest)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("campaign", "static", "transfer", "pilot", "output"):
        parser.add_argument(name, type=Path)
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
