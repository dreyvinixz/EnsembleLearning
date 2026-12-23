"""Audit archived campaign inputs and rebuild the paired estimand without training."""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd

from scripts.consolidate_dame_t01_robustness import (
    FOLD_MONTHS,
    PAIR_FIELDS,
    REFIT_FIELDS,
    align_predictions,
    paired_folds,
    target_frame,
)
from scripts.run_dame_t01_robustness import plan, verify_run

FOLDS = {"fold01": 17, "fold02": 22, "fold03": 20, "fold04": 17}
ASYM = {"asym_b5_b10": ("b5<-b10", "b10<-b5"), "asym_b5_b15": ("b5<-b15", "b15<-b5"),
        "asym_b10_b15": ("b10<-b15", "b15<-b10")}


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read(path):
    return json.loads(path.read_text())


def require(condition, message):
    if not condition:
        raise ValueError(message)


def verify_files(root, files):
    for name, digest in files.items():
        require(sha(root / name) == digest, f"Artifact hash mismatch: {root / name}")
    return len(files)


def write_manifest(output, payload):
    files = {p.name: sha(p) for p in sorted(output.iterdir()) if p.is_file()}
    with (output / "manifest.json").open("x") as stream:
        json.dump(payload | {"files": files}, stream, indent=2, allow_nan=False)
        stream.write("\n")


def compare_estimands(daily, effects, old):
    periods = {fold: (fold,) for fold in FOLDS} | {
        "feb_apr_oof": tuple(FOLDS)[:3], "may_dev": ("fold04",)}
    rows = []
    for period, folds in periods.items():
        g = daily[daily.fold.isin(folds)]
        for (seed, contrast), item in g.groupby(["seed", "contrast"]):
            rows.append({"seed": seed, "contrast": contrast, "period": period,
                         "equal_day": item.delta.mean(),
                         "equal_fold": item.groupby("fold").delta.mean().mean(),
                         "anchor_weighted": np.average(item.delta, weights=item.anchors)})
    values = pd.DataFrame(rows)
    keyed = ["seed", "contrast", "period"]
    joined = values.merge(effects, on=keyed, validate="one_to_one")
    require(len(joined) == len(effects) == len(values) == 720, "T01 response roster differs")
    np.testing.assert_allclose(joined.equal_day, joined.delta_brier_day, rtol=0, atol=1e-12)
    primary = ~joined.contrast.str.startswith("asym_")
    np.testing.assert_allclose(joined.loc[primary, "anchor_weighted"],
                               joined.loc[primary, "delta_brier"], rtol=0, atol=1e-12)
    replicated = old.merge(values.rename(columns={"equal_day": "period_equal_day"}),
                           on=keyed, validate="many_to_one")
    np.testing.assert_allclose(replicated.delta_brier_day, replicated.period_equal_day,
                               rtol=0, atol=1e-12)
    fold_values = values[values.period.isin(FOLDS)].rename(
        columns={"period": "fold", "equal_day": "fold_equal_day"})
    errata = replicated.merge(fold_values[["seed", "contrast", "fold", "fold_equal_day"]],
                              on=["seed", "contrast", "fold"], validate="many_to_one")
    require(len(errata) == len(old) == 720, "T02.3 fold mapping differs")
    return values, errata


def run(work, output):
    t01 = work.parent / "t01-robustness/results/t01-robustness-v1"
    analysis = t01.with_name(t01.name + "-report")
    checkpoint = work.parent / "t02-checkpoint-gradients/results"
    t21 = checkpoint / "t02-checkpoint-collection-v1"
    report21 = checkpoint / "t02-checkpoint-report-v1"
    t22 = work / "results/t02-dynamics-full-v1"
    report22 = work / "results/t02-dynamics-full-report-v5"
    e01 = work / "results/dame-e01-synthetic-v1"
    m1, m21, m22, r22 = [read(p) for p in (
        t01 / "campaign.json", t21 / "manifest.json", t22 / "manifest.json",
        report22 / "manifest.json")]
    a1 = read(analysis / "analysis-manifest.json")
    selection = read(t01 / "selection.json")
    config = m1["protocol"]
    require(m1["protocol_sha256"] == sha(work / "experiments/dame-t01-robustness.json"),
            "T01 protocol differs")
    jobs = list(plan(config))
    require(jobs == m1["jobs"] and len(jobs) == 120 and config["sessions_by_fold"] == FOLDS
            and config["training"]["label_availability_policy"] == "prior_session",
            "T01 roster or temporal policy differs")
    source_files = [t01 / "campaign.json", t01 / "selection.json",
                    analysis / "analysis-manifest.json", analysis / "paired-daily.csv",
                    analysis / "paired-by-seed-and-period.csv", t21 / "manifest.json",
                    report21 / "analysis-manifest.json", t22 / "manifest.json",
                    report22 / "manifest.json", e01 / "manifest.json",
                    work / "docs/dame-t03-method-protocol.md"]
    digests = {str(p.relative_to(work.parent)): sha(p) for p in source_files}
    require(a1["campaign_sha256"] == m21["source_campaign_sha256"] == m22["source_t01_sha256"]
            == sha(source_files[0])
            and a1["selection_sha256"] == m21["source_selection_sha256"]
            == m22["source_t01_selection_sha256"] == sha(source_files[1])
            and m21["source_analysis_sha256"] == sha(source_files[2])
            and m21["source_transfer_sha256"] == r22["transfer_sha256"] == sha(source_files[4])
            and m21["source_snapshot_sha256"] == config["snapshot_sha256"]
            and m22["source_t02_sha256"] == sha(source_files[5])
            and r22["observation_sha256"] == sha(source_files[7]), "Upstream identity differs")
    require(m21["parameter_updates"] == 0 and not m21["benchmark"], "Wrong T02.1 run")
    a21 = read(source_files[6])
    require(a21["collection_manifest_sha256"] == sha(source_files[5])
            and a21["transfer_sha256"] == sha(source_files[4]), "T02.1 report identity differs")
    counts = {
        "t02_1": verify_files(t21, m21["files"]),
        "t02_1_report": verify_files(report21, a21["output_sha256"]),
        "t02_2_and_3_report": verify_files(report22, r22["files"]),
        "e01": verify_files(e01, read(e01 / "manifest.json")["files"]),
    }
    queue = read(work / "experiments/dame-autonomous-queue.json")
    for task in queue["tasks"]:
        verify_files(work, task["artifact_hashes"])
    require(r22["fidelity"] == "exact" and r22["checkpoints_exact"] == 3360,
            "T02.2 numerical equivalence report differs")
    require(r22["analysis_code_sha256"] == sha(work / "scripts/report_dame_t02_dynamics.py"),
            "T02.3 analysis code differs")
    code_gaps = {}
    for name, digest in m22["code"].items():
        path = work / name
        if sha(path) != digest:
            reconstructed = path.read_bytes().replace(b"choices=(1, 2, 4)", b"choices=(1, 2)")
            require(name == "scripts/run_dame_t02_dynamics.py"
                    and hashlib.sha256(reconstructed).hexdigest() == digest,
                    f"Unexplained T02.2 source mismatch: {name}")
            code_gaps[name] = "Historical hash recovered by removing CLI worker option 4."
    t01_source = {}
    for name, digest in m1["code_sha256"].items():
        candidates = (t01.parents[1] / name, work / name)
        if any(p.is_file() and sha(p) == digest for p in candidates):
            continue
        match = subprocess.run(["git", "show", f'{m1["git_commit"]}:{name}'],
                               cwd=work, capture_output=True, check=False)
        if match.returncode or hashlib.sha256(match.stdout).hexdigest() != digest:
            t01_source[name] = digest

    daily, arms_verified, replay_files = [], 0, 0
    for seed in range(42, 52):
        for target in (5, 10, 15):
            arms = [j for j in jobs if j["seed"] == seed and j["target_horizon"] == target]
            by_job = {}
            for job in arms:
                key = job["id"]
                probe = t01 / "probe" / key
                final = t01 / "final" / key
                require(selection["probe_integrity"][key] == sha(probe / "integrity.json")
                        and a1["final_integrity"][key] == sha(final / "integrity.json"),
                        "Wrong T01 run manifests")
                cap = selection["budgets"][f"{seed}:{target}"]["epochs"]
                pm = verify_run(probe, config, job, probe=True, epochs=config["training"]["epochs"])
                fm = verify_run(final, config, job, probe=False, epochs=cap)
                paired_folds([pm, fm], PAIR_FIELDS, FOLD_MONTHS)
                by_job[key] = fm
                replay_dir = t22 / key
                replay = read(replay_dir / "pilot-integrity.json")
                require(replay["job"] == job and replay["caps"]["final"] == cap, "Replay identity")
                replay_files += verify_files(replay_dir, replay["files"])
                require(sha(replay_dir / "final" / key / "predictions.parquet")
                        == sha(final / "predictions.parquet"), "Replay probabilities changed")
                arms_verified += 1
            paired_folds(list(by_job.values()), (*PAIR_FIELDS, *REFIT_FIELDS), FOLD_MONTHS)
            il = next(j for j in arms if not j["auxiliary_horizons"])
            left = target_frame(t01 / "final" / il["id"] / "predictions.parquet", il, config)
            for job in arms:
                if job is il:
                    continue
                right = target_frame(t01 / "final" / job["id"] / "predictions.parquet", job, config)
                pair = align_predictions(left, right)
                delta = (pair.p_up_right - pair.y_true_left)**2 - (pair.p_up_left - pair.y_true_left)**2
                aux = "+".join(f"b{h}" for h in job["auxiliary_horizons"])
                daily.append(pair.assign(delta=delta).groupby(["fold", "session_date"]).delta
                             .agg(delta="mean", anchors="size").reset_index()
                             .assign(seed=seed, contrast=f"b{target}<-{aux}"))
    primary = pd.concat(daily, ignore_index=True)
    keys = ["seed", "fold", "session_date"]
    wide = primary.pivot(index=keys, columns="contrast", values="delta").sort_index()
    archived = pd.read_csv(source_files[3]).set_index(keys).sort_index()[wide.columns]
    pd.testing.assert_frame_equal(wide.rename_axis(columns=None), archived, check_exact=False, rtol=0, atol=1e-12)
    weights = primary.pivot(index=keys, columns="contrast", values="anchors").loc[wide.index]
    require(weights.nunique(axis=1).eq(1).all(), "Contrasts have different anchor weights")
    extra = [wide[a].sub(wide[b]).rename("delta").reset_index().assign(
        contrast=name, anchors=weights.iloc[:, 0].to_numpy()) for name, (a, b) in ASYM.items()]
    all_daily = pd.concat([primary, *extra], ignore_index=True)
    values, errata = compare_estimands(
        all_daily, pd.read_csv(source_files[4]),
        pd.read_csv(report22 / "transfer-gradient-by-seed-fold.csv"))
    output.mkdir(parents=True)
    values.to_csv(output / "estimands.csv", index=False)
    errata.to_csv(output / "fold-response-audit.csv", index=False)
    all_daily.to_csv(output / "reconstructed-daily.csv", index=False)
    write_manifest(output, {"sources": digests, "checked_files": counts,
                            "replay_files": replay_files, "verified_arms": arms_verified,
                            "t02_source_exceptions": code_gaps,
                            "t01_unrecovered_code_hashes": t01_source,
                            "fold_counts": FOLDS, "source_code_sha256": sha(Path(__file__)),
                            "june_accessed": False, "status": "complete"})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    run(Path.cwd(), parser.parse_args().output)
