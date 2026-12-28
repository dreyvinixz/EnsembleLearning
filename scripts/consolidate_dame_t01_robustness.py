"""Read-only analysis of a complete T01 campaign, or synthetic coverage diagnostics."""
from __future__ import annotations

import argparse
import itertools
import os
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

from ensemble_learning.pairing import KEYS, align_predictions
from ensemble_learning.tracking import classification_metrics

if __package__:
    from .run_dame_t01_robustness import (
        PROTOCOL,
        choose_budgets,
        paired_folds,
        plan,
        read_json,
        save_new,
        sha,
        verify_run,
    )
else:
    from run_dame_t01_robustness import (
        PROTOCOL,
        choose_budgets,
        paired_folds,
        plan,
        read_json,
        save_new,
        sha,
        verify_run,
    )

FOLD_MONTHS = {"fold01": 2, "fold02": 3, "fold03": 4, "fold04": 5}
PERIODS = {"feb_apr_oof": ("fold01", "fold02", "fold03"), "may_dev": ("fold04",)}
PAIR_FIELDS = ("initial_weights_sha256", "fit_batch_order_sha256")
REFIT_FIELDS = ("refit_initial_weights_sha256", "refit_batch_order_sha256")


def asymmetry(daily, targets):
    return pd.DataFrame({
        f"asym_b{a}_b{b}": daily[f"b{a}<-b{b}"] - daily[f"b{b}<-b{a}"]
        for a, b in itertools.combinations(targets, 2)
    }, index=daily.index)


def block_indices(sizes, length, draws, rng):
    """Noncircular moving blocks, separately within each chronological fold."""
    offset, pieces = 0, []
    for n in sizes:
        if not 1 <= length < n:
            raise ValueError("Block length must be positive and smaller than each fold")
        k = (n + length - 1) // length
        starts = rng.integers(0, n - length + 1, size=(draws, k))
        pieces.append((starts[:, :, None] + np.arange(length)).reshape(draws, -1)[:, :n] + offset)
        offset += n
    return np.concatenate(pieces, axis=1)


def simultaneous(values, weights, sampled, confidence):
    """Centered max standardized deviation across contrasts in a single family."""
    point = np.average(values, axis=0, weights=weights)
    samples = np.einsum("ij,ijk->ik", weights[sampled], values[sampled]) / weights[sampled].sum(1)[:, None]
    scale = np.where(np.ptp(values, axis=0) == 0, 0, samples.std(axis=0, ddof=1))
    centered = samples - samples.mean(axis=0)
    standardized = np.divide(centered, scale, out=np.zeros_like(centered), where=scale > 0)
    critical = np.quantile(np.max(np.abs(standardized), axis=1), confidence)
    return point, point - critical * scale, point + critical * scale, scale


def family_intervals(daily, counts, config):
    settings = config["analysis"]
    result = []
    for period, folds in PERIODS.items():
        period_frame = daily.loc[daily.index.get_level_values("fold").isin(folds)].sort_index()
        # Temporal inference is conditional on the frozen seeds. Preserve their pairing.
        average = period_frame.groupby(level=["fold", "session_date"]).mean()
        family_frames = {"primary": average, "asymmetry": asymmetry(average, config["targets"])}
        sizes = average.groupby(level="fold").size().tolist()
        lengths = [settings["block_length"], *settings["sensitivity_block_lengths"]]
        for length in lengths:
            sampled = block_indices(sizes, length, settings["draws"],
                                    np.random.default_rng(settings["seed"]))
            for family, vector in family_frames.items():
                for weighting, weights in (
                    ("day", np.ones(len(vector))), ("anchor", counts.reindex(vector.index).to_numpy())
                ):
                    p, lo, hi, se = simultaneous(vector.to_numpy(), weights, sampled, settings["confidence"])
                    for i, contrast in enumerate(vector):
                        d = settings["margin"]
                        outcome = ("negative_material" if hi[i] < -d else
                                   "positive_material" if lo[i] > d else
                                   "within_margin" if lo[i] > -d and hi[i] < d else "inconclusive")
                        if length != settings["block_length"] or weighting != "day":
                            outcome = "sensitivity"
                        result.append({
                            "period": period, "family": family, "weighting": weighting,
                            "block_length": length, "contrast": contrast, "days": len(vector),
                            "estimate": p[i], "lower": lo[i], "upper": hi[i], "temporal_se": se[i],
                            "margin": d, "interval_status": "exploratory_uncalibrated",
                            "exploratory_margin_result": outcome,
                        })
    return pd.DataFrame(result)


def target_frame(path, job, config):
    frame = pd.read_parquet(path)
    dates = pd.to_datetime(frame.session_date, format="%Y-%m-%d", errors="raise")
    if (not frame.seed.eq(job["seed"]).all() or not frame.strategy.eq(job["strategy"]).all()
            or not frame.architecture.eq("gru").all()
            or not dates.dt.year.eq(2026).all()
            or not dates.dt.month.eq(frame.fold.map(FOLD_MONTHS)).all()):
        raise ValueError(f"Predictions contain unexpected identity or dates: {path}")
    active = {f"{h}m" for h in [job["target_horizon"], *job["auxiliary_horizons"]]}
    if set(frame.scale) != active:
        raise ValueError(f"Unexpected prediction scales: {path}")
    frame = frame.loc[frame.scale.eq(f'{job["target_horizon"]}m')]
    if (frame.groupby("fold").size().to_dict() != config["anchors_by_fold"]
            or frame.groupby("fold").session_date.nunique().to_dict() != config["sessions_by_fold"]):
        raise ValueError(f"Unexpected anchor or session counts: {path}")
    return frame


def paired_scores(paired, seed, contrast):
    truth = paired.y_true_left
    day = paired.assign(delta=(paired.p_up_right - truth)**2 - (paired.p_up_left - truth)**2)
    day = day.groupby(["fold", "session_date"]).delta.agg(["mean", "size"]).rename(columns={"mean": contrast})
    secondary = []
    periods = PERIODS | {fold: (fold,) for fold in FOLD_MONTHS}
    for period, folds in periods.items():
        g = paired.loc[paired.fold.isin(folds)]
        ds = day.loc[day.index.get_level_values("fold").isin(folds)]
        left = classification_metrics(g.y_true_left, g.p_up_left)
        right = classification_metrics(g.y_true_left, g.p_up_right)
        row = {"seed": seed, "contrast": contrast, "period": period, "days": len(ds),
               "anchors": len(g), "delta_brier_day": ds[contrast].mean()}
        # Brier uses the raw binary probabilities, including exactly 0 and 1.
        for metrics, column in ((left, "p_up_left"), (right, "p_up_right")):
            metrics["brier"] = float(((g[column] - g.y_true_left)**2).mean())
        for metric in ("brier", "mcc", "macro_f1", "log_loss"):
            row.update({f"il_{metric}": left[metric], f"mtl_{metric}": right[metric],
                        f"delta_{metric}": right[metric] - left[metric]})
        secondary.append(row)
    return day, secondary


def consolidate(root, output):
    config = read_json(PROTOCOL)
    campaign = read_json(root / "campaign.json")
    jobs = list(plan(config))
    if (campaign["benchmark"] or campaign["jobs"] != jobs
            or campaign["protocol"] != config or campaign["protocol_sha256"] != sha(PROTOCOL)):
        raise ValueError("Consolidation requires the complete frozen campaign")
    probes = {j["id"]: verify_run(root / "probe" / j["id"], config, j, probe=True,
                                  epochs=config["training"]["epochs"]) for j in jobs}
    selection = read_json(root / "selection.json")
    if (selection["budgets"] != choose_budgets(config, jobs, probes)
            or selection["probe_integrity"] != {
                j["id"]: sha(root / "probe" / j["id"] / "integrity.json") for j in jobs
            }):
        raise ValueError("Frozen selection is inconsistent with internal validation")
    daily, secondary, common, counts = [], [], None, None
    labels = {}
    for seed, seed_jobs in itertools.groupby(jobs, key=lambda j: j["seed"]):
        columns = {}
        for target, group in itertools.groupby(seed_jobs, key=lambda j: j["target_horizon"]):
            il, *mtl = group
            arms = [il, *mtl]
            cap = selection["budgets"][f"{seed}:{target}"]["epochs"]
            manifests = [verify_run(root / "final" / j["id"], config, j, probe=False, epochs=cap) for j in arms]
            paired_folds(manifests, (*PAIR_FIELDS, *REFIT_FIELDS), FOLD_MONTHS)
            for job, manifest in zip(arms, manifests, strict=True):
                probe = probes[job["id"]]
                paired_folds([probe, manifest], PAIR_FIELDS, FOLD_MONTHS)
                stops = {f["fold"]: f["epochs_run"] for f in probe["folds"]}
                for fold in manifest["folds"]:
                    if (fold["resumed_inner_epochs"] != stops[fold["fold"]]
                            or not stops[fold["fold"]] <= fold["epochs_run"] <= cap
                            or fold["refit_epochs"] != fold["best_epoch"]):
                        raise ValueError("Final fold does not match its frozen probe/refit protocol")
            reference = target_frame(root / "final" / il["id"] / "predictions.parquet", il, config)
            for job in mtl:
                candidate = target_frame(root / "final" / job["id"] / "predictions.parquet", job, config)
                paired = align_predictions(reference, candidate)
                keys = paired[KEYS[:-2] + ["fold"]].sort_values(KEYS[:-2] + ["fold"]).reset_index(drop=True)
                if common is None:
                    common = keys
                else:
                    pd.testing.assert_frame_equal(common, keys)
                # Cross-seed y_true must also agree for the same target.
                y = paired.sort_values(KEYS).y_true_left.to_numpy()
                baseline = labels.setdefault(target, y)
                if not np.array_equal(y, baseline):
                    raise ValueError("Target labels differ across seeds")
                aux = "+".join(f"b{h}" for h in job["auxiliary_horizons"])
                contrast = f"b{target}<-{aux}"
                day, metrics = paired_scores(paired, seed, contrast)
                if counts is None:
                    counts = day["size"]
                elif not counts.equals(day["size"]):
                    raise ValueError("Session weights differ across contrasts")
                columns[contrast] = day[contrast]
                secondary.extend(metrics)
        days = pd.DataFrame(columns).assign(seed=seed).set_index("seed", append=True)
        daily.append(days)
    daily = pd.concat(daily).sort_index()
    by_seed = pd.DataFrame(secondary)
    asym_rows = []
    for (fold, session, seed), row in asymmetry(daily, config["targets"]).iterrows():
        for name, value in row.items():
            asym_rows.append((fold, session, seed, name, value))
    asym_days = pd.DataFrame(asym_rows, columns=["fold", "session_date", "seed", "contrast", "delta"])
    for period, folds in (PERIODS | {f: (f,) for f in FOLD_MONTHS}).items():
        data = asym_days.loc[asym_days.fold.isin(folds)]
        group = data.groupby(["seed", "contrast"]).delta.mean().rename("delta_brier_day").reset_index()
        by_seed = pd.concat([by_seed, group.assign(period=period)], ignore_index=True)
    seed_summary = by_seed.groupby(["period", "contrast"]).delta_brier_day.agg(
        seeds="count", mean="mean", seed_sd="std", minimum="min", maximum="max",
        fraction_negative=lambda s: (s < 0).mean(),
    ).reset_index()
    seed_summary["seed_mc_se"] = seed_summary.seed_sd / np.sqrt(seed_summary.seeds)
    intervals = family_intervals(daily, counts, config)
    output.mkdir(parents=True, exist_ok=False)
    daily.to_csv(output / "paired-daily.csv")
    by_seed.to_csv(output / "paired-by-seed-and-period.csv", index=False)
    seed_summary.to_csv(output / "seed-variability.csv", index=False)
    intervals.to_csv(output / "temporal-simultaneous-intervals.csv", index=False)
    save_new(output / "analysis-manifest.json", {
        "campaign_sha256": sha(root / "campaign.json"), "selection_sha256": sha(root / "selection.json"),
        "analysis_code_sha256": sha(Path(__file__)),
        "final_integrity": {j["id"]: sha(root / "final" / j["id"] / "integrity.json") for j in jobs},
        "status": "exploratory", "historical_b0_availability": "NOT_EVALUATED",
        "settings": config["analysis"],
    })


def coverage(config, reps, draws):
    """Bounded artificial loss differences on the T01 calendar, inspired by E00."""
    settings = config["analysis"]
    rng = np.random.default_rng(settings["seed"])
    output = []
    for period, folds in PERIODS.items():
        sizes = [config["sessions_by_fold"][f] for f in folds]
        for sigma, rho in ((0.003, 0.0), (0.005, 0.3), (0.005, 0.6), (0.010, 0.6)):
            for length in [settings["block_length"], *settings["sensitivity_block_lengths"]]:
                hits = np.zeros(2)
                for _ in range(reps):
                    blocks = []
                    for n in sizes:
                        common = rng.uniform(-np.sqrt(3), np.sqrt(3), (n + 50, 1))
                        independent = rng.uniform(-np.sqrt(3), np.sqrt(3), (n + 50, 9))
                        innovation = sigma * (np.sqrt(.6)*common + np.sqrt(.4)*independent)
                        series = np.zeros_like(innovation)
                        for i in range(1, len(series)):
                            series[i] = rho*series[i-1] + np.sqrt(1-rho*rho)*innovation[i]
                        blocks.append(series[50:])
                    primary = np.concatenate(blocks)
                    directional = asymmetry(pd.DataFrame(primary, columns=[
                        f"b{t}<-{a}" for t in config["targets"]
                        for a in [*(f"b{x}" for x in config["targets"] if x != t),
                                  "+".join(f"b{x}" for x in config["targets"] if x != t)]
                    ]), config["targets"])
                    sampled = block_indices(sizes, length, draws, rng)
                    for i, values in enumerate((primary, directional.to_numpy())):
                        _, lo, hi, _ = simultaneous(values, np.ones(sum(sizes)), sampled, settings["confidence"])
                        hits[i] += np.all((lo <= 0) & (hi >= 0))
                for family, hit in zip(("primary", "asymmetry"), hits, strict=True):
                    rate = hit / reps
                    output.append({"period": period, "family": family, "sigma": sigma, "rho": rho,
                                   "block_length": length, "repetitions": reps, "draws": draws,
                                   "joint_coverage": rate,
                                   "mc_se": np.sqrt(rate * (1 - rate) / reps)})
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    cli = parser.add_subparsers(dest="mode", required=True)
    c = cli.add_parser("consolidate")
    c.add_argument("campaign", type=Path)
    c.add_argument("output", type=Path)
    s = cli.add_parser("coverage")
    s.add_argument("--reps", type=int, default=256)
    s.add_argument("--draws", type=int, default=1499)
    args = parser.parse_args()
    if args.mode == "coverage":
        if args.reps < 2 or args.draws < 2:
            parser.error("--reps and --draws must be >=2")
        print(pd.DataFrame(coverage(read_json(PROTOCOL), args.reps, args.draws)).to_csv(index=False), end="")
    else:
        destination = args.output.resolve()
        destination.parent.mkdir(parents=True, exist_ok=True)
        # Publish only complete reports and refuse to overwrite an existing destination.
        destination.mkdir()
        with tempfile.TemporaryDirectory(dir=destination.parent) as tmp:
            staged = Path(tmp) / "analysis"
            try:
                consolidate(args.campaign, staged)
                os.replace(staged, destination)
            except BaseException:
                destination.rmdir()
                raise


if __name__ == "__main__":
    main()
