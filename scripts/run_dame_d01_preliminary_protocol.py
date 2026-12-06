"""Run the independent preliminary D01 specification without replacing the primary analysis."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from dame_c03_inference import paired_intervals, session_statistics
from dame_d01_diagnostics import EXPERTS, brier_terms, diversity
from paired_session_max_t import mcc_from_confusion
from run_dame_c02 import C02
from run_dame_c03 import REPRESENTATION_PAIRS, load_controls, oof_partition
from run_dame_d01 import C02_HASH, C03, C03_HASH, STATIC, load_archives

from ensemble_learning.complementarity import load_oof, pearson
from ensemble_learning.predictive_tensor import (
    SCALES,
    SEEDS,
    check_file,
    read_json,
    require,
    sha256,
)
from ensemble_learning.static_aggregation_report import expected_panel, write_json


def noncircular_draws(size, block, iterations, rng):
    require(1 <= block <= size, "Invalid noncircular block length")
    starts = rng.integers(size - block + 1, size=(iterations, (size + block - 1) // block, 1))
    return (starts + np.arange(block)).reshape(iterations, -1)[:, :size]


def preliminary_intervals(panel, pairs, replay, iterations=5000):
    """Use both noncircular blocks and the prespecified higher max-T quantile."""
    calendar = panel[["fold", "session_date"]].drop_duplicates().sort_values(["fold", "session_date"])
    require(not calendar.session_date.duplicated().any(), "Evaluation calendar overlaps")
    sessions = calendar.session_date.to_numpy()
    statistics = {(m, h): session_statistics(p, sessions)
                  for (m, h), p in panel.groupby(["method", "horizon"])}
    old_keys = ["left_method", "right_method", "metric", "horizon"]
    fixed = replay.set_index(old_keys)
    observed = fixed.difference_left_minus_right.to_numpy()
    index = list(fixed.index)
    frames = []
    for block in (1, 2, 5):
        rng = np.random.default_rng(42)
        by_fold = []
        for positions in calendar.groupby("fold", sort=True).indices.values():
            draw = noncircular_draws(len(positions), block, iterations, rng)
            by_fold.append(positions[draw])
        weights = np.zeros((iterations, len(sessions)))
        np.add.at(weights, (np.arange(iterations)[:, None], np.hstack(by_fold)), 1)
        sampled = {}
        for (name, scale), values in statistics.items():
            totals = weights @ values
            sampled[name, "mcc", scale] = mcc_from_confusion(totals[:, :4])
            sampled[name, "brier", scale] = totals[:, 4] / totals[:, 5]
        by_pair = {}
        for left, right in pairs:
            for metric in ("mcc", "brier"):
                draws = [sampled[left, metric, h] - sampled[right, metric, h] for h in SCALES]
                for h, sample in zip((*SCALES, "macro"), (*draws, np.mean(draws, axis=0)), strict=True):
                    by_pair[left, right, metric, h] = sample
        matrix = np.stack([by_pair[key] for key in index], axis=1)
        se = matrix.std(axis=0, ddof=1)
        standardized = (matrix - observed) / np.where(se > 0, se, 1)
        critical = float(np.quantile(np.abs(standardized).max(axis=1), .95, method="higher"))
        frames.append(fixed[["difference_left_minus_right"]].reset_index().assign(
            block_sessions=block, n_sessions=len(sessions), iterations=iterations, se=se,
            zero_se=se == 0, ci95_low=observed - critical * se, ci95_high=observed + critical * se,
            max_t_critical=critical,
        ))
    return pd.concat(frames, ignore_index=True)


def extra_diversity(anchors, tensors, labels):
    pairs, spectra, pool = [], [], []
    folds = anchors.fold.to_numpy()
    dates = anchors.session_date.to_numpy()
    for variant, tensor in tensors.items():
        for h, horizon in enumerate(SCALES):
            experts = tensor[:, :, :, h].reshape(len(anchors), 8)
            for period in ("fold01", "fold02", "fold03", "pooled", "all"):
                mask = np.isin(folds, ["fold02", "fold03"]) if period == "pooled" else folds == period
                if period == "all":
                    mask = np.ones(len(folds), dtype=bool)
                    group = tensor[:, :, :, h].mean(axis=1)
                    a, _, b, _ = diversity(experts, labels[:, h], group, dates,
                                            {"variant": variant, "horizon": horizon, "period": period,
                                             "n": len(folds)})
                    pairs.extend(row | {"residual_covariance_population": row["residual_covariance"]
                                        * (len(folds) - 1) / len(folds)} for row in a)
                    spectra.extend(b)
                y = labels[mask, h]
                for name, indices in (("all_eight", np.arange(8)), ("gru_lstm", np.arange(4, 8))):
                    p = experts[mask][:, indices]
                    loss = (p - y[:, None])**2
                    wins = loss == loss.min(axis=1, keepdims=True)
                    tie_size = wins.sum(axis=1)
                    width = np.ptp(p, axis=1)
                    predicted = p >= .5
                    tp = (predicted & (y[:, None] == 1)).sum(axis=0, dtype=float)
                    tn = (~predicted & (y[:, None] == 0)).sum(axis=0, dtype=float)
                    fp = (predicted & (y[:, None] == 0)).sum(axis=0, dtype=float)
                    fn = (~predicted & (y[:, None] == 1)).sum(axis=0, dtype=float)
                    mcc = mcc_from_confusion(np.column_stack((tp, tn, fp, fn)))
                    for i, j in enumerate(indices):
                        row = {"variant": variant, "horizon": horizon, "period": period, "roster": name,
                               "expert": EXPERTS[j], "brier": loss[:, i].mean(), "mcc": mcc[i],
                               "best_fractional": np.mean(wins[:, i] / tie_size),
                               "tie_share": np.mean(tie_size > 1),
                               "width_mean": width.mean(), "width_sd": width.std()}
                        row.update({f"width_p{int(q * 100):02d}": np.quantile(width, q)
                                    for q in (0, .05, .25, .5, .75, .95, 1)})
                        pool.append(row)
    return pd.DataFrame(pairs), pd.DataFrame(spectra), pd.DataFrame(pool)


def additional_temporal(daily, history):
    rows = []
    fixed = daily.columns.difference(["variant", "horizon", "fold", "session_date"], sort=False)
    for (variant, horizon), frame in daily.groupby(["variant", "horizon"]):
        for period, part in [*frame.groupby("fold"), ("all", frame)]:
            part = part.sort_values("session_date")
            for series in fixed:
                values = part[series].to_numpy()
                for lag in range(1, 6):
                    before, after = values[:-lag], values[lag:]
                    rows.append({"variant": variant, "horizon": horizon, "period": period,
                                 "series": series, "lag": lag, "pearson": pearson(before, after),
                                 "spearman": pearson(pd.Series(before).rank(), pd.Series(after).rank()),
                                 "zero_share": np.mean(values == 0)})
    history = history.assign(subsequent_regret=history.evaluation_brier - history.groupby(
        ["variant", "horizon", "evaluation"]).evaluation_brier.transform("min"))
    return pd.DataFrame(rows), history


def decomposition_by_session(adaptive, static):
    index = ["anchor_index", "horizon"]
    predicted = adaptive.p_up.to_numpy()
    control = static.set_index(index).p_up.reindex(pd.MultiIndex.from_frame(adaptive[index])).to_numpy()
    require(np.isfinite(control).all(), "Session decomposition missing frozen static control")
    linear, quadratic, total, _ = brier_terms(predicted, control, adaptive.y_true.to_numpy())
    return adaptive.assign(linear=linear, quadratic=quadratic, brier_delta=total).groupby(
        ["variant", "method", "fold", "horizon", "session_date"], as_index=False
    ).agg(n=("p_up", "size"), linear=("linear", "mean"), quadratic=("quadratic", "mean"),
          brier_delta=("brier_delta", "mean"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("a04-root", "c02-root", "c03-root", "reports", "primary", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    require(not args.output.exists(), "Supplement already exists")
    archives = {}
    for name, digest in ((C02, C02_HASH), (C03, C03_HASH)):
        path = args.reports / name / "manifest.json"
        check_file(path, digest)
        archives[name] = read_json(path)
    c02, frozen = archives[C02], archives[C03]
    anchors, arrays, a04 = load_oof(oof_partition(args.a04_root),
                                    args.reports / "dame-a04-predictive-tensor/manifest.json")
    require(all(a04[key] == frozen["input_sha256"][key] == c02["a04_sha256"][key]
                for key in a04), "A04 mismatch")
    expected = expected_panel(anchors, arrays["y_true"], frozen["splits"])
    (old, gates), private = load_archives(args, expected, archives)
    controls = load_controls(args.c02_root, c02, expected)
    panel = pd.concat([controls, gates], ignore_index=True).query("variant == 'seed_mean'")

    interval_file = args.reports / C03 / "paired_intervals.csv"
    check_file(interval_file, frozen["output_sha256"][interval_file.name])
    original = pd.read_csv(interval_file, float_precision="round_trip")
    pairs = [tuple(pair) for pair in frozen["inference_pairs"]]
    require(len(pairs) == 75 and all(pair in pairs for pair in REPRESENTATION_PAIRS), "Wrong C03 family")
    replay = paired_intervals(panel, pairs, {"bootstrap_iterations": 5000, "bootstrap_seed": 42})
    keys = ["left_method", "right_method", "metric", "horizon"]
    pd.testing.assert_frame_equal(replay[keys], original[keys], check_exact=True)
    numeric = ["difference_left_minus_right", "bootstrap_se", "simultaneous_ci95_low",
               "simultaneous_ci95_high", "max_t_critical"]
    error = float(np.abs(replay[numeric].to_numpy() - original[numeric].to_numpy()).max())
    require(error <= 2e-14, f"Original C03 replay differs by {error}")
    sensitivity = preliminary_intervals(panel, pairs, replay)
    tensors = {"seed_mean": arrays["P_avg"]} | {
        str(seed): arrays["P"][..., index] for index, seed in enumerate(SEEDS)}
    pairs_all, spectra_all, roster = extra_diversity(anchors, tensors, arrays["y_true"])

    primary = read_json(args.primary / "manifest.json")
    for name in ("session_advantages.csv", "historical_next.csv"):
        check_file(args.primary / name, primary["output_sha256"][name])
    daily = pd.read_csv(args.primary / "session_advantages.csv", dtype={"variant": str})
    history = pd.read_csv(args.primary / "historical_next.csv", dtype={"variant": str})
    lags, history = additional_temporal(daily, history)
    by_session = decomposition_by_session(pd.concat([old.loc[old.method.ne(STATIC)], gates]),
                                           old.loc[old.method.eq(STATIC)])
    tables = {
        "preliminary_temporal_inference.csv": sensitivity, "preliminary_all_months_pairs.csv": pairs_all,
        "preliminary_all_months_spectra.csv": spectra_all, "preliminary_roster_diversity.csv": roster,
        "preliminary_lags.csv": lags, "preliminary_historical_regret.csv": history,
        "preliminary_session_decomposition.csv": by_session,
    }
    args.output.mkdir(parents=True)
    for name, table in tables.items():
        table.to_csv(args.output / name, index=False, float_format="%.10g")
    write_json(args.output / "preliminary_manifest.json", {
        "archived_preliminary_protocol_sha256": sha256(
            args.reports / "dame-d01-aggregation-limits/preliminary/PROTOCOL.md"),
        "source_sha256": sha256(Path(__file__)), "primary_manifest_sha256": sha256(args.primary / "manifest.json"),
        "a04_sha256": a04, "c02_manifest_sha256": C02_HASH, "c03_manifest_sha256": C03_HASH,
        "private_hashes": private, "original_c03_interval_sha256": sha256(interval_file),
        "original_c03_replay_max_error": error,
        "blocks": [1, 2, 5], "estimates_per_family": 600,
        "max_t_quantile_method": "higher", "iterations": 5000, "seed": 42,
        "output_sha256": {name: sha256(args.output / name) for name in tables},
        "b0_historical_availability": "NOT_EVALUATED", "may_june_legacy_accessed": False,
        "model_fits_or_tuning_performed": False,
    })


if __name__ == "__main__":
    main()
