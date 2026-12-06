"""Paired, fold-stratified session bootstrap for the frozen C03 contrast family."""

import numpy as np
import pandas as pd
from paired_session_max_t import mcc_from_confusion

from ensemble_learning.predictive_tensor import SCALES, require


def session_statistics(frame, sessions):
    part = frame.assign(
        tp=frame.y_true.eq(1) & frame.y_pred.eq(1),
        tn=frame.y_true.eq(0) & frame.y_pred.eq(0),
        fp=frame.y_true.eq(0) & frame.y_pred.eq(1),
        fn=frame.y_true.eq(1) & frame.y_pred.eq(0),
        brier_sum=(frame.p_up - frame.y_true) ** 2,
        n=1,
    )
    columns = ["tp", "tn", "fp", "fn", "brier_sum", "n"]
    stats = part.groupby("session_date")[columns].sum().reindex(sessions)
    require(not stats.isna().any().any(), "Bootstrap contrast is missing a trading session")
    return stats.to_numpy()


def paired_intervals(panel, pairs, config):
    primary = panel.loc[panel.variant.eq("seed_mean")]
    calendar = primary[["fold", "session_date"]].drop_duplicates().sort_values(
        ["fold", "session_date"]
    )
    require(not calendar.session_date.duplicated().any(), "Evaluation folds overlap")
    sessions = calendar.session_date.to_numpy()
    iterations = config["bootstrap_iterations"]
    rng = np.random.default_rng(config["bootstrap_seed"])
    draws = np.hstack([
        rng.choice(indices, (iterations, len(indices)), replace=True)
        for indices in calendar.groupby("fold", sort=True).indices.values()
    ])
    boot_weights = np.zeros((iterations, len(sessions)))
    np.add.at(boot_weights, (np.arange(iterations)[:, None], draws), 1)

    observed, sampled = {}, {}
    for (method, horizon), frame in primary.groupby(["method", "horizon"]):
        stats = session_statistics(frame, sessions)
        for target, totals in ((observed, stats.sum(axis=0)), (sampled, boot_weights @ stats)):
            target[method, horizon, "mcc"] = mcc_from_confusion(totals[..., :4])
            target[method, horizon, "brier"] = totals[..., 4] / totals[..., 5]

    rows, samples = [], []
    for left, right in pairs:
        for metric in ("mcc", "brier"):
            delta = [observed[left, h, metric] - observed[right, h, metric] for h in SCALES]
            boot = [sampled[left, h, metric] - sampled[right, h, metric] for h in SCALES]
            for h, result, sample in zip((*SCALES, "macro"), (*delta, np.mean(delta)),
                                         (*boot, np.mean(boot, axis=0)), strict=True):
                rows.append({"left_method": left, "right_method": right, "metric": metric,
                             "horizon": h, "difference_left_minus_right": result})
                samples.append(sample)
    frame = pd.DataFrame(rows)
    matrix = np.stack(samples, axis=1)
    observed_delta = frame.difference_left_minus_right.to_numpy()
    se = matrix.std(axis=0, ddof=1)
    centered = (matrix - observed_delta) / np.where(se > 0, se, 1)
    critical = float(np.quantile(np.max(np.abs(centered), axis=1), .95))
    return frame.assign(bootstrap_se=se, simultaneous_ci95_low=observed_delta - critical * se,
                        simultaneous_ci95_high=observed_delta + critical * se,
                        max_t_critical=critical, iterations=iterations, n_sessions=len(sessions))
