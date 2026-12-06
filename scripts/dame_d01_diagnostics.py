"""Read-only mathematical and temporal diagnostics of frozen forecasts."""

from itertools import combinations, combinations_with_replacement, pairwise

import numpy as np
import pandas as pd
from dame_c03_inference import session_statistics
from paired_session_max_t import mcc_from_confusion
from scipy.linalg import helmert
from scipy.stats import rankdata

from ensemble_learning.complementarity import pearson
from ensemble_learning.predictive_tensor import SCALES, require
from ensemble_learning.static_aggregation import EXPERTS, static_predict

GROUPS = ("IL_group", "MTL_group")
SERIES = (*EXPERTS, *GROUPS)
PAIRS = (*combinations(range(len(EXPERTS)), 2), (8, 9))
HISTORICAL_COMPARISONS = (("fold01", "fold02"), ("fold01+fold02", "fold03"))
QUANTILES = (.05, .25, .50, .75, .95)


def quantiles(values):
    return dict(zip(("p05", "p25", "p50", "p75", "p95"), np.quantile(values, QUANTILES), strict=True))


def diversity(probabilities, labels, groups, dates, base):
    p = np.column_stack([probabilities, groups])
    y = labels[:, None]
    residuals = y - p
    loss = residuals**2
    predicted = p >= .5
    covariance = np.cov(residuals, rowvar=False)
    pairs = []
    for i, j in (*combinations_with_replacement(range(8), 2), (8, 8), (8, 9), (9, 9)):
        a, b = SERIES[i].split("__", maxsplit=1)[0], SERIES[j].split("__", maxsplit=1)[0]
        category = (
            "diagonal" if i == j else "group" if i == 8 else
            "within_architecture" if a == b else
            "across_architecture_within_strategy" if i % 2 == j % 2 else
            "across_architecture_and_strategy"
        )
        pairs.append(base | {
            "left": SERIES[i], "right": SERIES[j], "category": category,
            "probability_pearson": pearson(p[:, i], p[:, j]),
            "residual_pearson": pearson(residuals[:, i], residuals[:, j]),
            "residual_covariance": covariance[i, j],
            "class_disagreement": np.mean(predicted[:, i] != predicted[:, j]),
            "oracle_gain_vs_best_fixed": min(loss[:, i].mean(), loss[:, j].mean())
            - np.minimum(loss[:, i], loss[:, j]).mean(),
        })
    ps, losses = p[:, :8], loss[:, :8]
    best = losses.min(axis=1, keepdims=True)
    wins = losses == best
    tie_sizes = wins.sum(axis=1)
    uniform = ps.mean(axis=1)
    experts = []
    for index, expert in enumerate(EXPERTS):
        remain = np.delete(ps, index, axis=1)
        experts.append(base | {
            "expert": expert, "brier": losses[:, index].mean(),
            "fractional_best_frequency": np.mean(wins[:, index] / tie_sizes),
            "unique_best_frequency": np.mean(wins[:, index] & (tie_sizes == 1)),
            "envelope_oracle_cost_of_removal": float(np.mean(np.delete(losses, index, axis=1).min(axis=1)
                                                           - best[:, 0])),
            "uniform_brier_delta_if_removed": np.mean((remain.mean(axis=1) - labels)**2
                                                      - (uniform - labels)**2),
        })
    amplitude = ps.max(axis=1) - ps.min(axis=1)
    centered = ps - ps.mean(axis=0)
    contrast = helmert(8).T
    spectra = []
    for name, matrix in (("centered", centered), ("centered_sum_zero", centered @ contrast),
                         ("uncentered_sum_zero", (ps - ps[:, :1]) @ contrast)):
        singular = np.linalg.svd(matrix, compute_uv=False) / np.sqrt(len(matrix))
        energy = singular**2
        share = np.divide(energy, energy.sum(), out=np.zeros_like(energy), where=energy.sum() > 0)
        positive = share[share > 0]
        effective = np.exp(-np.sum(positive * np.log(positive))) if positive.size else 0.0
        n_rank = int((singular > np.finfo(float).eps * max(matrix.shape) * singular[0]).sum())
        spectra.extend(base | {
            "design": name, "component": i + 1, "singular_over_sqrt_n": value,
            "energy_share": share[i], "rank": n_rank, "effective_rank": effective,
        } for i, value in enumerate(singular))
    # Binary y makes the best expert and the closest point of the envelope coincide per row.
    envelope = (np.clip(labels, ps.min(axis=1), ps.max(axis=1)) - labels)**2
    np.testing.assert_allclose(envelope, best[:, 0], atol=2e-15, rtol=0)
    total_session_oracle = sum(
        losses[dates == date].sum(axis=0).min() for date in np.unique(dates)
    )
    oracle = base | {
        "observation_expert_brier": best.mean(), "observation_envelope_brier": envelope.mean(),
        "session_expert_brier": total_session_oracle / len(p),
        "best_fixed_hindsight": EXPERTS[losses.mean(axis=0).argmin()],
        "best_fixed_hindsight_brier": losses.mean(axis=0).min(),
        "uniform_brier": np.mean((uniform - labels)**2),
        "envelope_width_mean": amplitude.mean(),
        **{f"envelope_width_{key}": value for key, value in quantiles(amplitude).items()},
    }
    return pairs, experts, spectra, oracle


def brier_terms(adaptive, static, outcome):
    displacement = adaptive - static
    linear = 2 * (static - outcome) * displacement
    quadratic = displacement**2
    exact = (adaptive - outcome)**2 - (static - outcome)**2
    error = np.max(np.abs(exact - linear - quadratic))
    require(error <= 2e-15, "Brier identity failed")
    return linear, quadratic, exact, float(error)


def summarize_decomposition(frame, reference):
    rows = []
    for (method, variant, horizon), part in frame.groupby(["method", "variant", "horizon"]):
        for period, data in [*part.groupby("fold"), ("pooled", part)]:
            linear, quadratic, exact, error = brier_terms(data.p_up.to_numpy(),
                                                         data.static_p.to_numpy(),
                                                         data.y_true.to_numpy())
            rows.append({"method": method, "variant": variant, "horizon": horizon,
                         "period": period, "reference": reference, "n": len(data),
                         "linear": linear.mean(), "quadratic": quadratic.mean(),
                         "brier_delta": exact.mean(), "identity_max_abs_error": error})
    table = pd.DataFrame(rows)
    macro = table.groupby(["method", "variant", "period", "reference"], as_index=False).agg(
        linear=("linear", "mean"), quadratic=("quadratic", "mean"), brier_delta=("brier_delta", "mean"),
        identity_max_abs_error=("identity_max_abs_error", "max"), n=("n", "first"),
    ).assign(horizon="macro")
    return pd.concat([table, macro], ignore_index=True)


def temporal_tables(losses, sessions, folds, variant, horizon):
    """Summarize paired differences and frozen histories without choosing a model."""
    dates, starts = np.unique(sessions, return_index=True)
    daily = np.array([losses[sessions == date].mean(axis=0) for date in dates])
    daily_folds = folds[starts]
    spread = losses[:, [j for _, j in PAIRS]] - losses[:, [i for i, _ in PAIRS]]
    differences = daily[:, [j for _, j in PAIRS]] - daily[:, [i for i, _ in PAIRS]]
    base = {"variant": variant, "horizon": horizon}
    rank = rankdata(daily[:, :8], axis=1)
    daily_frame = pd.DataFrame(differences, columns=[f"{SERIES[i]}__vs__{SERIES[j]}" for i, j in PAIRS])
    daily_frame = daily_frame.assign(variant=variant, horizon=horizon, fold=daily_folds,
                                     session_date=dates)
    ranking = pd.DataFrame(daily, columns=[f"brier__{name}" for name in SERIES])
    for i, name in enumerate(EXPERTS):
        ranking[f"rank__{name}"] = rank[:, i]
    ranking = ranking.assign(variant=variant, horizon=horizon, fold=daily_folds, session_date=dates)
    stability, rank_stability, history = [], [], []
    for period in ("fold01", "fold02", "fold03", "all"):
        day_mask = daily_folds == period if period != "all" else np.ones(len(dates), dtype=bool)
        sample_mask = folds == period if period != "all" else np.ones(len(folds), dtype=bool)
        r = rank[day_mask]
        leader = daily[day_mask, :8].argmin(axis=1)
        rank_stability.append(base | {"period": period, "n_sessions": int(day_mask.sum()),
                                     "adjacent_rank_spearman": pd.Series(
                                         [pearson(a, b) for a, b in pairwise(r)], dtype=float
                                     ).mean(),
                                     "adjacent_leader_change_share": np.mean(leader[:-1] != leader[1:])})
        for index, (i, j) in enumerate(PAIRS):
            d = differences[day_mask, index]
            a, b = d[:-1], d[1:]
            nonzero = (a != 0) & (b != 0)
            sample = spread[sample_mask, index]
            stability.append(base | {
                "period": period, "left": SERIES[i], "right": SERIES[j],
                "n_sessions": len(d), "anchor_mean": sample.mean(), "anchor_sd": sample.std(),
                "session_mean": d.mean(), "session_sd": d.std(), "positive_session_share": np.mean(d > 0),
                "adjacent_same_sign_share": np.mean(np.sign(a[nonzero]) == np.sign(b[nonzero]))
                if np.any(nonzero) else np.nan,
                **quantiles(sample), **{f"session_{key}": value for key, value in quantiles(d).items()},
                **{f"session_lag_{lag}_pearson": pearson(d[:-lag], d[lag:]) for lag in (1, 2, 3)},
            })
    for train, evaluation in HISTORICAL_COMPARISONS:
        historical = losses[np.isin(folds, train.split("+")), :8].mean(axis=0)
        realized = losses[folds == evaluation, :8].mean(axis=0)
        choices = rankdata(realized)
        historical_rank = rankdata(historical)
        correlation = pearson(historical_rank, choices)
        winner = historical.argmin()
        for i, expert in enumerate(EXPERTS):
            history.append(base | {"train": train, "evaluation": evaluation, "expert": expert,
                                   "historical_brier": historical[i], "evaluation_brier": realized[i],
                                   "historical_rank": historical_rank[i], "evaluation_rank": choices[i],
                                   "history_winner": bool(i == winner),
                                   "historical_vs_next_rank_spearman": correlation})
    return daily_frame, ranking, stability, rank_stability, history


def agreement_between_daily_series(daily):
    index = ["fold", "session_date"]
    columns = daily.columns.difference([*index, "variant", "horizon"], sort=False)
    result = []
    for period, part in [*daily.groupby("fold"), ("all", daily)]:
        variants = {key: value.set_index(index).sort_index() for key, value in
                    part.groupby(["variant", "horizon"])}
        for (a, b), (c, d) in combinations(variants, 2):
            if a != c and b != d:
                continue
            x, y = variants[a, b], variants[c, d]
            pd.testing.assert_index_equal(x.index, y.index)
            for column in columns:
                result.append({"period": period, "left_seed": a, "right_seed": c,
                               "left_horizon": b, "right_horizon": d, "series": column,
                               "pearson": pearson(x[column], y[column]),
                               "same_sign_share": np.mean(np.sign(x[column]) == np.sign(y[column]))})
    return pd.DataFrame(result)


def circular_draws(size, block, iterations, rng):
    require(1 <= block <= size, "Invalid temporal block length")
    starts = rng.integers(size, size=(iterations, (size + block - 1) // block, 1))
    return ((starts + np.arange(block)) % size).reshape(iterations, -1)[:, :size]


def temporal_inference(panel, pairs, *, iterations=5000, seed=42):
    primary = panel.loc[panel.variant.eq("seed_mean")]
    calendar = primary[["fold", "session_date"]].drop_duplicates().sort_values(["fold", "session_date"])
    require(not calendar.session_date.duplicated().any(), "Overlapping evaluation folds")
    sessions = calendar.session_date.to_numpy()
    stats = {
        (method, horizon): session_statistics(part, sessions)
        for (method, horizon), part in primary.groupby(["method", "horizon"])
    }
    tables = []
    for block in (1, 3, 5):
        rng = np.random.default_rng(seed)
        weights = np.zeros((iterations, len(sessions)))
        blocks = [indices[circular_draws(len(indices), block, iterations, rng)]
                  for indices in calendar.groupby("fold", sort=True).indices.values()]
        np.add.at(weights, (np.arange(iterations)[:, None], np.hstack(blocks)), 1)
        observed, sampled = {}, {}
        for (method, horizon), stat in stats.items():
            for target, totals in ((observed, stat.sum(axis=0)), (sampled, weights @ stat)):
                target[method, horizon, "mcc"] = mcc_from_confusion(totals[..., :4])
                target[method, horizon, "brier"] = totals[..., 4] / totals[..., 5]
        rows, samples = [], []
        for left, right in pairs:
            for metric in ("mcc", "brier"):
                point = [observed[left, h, metric] - observed[right, h, metric] for h in SCALES]
                boot = [sampled[left, h, metric] - sampled[right, h, metric] for h in SCALES]
                for h, estimation, sample in zip((*SCALES, "macro"), (*point, np.mean(point)),
                                                 (*boot, np.mean(boot, axis=0)), strict=True):
                    rows.append({"left_method": left, "right_method": right, "metric": metric,
                                 "horizon": h, "difference_left_minus_right": estimation})
                    samples.append(sample)
        table = pd.DataFrame(rows)
        sample_matrix = np.stack(samples, axis=1)
        center = table.difference_left_minus_right.to_numpy()
        se = sample_matrix.std(axis=0, ddof=1)
        t = (sample_matrix - center) / np.where(se > 0, se, 1)
        critical = np.quantile(np.abs(t).max(axis=1), .95)
        tables.append(table.assign(block_sessions=block, iterations=iterations, n_sessions=len(sessions),
                                   se=se, ci95_low=center-critical*se, ci95_high=center+critical*se,
                                   max_t_critical=critical))
    return pd.concat(tables, ignore_index=True)


def frozen_static_panel(panel, expected, tensor, checkpoints):
    """Use the static solutions already stored in each frozen C03 checkpoint."""
    rows = []
    indexed = {}
    for record in checkpoints:
        key = record["variant"], record["fold"], record["horizon"]
        weights = np.asarray(record["static_weights"])
        if key in indexed:
            np.testing.assert_array_equal(indexed[key], weights)
        indexed[key] = weights
    for (variant, fold, horizon), keys in panel.groupby(["variant", "fold", "horizon"], sort=False):
        p = tensor[variant][:, :, :, SCALES.index(horizon)].reshape(len(tensor[variant]), 8)
        reference = expected.loc[expected.fold.eq(fold) & expected.horizon.eq(horizon), "anchor_index"]
        fixed = static_predict(p[reference], indexed[variant, fold, horizon])
        anchored = pd.Series(fixed, index=reference.to_numpy())
        rows.append(keys.assign(static_p=keys.anchor_index.map(anchored)))
    result = pd.concat(rows, ignore_index=True)
    require(result.static_p.notna().all(), "Missing same-seed static forecast")
    return result
