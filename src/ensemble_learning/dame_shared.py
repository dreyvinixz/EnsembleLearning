"""Partially shared linear conditional advantage estimation over ordered horizons."""

from __future__ import annotations

import itertools
from dataclasses import dataclass
from time import perf_counter

import numpy as np
from sklearn.preprocessing import StandardScaler

from ensemble_learning.dame_linear import LAMBDAS, aggregate
from ensemble_learning.predictive_tensor import SCALES, require

SHARED_ALPHAS = (10.0, 100.0, 1000.0)
SPECIFIC_ALPHAS = (100.0, 1000.0, 10000.0)


@dataclass(frozen=True)
class SharedModel:
    scaler: StandardScaler
    intercepts: np.ndarray
    shared: np.ndarray
    specific: np.ndarray
    rank: int
    effective_df: float

    def predict(self, x):
        return self.scaler.transform(x) @ (self.shared + self.specific).T + self.intercepts


@dataclass(frozen=True)
class SharedDesign:
    """Centered SVD reused for every candidate on the same training subset."""

    scaler: StandardScaler
    x_mean: np.ndarray
    y_mean: np.ndarray
    singular: np.ndarray
    vectors: np.ndarray
    projected_mean: np.ndarray
    projected_specific: np.ndarray
    rank: int

    @classmethod
    def from_training(cls, x, delta):
        x, y = np.asarray(x, dtype=np.float64), np.asarray(delta, dtype=np.float64)
        require(x.ndim == 2 and len(x) > 0 and x.shape[1] > 0 and y.shape == (len(x), len(SCALES))
                and np.isfinite(x).all() and np.isfinite(y).all(),
                "Expected finite X and a complete matrix of ordered horizon targets")
        scaler = StandardScaler()
        z = scaler.fit_transform(x)
        x_mean, y_mean = z.mean(axis=0), y.mean(axis=0)
        u, singular, vt = np.linalg.svd(z - x_mean, full_matrices=False)
        centered = y - y_mean
        mean_component = centered.mean(axis=1)
        rank = int(np.count_nonzero(singular > singular[0] * max(z.shape) * np.finfo(float).eps))
        return cls(scaler, x_mean, y_mean, singular, vt.T, u.T @ mean_component,
                   u.T @ (centered - mean_component[:, None]), rank)

    def solve(self, alpha_shared, alpha_specific) -> SharedModel:
        """Allow infinite penalties to express exactly zero coefficient blocks."""
        require(alpha_shared > 0 and alpha_specific > 0, "Penalties must be positive")
        h = len(SCALES)
        if np.isinf(alpha_shared):
            mean_alpha, shared_fraction = alpha_specific, 0.0
        elif np.isinf(alpha_specific):
            mean_alpha, shared_fraction = alpha_shared / h, 1.0
        else:
            mean_alpha = 1 / (1 / alpha_specific + h / alpha_shared)
            shared_fraction = (h * mean_alpha) / alpha_shared
        s2 = np.square(self.singular)
        mean_filter = self.singular / (s2 + mean_alpha)
        specific_filter = self.singular / (s2 + alpha_specific)
        common = self.vectors @ (mean_filter * self.projected_mean)
        deviation = (self.vectors @ (specific_filter[:, None] * self.projected_specific)).T
        shared = shared_fraction * common
        specific = deviation + (1 - shared_fraction) * common
        intercepts = self.y_mean - (shared + specific) @ self.x_mean
        effective_df = h + np.sum(s2 / (s2 + mean_alpha)) + (h - 1) * np.sum(s2 / (s2 + alpha_specific))
        return SharedModel(self.scaler, intercepts, shared, specific, self.rank, float(effective_df))


def feasible_interval(il, mtl):
    """Return the minimum and maximum delta over binary outcomes, without labels."""
    il, mtl = np.asarray(il), np.asarray(mtl)
    endpoint_zero = np.square(mtl) - np.square(il)
    endpoint_one = np.square(1 - mtl) - np.square(1 - il)
    return np.minimum(endpoint_zero, endpoint_one), np.maximum(endpoint_zero, endpoint_one)


def choose_penalties(x, delta, y, group, d2, inner, *, shared_only=False):
    """Tune from history slices only and refit a shared estimator on that history."""
    started = perf_counter()
    require(len(inner) > 0 and all(
        len(t) and len(v) and 0 <= t.min() and t.max() < v.min() and v.max() < len(x)
        for t, v in inner
    ), "Invalid or non-chronological inner history indices")
    candidates = tuple(itertools.product(SHARED_ALPHAS, (np.inf,) if shared_only else SPECIFIC_ALPHAS))
    designs = [SharedDesign.from_training(x[t], delta[t]) for t, _ in inner]
    validation = np.concatenate([v for _, v in inner])
    history = []

    def row(stage, block, shared, specific, horizon, aggregation_lambda, score, n, selected=None):
        return {"stage": stage, "inner_block": block, "alpha_shared": shared,
                "alpha_specific": None if np.isinf(specific) else specific,
                "horizon": horizon, "lambda": aggregation_lambda, "score": float(score),
                "n_scalar_targets": int(n), "selected": selected}

    outputs, mses = {}, {}
    for alpha in candidates:
        estimates = []
        for block, ((_, v), design) in enumerate(zip(inner, designs, strict=True), 1):
            prediction = design.solve(*alpha).predict(x[v])
            estimates.append(prediction)
            history.append(row("penalties_mse", block, *alpha, "pooled", None,
                               np.mean(np.square(delta[v] - prediction)), prediction.size))
        outputs[alpha] = np.concatenate(estimates)
        mses[alpha] = np.mean(np.square(delta[validation] - outputs[alpha]))
    best = min(candidates, key=mses.get)
    for alpha, loss in mses.items():
        history.append(row("penalties_mse", "pooled", *alpha, "pooled", None, loss,
                           len(validation) * len(SCALES), alpha == best))
    selected_lambdas = []
    for h, horizon in enumerate(SCALES):
        losses = {}
        for penalty in LAMBDAS:
            il, mtl = group[validation, :, h].T
            p, _, _ = aggregate(outputs[best][:, h], il, mtl, d2[validation, h], penalty)
            errors = np.square(y[validation, h] - p)
            losses[penalty] = errors.mean()
            offset = 0
            for block, (_, v) in enumerate(inner, 1):
                history.append(row("lambda_brier", block, *best, horizon, penalty,
                                   errors[offset:offset + len(v)].mean(), len(v)))
                offset += len(v)
        selected_lambda = min(LAMBDAS, key=losses.get)
        selected_lambdas.append(selected_lambda)
        for penalty, loss in losses.items():
            history.append(row("lambda_brier", "pooled", *best, horizon, penalty, loss,
                               len(validation), penalty == selected_lambda))
    tuning_seconds = perf_counter() - started
    started = perf_counter()
    model = SharedDesign.from_training(x, delta).solve(*best)
    fit_seconds = perf_counter() - started
    return model, best, selected_lambdas, history, (tuning_seconds, fit_seconds)
