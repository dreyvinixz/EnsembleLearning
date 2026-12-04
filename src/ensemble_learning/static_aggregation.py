"""Frozen conventional voting and static simplex aggregation."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize

from ensemble_learning.predictive_tensor import ARCHITECTURES, STRATEGIES, require

EXPERTS = tuple(f"{arch}__{strategy}" for arch in ARCHITECTURES for strategy in STRATEGIES)
SUM_TOL = 1e-10
LOSS_TOL = 1e-12
GAP_TOL = 2e-7
FTOL = 1e-14
MAXITER = 500


@dataclass(frozen=True)
class StaticFit:
    weights: np.ndarray
    brier: float
    objective_error: float
    sum_error: float
    optimality_gap: float
    status: int
    iterations: int
    message: str

    @property
    def concentration(self):
        return float(np.square(self.weights).sum())


def validated_experts(probabilities):
    p = np.asarray(probabilities, dtype=np.float64)
    require(p.ndim == 2 and p.shape[0] > 0 and p.shape[1] == len(EXPERTS)
            and np.isfinite(p).all() and ((p >= 0) & (p <= 1)).all(),
            "Expected finite eight-expert probabilities in canonical order")
    return p


def binary_labels(labels, n):
    y = np.asarray(labels)
    require(y.shape == (n,) and np.isin(y, [0, 1]).all(), "Expected one binary label per anchor")
    return y.astype(np.float64)


def hard_vote(probabilities):
    """Return the uncalibrated positive vote fraction and the strict majority class."""
    p = validated_experts(probabilities)
    positive = np.count_nonzero(p >= 0.5, axis=1)
    return positive / len(EXPERTS), (positive > len(EXPERTS) // 2).astype(np.uint8)


def soft_vote(probabilities):
    return validated_experts(probabilities).mean(axis=1)


def best_expert(probabilities, labels):
    p = validated_experts(probabilities)
    y = binary_labels(labels, len(p))
    losses = np.mean(np.square(p - y[:, None]), axis=0)
    return int(np.argmin(losses)), losses


def static_predict(probabilities, weights):
    p = validated_experts(probabilities)
    w = np.asarray(weights, dtype=np.float64)
    require(w.shape == (len(EXPERTS),) and np.isfinite(w).all() and (w >= 0).all()
            and abs(w.sum() - 1) <= SUM_TOL, "Weights are outside the simplex")
    lower, upper = p.min(axis=1), p.max(axis=1)
    score = p @ w
    require(((score >= lower - SUM_TOL) & (score <= upper + SUM_TOL)).all(),
            "Static predictions exceed the expert envelope")
    return np.clip(score, lower, upper)


def fit_static(probabilities, labels):
    """Solve the convex historical Brier objective and require a numerical certificate."""
    p = validated_experts(probabilities)
    y = binary_labels(labels, len(p))
    n, k = p.shape
    q, c = (p.T @ p) / n, (p.T @ y) / n
    yy = float(np.square(y).mean())

    def objective(w):
        return float(w @ q @ w - 2 * (c @ w) + yy)

    def gradient(w):
        return 2 * (q @ w - c)

    uniform = np.full(k, 1 / k)
    result = minimize(
        objective, uniform, jac=gradient, method="SLSQP", bounds=[(0.0, 1.0)] * k,
        constraints=({"type": "eq", "fun": lambda w: float(w.sum() - 1),
                      "jac": lambda w: np.ones(k)},),
        options={"ftol": FTOL, "maxiter": MAXITER},
    )
    require(bool(result.success), f"Static convex solver failed: {result.message}")
    w = result.x
    brier = float(np.mean(np.square(static_predict(p, w) - y)))
    sum_error = float(abs(w.sum() - 1))
    objective_error = float(abs(brier - result.fun))
    grad = gradient(w)
    # The vertex with the smallest gradient minimizes the linearized simplex objective.
    gap = max(0.0, float(grad @ w - grad.min()))
    best_vertex = float(np.min(np.mean(np.square(p - y[:, None]), axis=0)))
    require(objective_error <= LOSS_TOL and gap <= GAP_TOL
            and brier <= min(objective(uniform), best_vertex) + LOSS_TOL,
            f"Static solver certificate failed (objective error {objective_error}, gap {gap})")
    return StaticFit(w, brier, objective_error, sum_error, gap, int(result.status),
                     int(result.nit), str(result.message))


def retrospective_projection(probabilities, groups, labels):
    """Realized-loss minima over nested convex envelopes; no label-free interpretation."""
    p = validated_experts(probabilities)
    y = binary_labels(labels, len(p))
    group = np.asarray(groups, dtype=np.float64)
    lo, hi = p.min(axis=1), p.max(axis=1)
    require(group.shape == (len(p), 2) and np.isfinite(group).all()
            and ((group >= lo[:, None] - LOSS_TOL) & (group <= hi[:, None] + LOSS_TOL)).all(),
            "Group probabilities are not in the eight-expert envelope")
    group_projection = np.clip(y, group.min(axis=1), group.max(axis=1))
    expert_projection = np.clip(y, lo, hi)
    require(np.all((expert_projection - y)**2 <= (group_projection - y)**2 + LOSS_TOL),
            "Nested envelope Brier inequality failed")
    return group_projection, expert_projection
