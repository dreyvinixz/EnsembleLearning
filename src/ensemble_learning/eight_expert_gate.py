"""Identifiable linear softmax gates fitted to Brier loss on frozen experts."""

from dataclasses import dataclass

import numpy as np
from scipy.linalg import helmert, solve
from scipy.optimize import minimize
from scipy.special import softmax

from ensemble_learning.predictive_tensor import require
from ensemble_learning.static_aggregation import EXPERTS, binary_labels, validated_experts

CONTRAST = helmert(len(EXPERTS)).T
PRECONDITIONER_FLOOR = 0.01


@dataclass(frozen=True)
class Projection:
    mean: np.ndarray
    scale: np.ndarray
    components: np.ndarray
    rank: int

    def transform(self, matrix):
        return ((matrix - self.mean) / self.scale) @ self.components


def fit_projection(matrix, rank_rtol, dimension=None):
    mean = matrix.mean(axis=0)
    centered = matrix - mean
    scale = centered.std(axis=0)
    scale[scale == 0] = 1
    _, singular, vectors = np.linalg.svd(centered / scale, full_matrices=False)
    rank = int(np.count_nonzero(singular > rank_rtol * singular[0]))
    count = rank if dimension is None else dimension
    require(0 < count <= rank, "Requested subspace exceeds numerical training rank")
    # Orient singular vectors reproducibly; the gate uses all retained axes jointly.
    selected = vectors[:count].copy()
    pivots = np.argmax(np.abs(selected), axis=1)
    selected *= np.sign(selected[np.arange(count), pivots])[:, None]
    components = selected.T * (np.sqrt(len(matrix)) / singular[:count])
    return Projection(mean, scale, components, rank)


def constant_coordinates(weights):
    weights = np.asarray(weights)
    require(weights.shape == (len(EXPERTS),) and (weights > 0).all()
            and np.isclose(weights.sum(), 1, rtol=0, atol=1e-12),
            "A finite static logit requires strictly positive simplex weights")
    return np.log(weights) @ CONTRAST


def gate_weights(scores):
    return softmax(scores, axis=-1)


def design(matrix):
    return np.column_stack((np.ones(len(matrix)), matrix))


def predictions(coefficients, matrix, experts, *, tolerance=2e-15):
    p = validated_experts(experts)
    weights = gate_weights((design(matrix) @ coefficients) @ CONTRAST.T)
    prob = np.einsum("ij,ij->i", weights, p)
    lower, upper = p.min(axis=1), p.max(axis=1)
    require(np.isfinite(weights).all() and (weights >= 0).all()
            and np.all(np.abs(weights.sum(axis=1) - 1) <= tolerance)
            and np.all((prob >= lower - tolerance) & (prob <= upper + tolerance)),
            "Gate weights or predictions are outside their bounds")
    return np.clip(prob, lower, upper), weights


def loss_gradient(flat, inputs, experts, labels, reference, penalty):
    matrix = flat.reshape(reference.shape)
    weights = gate_weights((inputs @ matrix) @ CONTRAST.T)
    p = np.einsum("ij,ij->i", weights, experts)
    error = p - labels
    displacement = matrix - reference
    loss = np.mean(error**2) + 0.5 * np.sum(penalty * displacement**2)
    contribution = weights * (experts - p[:, None])
    gradient = (2 / len(error)) * (inputs.T @ ((error[:, None] * contribution) @ CONTRAST))
    return float(loss), (gradient + penalty * displacement).ravel()


def fit_gate(matrix, experts, labels, static, strength, config, *, uniform=False):
    experts = validated_experts(experts)
    y = binary_labels(labels, len(experts))
    inputs = design(matrix)
    reference = np.zeros((inputs.shape[1], CONTRAST.shape[1]))
    fraction = config["static_smoothing"]
    reference[0] = constant_coordinates((1 - fraction) * static + fraction / len(EXPERTS))
    penalty = np.full((inputs.shape[1], 1), strength)
    penalty[0] = config["intercept_penalty"]
    start = np.zeros(reference.size) if uniform else reference.ravel()
    # Scale numerical search coordinates to reduce the curvature disparity between
    # the intercept and slope penalties. The model and original objective are unchanged.
    coordinate_scale = np.broadcast_to(
        1 / np.sqrt(penalty + PRECONDITIONER_FLOOR), reference.shape
    ).ravel()

    def preconditioned(flat):
        loss, gradient = loss_gradient(flat * coordinate_scale, inputs, experts, y,
                                       reference, penalty)
        return loss, gradient * coordinate_scale

    result = minimize(preconditioned, start / coordinate_scale, jac=True,
                      method="L-BFGS-B", options=config["optimizer"])
    gradient = float(np.max(np.abs(result.jac / coordinate_scale)))
    require(result.success and np.isfinite(result.fun) and np.isfinite(result.x).all()
            and gradient <= config["max_gradient"],
            f"Gate failed convergence (lambda={strength}, |grad|={gradient:.3g}): {result.message}")
    return (result.x * coordinate_scale).reshape(reference.shape), {
        "iterations": int(result.nit), "evaluations": int(result.nfev), "objective": float(result.fun),
        "max_gradient": gradient, "stop_reason": str(result.message),
    }


def effective_df(coefficients, matrix, experts, strength, intercept_penalty):
    """Local effective complexity of the penalized probability Jacobian."""
    p, weights = predictions(coefficients, matrix, experts)
    direction = (weights * (experts - p[:, None])) @ CONTRAST
    inputs = design(matrix)
    jacobian = (inputs[:, :, None] * direction[:, None, :]).reshape(len(p), -1)
    gram = (2 / len(p)) * (jacobian.T @ jacobian)
    regularized = gram.copy()
    penalty = np.full(gram.shape[0], strength)
    penalty[:CONTRAST.shape[1]] = intercept_penalty
    regularized.flat[::len(penalty) + 1] += penalty
    return float(np.trace(solve(regularized, gram, assume_a="pos")))
