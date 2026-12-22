"""Pure vector algebra for synthetic DAME intervention identity checks only."""
from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike, NDArray


def _matrix(gradients: ArrayLike) -> NDArray[np.float64]:
    result = np.asarray(gradients, dtype=np.float64)
    if result.ndim != 2 or result.shape[0] < 1 or result.shape[1] < 1:
        raise ValueError("gradients must be a non-empty task-by-parameter matrix")
    if not np.isfinite(result).all():
        raise ValueError("gradients must be finite")
    return result


def weighted_gradient(gradients: ArrayLike, weights: ArrayLike) -> NDArray[np.float64]:
    """Return a weighted task-gradient sum; weights are not silently normalized."""
    matrix = _matrix(gradients)
    values = np.asarray(weights, dtype=np.float64)
    if values.shape != (matrix.shape[0],) or not np.isfinite(values).all() or (values < 0).any():
        raise ValueError("weights must be finite, nonnegative, and match the task count")
    return values @ matrix


def pcgrad(gradients: ArrayLike, order: ArrayLike) -> NDArray[np.float64]:
    """Apply deterministic PCGrad projections in an explicit peer order."""
    matrix = _matrix(gradients)
    sequence = np.asarray(order, dtype=np.int64)
    if sorted(sequence.tolist()) != list(range(len(matrix))):
        raise ValueError("order must be a permutation of task indices")
    original = matrix.copy()
    projected = matrix.copy()
    for i in sequence:
        for j in sequence:
            if i != j:
                dot = float(projected[i] @ original[j])
                if dot < 0:
                    projected[i] -= dot / max(float(original[j] @ original[j]), 1e-30) * original[j]
    return projected.mean(axis=0)


def target_projected_gradient(
    target: ArrayLike, auxiliary: ArrayLike, *, weight: float = 1.0,
) -> NDArray[np.float64]:
    """Project only a conflicting auxiliary component against the target gradient."""
    target_gradient = np.asarray(target, dtype=np.float64)
    auxiliary_gradient = np.asarray(auxiliary, dtype=np.float64)
    if (target_gradient.ndim != 1 or target_gradient.shape != auxiliary_gradient.shape
            or not np.isfinite(target_gradient).all() or not np.isfinite(auxiliary_gradient).all()
            or not np.isfinite(weight) or weight < 0):
        raise ValueError("target, auxiliary, and weight are invalid")
    norm_squared = float(target_gradient @ target_gradient)
    dot = float(target_gradient @ auxiliary_gradient)
    if dot < 0 and norm_squared > 0:
        auxiliary_gradient = auxiliary_gradient - dot / norm_squared * target_gradient
    return target_gradient + weight * auxiliary_gradient
