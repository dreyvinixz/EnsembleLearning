from __future__ import annotations

import numpy as np
import pytest

from scripts.dame_t03_synthetic import pcgrad, target_projected_gradient, weighted_gradient


def test_uniform_and_zero_auxiliary_weights_recover_controls():
    gradients = np.array([[1.0, 2.0], [3.0, 4.0], [-1.0, 1.0]])
    np.testing.assert_array_equal(weighted_gradient(gradients, [1, 1, 1]), gradients.sum(0))
    np.testing.assert_array_equal(weighted_gradient(gradients, [1, 0, 0]), gradients[0])


def test_pcgrad_preserves_nonconflicting_gradients_and_removes_conflicting_component():
    np.testing.assert_array_equal(pcgrad([[1, 0], [0, 2]], [0, 1]), [0.5, 1.0])
    projected = pcgrad([[1, 0], [-1, 1]], [0, 1])
    np.testing.assert_allclose(projected, [0.25, 0.75])


def test_target_projection_removes_negative_target_component_deterministically():
    first = target_projected_gradient([1, 0], [-2, 1], weight=0.5)
    second = target_projected_gradient([1, 0], [-2, 1], weight=0.5)
    np.testing.assert_array_equal(first, [1.0, 0.5])
    np.testing.assert_array_equal(first, second)
    assert first @ np.array([1.0, 0.0]) > 0


def test_invalid_task_weights_and_pcgrad_order_are_rejected():
    with pytest.raises(ValueError, match="weights"):
        weighted_gradient([[1, 2], [3, 4]], [1, -1])
    with pytest.raises(ValueError, match="permutation"):
        pcgrad([[1, 2], [3, 4]], [0, 0])
