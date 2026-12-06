import importlib
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def power(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    return importlib.import_module("simulate_e00_power")


def test_restart_of_each_bootstrap_window_and_reproducibility(power):
    counts = power.block_counts(8, 5, 100, np.random.default_rng(42))
    np.testing.assert_array_equal(counts, power.block_counts(8, 5, 100, np.random.default_rng(42)))
    assert np.all(counts.sum(axis=1) == 8)
    assert np.max(counts) <= 2
    with pytest.raises(ValueError, match="fit the window"):
        power.block_counts(3, 5, 10, np.random.default_rng(42))
    assert power.design_effect(63, 0) == 1
    assert 1 < power.design_effect(63, .3) < power.design_effect(63, .6)


def test_intervals_and_joint_classification_do_not_mix_contrasts(power):
    rng = np.random.default_rng(4)
    values = rng.normal(0, .005, size=(2, 3, 40, 10, 2))
    counts = np.stack([power.block_counts(40, 10, 500, rng) for _ in range(6)])
    lo, hi = power.basic_intervals(values, counts.reshape(2, 3, 500, 40), .05)
    shifted = power.basic_intervals(values - .002, counts.reshape(2, 3, 500, 40), .05)
    np.testing.assert_allclose(shifted[0], lo - .002, atol=1e-15)
    np.testing.assert_allclose(shifted[1], hi - .002, atol=1e-15)
    decisions = power.summarize_intervals(np.array([[-.004, -.004], [-.0002, -.002]]),
                                          np.array([[-.002, -.002], [.0002, -.0015]]),
                                          -.002, .001)
    assert decisions["joint_superiority"] == .5
    assert decisions["joint_inconclusive"] == .5
    assert decisions["joint_equivalence"] == 0
