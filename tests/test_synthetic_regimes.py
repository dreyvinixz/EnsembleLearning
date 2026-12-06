from dataclasses import fields, replace

import numpy as np
import pytest

from ensemble_learning import synthetic_regimes as simulation
from ensemble_learning.eight_expert_gate import (
    CONTRAST,
    constant_coordinates,
    design,
    gate_weights,
    loss_gradient,
)


@pytest.fixture
def schedule():
    return simulation.SyntheticSchedule(135, 71, 90, 12, 2)


def test_observability_preserves_truth_roster_envelope_and_hindsight(schedule):
    design = simulation.SyntheticDesign()
    show = simulation.generate_trajectory(design, schedule, seed=42)
    hide = simulation.generate_trajectory(replace(design, signal_visible=False), schedule, seed=42)
    for key in ("center", "eta_full", "regime", "signal", "outcome", "available_at"):
        np.testing.assert_array_equal(getattr(show.truth, key), getattr(hide.truth, key))
    np.testing.assert_array_equal(show.forecasts.target, hide.forecasts.target)
    np.testing.assert_array_equal(show.forecasts.target.min(axis=1), hide.forecasts.target.min(axis=1))
    np.testing.assert_array_equal(show.forecasts.target.max(axis=1), hide.forecasts.target.max(axis=1))
    oracle_show = simulation.convex_oracle(show.forecasts.target, show.truth.outcome)
    oracle_hide = simulation.convex_oracle(hide.forecasts.target, hide.truth.outcome)
    np.testing.assert_array_equal(oracle_show, oracle_hide)
    np.testing.assert_array_equal(hide.forecasts.auxiliary, 0.5)
    np.testing.assert_array_equal(hide.truth.eta_current, hide.truth.center)
    np.testing.assert_allclose(show.truth.eta_full, show.truth.center + .1 * show.truth.regime)
    np.testing.assert_allclose(show.truth.eta_current, show.truth.center + .06 * show.truth.signal)


def test_inversion_only_flips_the_visible_channel_at_the_evaluation_boundary(schedule):
    design = simulation.SyntheticDesign(persistence=.9)
    stable = simulation.generate_trajectory(design, schedule, seed=42)
    inverted = simulation.generate_trajectory(
        replace(design, invert_in_evaluation=True), schedule, seed=42
    )
    boundary = schedule.development + schedule.calibration
    np.testing.assert_array_equal(stable.truth.signal[:boundary], inverted.truth.signal[:boundary])
    np.testing.assert_array_equal(stable.truth.signal[boundary:], -inverted.truth.signal[boundary:])
    np.testing.assert_array_equal(stable.truth.eta_current, inverted.truth.eta_current)
    np.testing.assert_array_equal(stable.truth.outcome, inverted.truth.outcome)
    np.testing.assert_array_equal(stable.forecasts.target, inverted.forecasts.target)


def test_duplicates_and_quality_interventions_leave_endpoints_and_labels(schedule):
    design = simulation.SyntheticDesign()
    independent = simulation.generate_trajectory(design, schedule, seed=8)
    duplicate = simulation.generate_trajectory(
        replace(design, shared_noise_fraction=1.0), schedule, seed=8
    )
    changes = simulation.generate_trajectory(replace(design, additional_biases=(.04, -.04)),
                                             schedule, seed=8)
    neutral = simulation.generate_trajectory(replace(design, additional_biases=(0., 0.)),
                                             schedule, seed=8)
    p = duplicate.forecasts.target
    np.testing.assert_array_equal(p[:, 2:], np.broadcast_to(p[:, 2:3], p[:, 2:].shape))
    np.testing.assert_array_equal(changes.forecasts.target[:, :8], independent.forecasts.target)
    np.testing.assert_allclose(changes.forecasts.target[:, 8:] - neutral.forecasts.target[:, 8:],
                               np.broadcast_to([.04, -.04], changes.forecasts.target[:, 8:].shape))
    for other in (duplicate, changes, neutral):
        np.testing.assert_array_equal(other.forecasts.target.min(axis=1),
                                      independent.forecasts.target.min(axis=1))
        np.testing.assert_array_equal(other.forecasts.target.max(axis=1),
                                      independent.forecasts.target.max(axis=1))
        np.testing.assert_array_equal(other.truth.outcome, independent.truth.outcome)


def test_gate_inputs_expose_only_current_forecasts_and_purge_boundaries(schedule):
    source = simulation.generate_trajectory(simulation.SyntheticDesign(), schedule, seed=6)
    repeat = simulation.generate_trajectory(simulation.SyntheticDesign(), schedule, seed=6)
    np.testing.assert_array_equal(source.truth.outcome, repeat.truth.outcome)
    np.testing.assert_array_equal(source.forecasts.target, repeat.forecasts.target)
    assert [field.name for field in fields(simulation.GateInputs)] == ["target", "auxiliary"]
    dev = schedule.origins("development")
    cal = schedule.origins("calibration")
    test = schedule.origins("evaluation")
    assert source.truth.available_at[dev].max() < cal.min()
    assert source.truth.available_at[cal].max() < test.min()
    assert len(dev) + len(cal) + len(test) == len(source.truth.outcome) - 3 * schedule.label_delay
    np.testing.assert_array_equal(source.gate_inputs("evaluation").target,
                                  source.forecasts.target[test])
    assert not source.gate_inputs("evaluation").target.flags.writeable
    with pytest.raises(ValueError, match="partition"):
        source.gate_inputs("unknown")
    with pytest.raises(ValueError, match="outlast"):
        replace(schedule, calibration=1).origins("calibration")


@pytest.mark.parametrize("alpha", (0.5, 0.8, 1.0))
def test_binary_brier_gain_from_symmetric_signal_by_exact_enumeration(alpha):
    q, g, radius = 0.44, 0.10, 0.15
    r = np.repeat([-1, 1], 2)
    signal = np.tile([-1, 1], 2)
    mass = 0.5 * np.where(signal == r, alpha, 1 - alpha)
    eta = q + g * r
    posterior = q + g * (2 * alpha - 1) * signal
    experts = np.tile([q - radius, q + radius], (len(r), 1))
    np.testing.assert_array_equal(simulation.convex_oracle(experts, posterior), posterior)
    before = simulation.expected_brier(q, eta)
    after = simulation.expected_brier(posterior, eta)
    np.testing.assert_allclose(after, eta * (1 - posterior)**2 + (1 - eta) * posterior**2)
    assert mass @ (before - after) == pytest.approx(g**2 * (2 * alpha - 1)**2, abs=1e-15)


def test_hidden_persistent_regime_can_be_informative_given_previous_outcome():
    # With center .5, observing Y_prev=1 gives P(R_prev=1 | Y_prev)=.6.
    prior = .5
    gain = .1
    posterior = prior * (.5 + gain) / .5
    for persistence, expected in ((.5, .50), (.9, .516)):
        prob_current_plus = persistence * posterior + (1 - persistence) * (1 - posterior)
        forecast = .5 + gain * (2 * prob_current_plus - 1)
        assert forecast == pytest.approx(expected, abs=1e-14)


def test_projection_is_optimal_with_eta_outside_the_convex_envelope():
    experts = np.array([[.3, .4, .5], [.4, .6, .7], [.3, .4, .5]])
    eta = np.array([.1, .8, .45])
    optimum = simulation.convex_oracle(experts, eta)
    np.testing.assert_array_equal(optimum, [.3, .7, .45])
    for p in experts.T:
        assert np.all(simulation.expected_brier(optimum, eta) <= simulation.expected_brier(p, eta))


def test_c03_constant_submodel_uses_exactly_the_existing_intercept_penalty():
    static = np.array([.7, .3, 0, 0, 0, 0, 0, 0])
    b0 = constant_coordinates(.95 * static + .05 / 8)
    chosen = b0 + np.linspace(-.1, .1, len(b0))
    p = np.arange(16).reshape(2, 8) / 16
    y = np.array([0, 1])
    # Zero slopes in the original C03 objective coincide with the proposed constant control.
    matrix = np.vstack([chosen, np.zeros_like(chosen)])
    reference = np.vstack([b0, np.zeros_like(b0)])
    objective, _ = loss_gradient(matrix.ravel(), design(np.zeros((2, 1))), p, y,
                                 reference, np.array([[.0001], [.03]]))
    weights = gate_weights(chosen @ CONTRAST.T)
    expected = np.mean((p @ weights - y)**2) + .0001 / 2 * ((chosen-b0)**2).sum()
    assert objective == pytest.approx(expected, abs=1e-15)
    assert np.all(weights > 0) and np.any(static == 0)
