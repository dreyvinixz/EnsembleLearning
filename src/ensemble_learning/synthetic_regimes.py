"""Controlled synthetic expert forecasts for analytical unit tests and later research."""

from dataclasses import dataclass
from typing import Literal

import numpy as np
from numpy.typing import NDArray
from scipy.signal import lfilter

Partition = Literal["development", "calibration", "evaluation"]
FloatArray = NDArray[np.float64]
IntArray = NDArray[np.int64]


@dataclass(frozen=True)
class SyntheticDesign:
    advantage: float = 0.10
    envelope_radius: float = 0.15
    persistence: float = 0.50
    signal_accuracy: float = 0.80
    signal_visible: bool = True
    invert_in_evaluation: bool = False
    center_autocorrelation: float = 0.65
    shared_noise_fraction: float = 0.0
    noise_sd: float = 0.025
    interior_biases: tuple[float, ...] = (0.0,) * 6
    additional_biases: tuple[float, ...] = ()


@dataclass(frozen=True)
class SyntheticSchedule:
    development: int = 500
    calibration: int = 200
    evaluation: int = 300
    warmup: int = 200
    label_delay: int = 1

    def origins(self, partition: Partition) -> IntArray:
        if partition not in ("development", "calibration", "evaluation"):
            raise ValueError("Unknown synthetic partition")
        counts = (self.development, self.calibration, self.evaluation, self.warmup, self.label_delay)
        if not all(isinstance(value, (int, np.integer)) for value in counts):
            raise ValueError("Synthetic partition lengths and label delay must be integers")
        if (self.warmup < 0 or self.label_delay < 0 or
                min(self.development, self.calibration, self.evaluation) <= self.label_delay):
            raise ValueError("Each synthetic partition must outlast the label delay")
        bounds = {
            "development": (0, self.development),
            "calibration": (self.development, self.development + self.calibration),
            "evaluation": (self.development + self.calibration,
                           self.development + self.calibration + self.evaluation),
        }
        start, end = bounds[partition]
        # A scored origin must mature strictly before the next partition boundary.
        return np.arange(start, end - self.label_delay, dtype=np.int64)


@dataclass(frozen=True)
class GateInputs:
    """Only current forecasts, with no outcomes, latent fields or time identifiers."""

    target: FloatArray
    auxiliary: FloatArray


@dataclass(frozen=True)
class SyntheticTruth:
    center: FloatArray
    regime: IntArray
    signal: IntArray
    eta_full: FloatArray
    eta_current: FloatArray
    outcome: IntArray
    available_at: IntArray


@dataclass(frozen=True)
class SyntheticTrajectory:
    schedule: SyntheticSchedule
    forecasts: GateInputs
    truth: SyntheticTruth

    def gate_inputs(self, partition: Partition) -> GateInputs:
        indices = self.schedule.origins(partition)
        return GateInputs(_readonly(self.forecasts.target[indices]),
                          _readonly(self.forecasts.auxiliary[indices]))


def _readonly(array):
    array.setflags(write=False)
    return array


def _validate(design: SyntheticDesign):
    if not 0 <= design.advantage <= 0.25 or not 0 < design.envelope_radius <= 0.25:
        raise ValueError("The Bernoulli probabilities and endpoints must stay in [0, 1]")
    if not 0.5 <= design.persistence <= 1 or not 0.5 <= design.signal_accuracy <= 1:
        raise ValueError("Persistence and signal accuracy must lie in [0.5, 1]")
    if not -1 < design.center_autocorrelation < 1 or not 0 <= design.shared_noise_fraction <= 1:
        raise ValueError("Invalid center dependence or shared noise fraction")
    if len(design.interior_biases) != 6 or len(design.additional_biases) not in (0, 2):
        raise ValueError("Use six interior experts, optionally with two additions")
    bound = np.max(np.abs(design.interior_biases + design.additional_biases))
    if not 0 <= design.noise_sd or not bound + np.sqrt(6) * design.noise_sd <= design.envelope_radius:
        raise ValueError("Interiors must stay inside the fixed endpoints for all noise fractions")


def generate_trajectory(
    design: SyntheticDesign, schedule: SyntheticSchedule, *, seed: int,
) -> SyntheticTrajectory:
    """Use the same seed and schedule to pair interventions on fixed random streams."""
    _validate(design)
    schedule.origins("development")
    size = schedule.warmup + schedule.development + schedule.calibration + schedule.evaluation
    rng_center, rng_regime, rng_signal, rng_noise, rng_outcome = (
        np.random.default_rng(stream) for stream in np.random.SeedSequence(seed).spawn(5)
    )
    phi = design.center_autocorrelation
    initial = rng_center.normal()
    innovations = rng_center.normal(size=size)
    process, _ = lfilter([np.sqrt(1 - phi**2)], [1, -phi], innovations, zi=[phi * initial])
    center = 0.5 + 0.25 * np.tanh(process)

    draws = rng_regime.random(size)
    signs = np.where(draws < design.persistence, 1, -1)
    signs[0] = 1 if draws[0] < 0.5 else -1
    regime = np.cumprod(signs)
    correct = rng_signal.random(size) < design.signal_accuracy
    signal = regime * np.where(correct, 1, -1)
    direction = np.ones(size, dtype=np.int64)
    if design.invert_in_evaluation:
        evaluation = schedule.warmup + schedule.development + schedule.calibration
        direction[evaluation:] = -1
    signal = signal * direction

    rho = design.shared_noise_fraction
    # Fixed draw shape retains all original experts when two are added or removed.
    errors = rng_noise.uniform(-np.sqrt(3), np.sqrt(3), size=(size, 9))
    noise = design.noise_sd * (rho * errors[:, :1] + np.sqrt(1 - rho**2) * errors[:, 1:])
    bias = np.asarray(design.interior_biases + design.additional_biases)
    interior = center[:, None] + noise[:, :len(bias)] + bias
    target = np.column_stack([center - design.envelope_radius,
                              center + design.envelope_radius, interior])
    auxiliary = np.full((size, target.shape[1], 2), 0.5)
    eta_current = center.copy()
    if design.signal_visible:
        auxiliary[:, 0, 0] += 0.1 * signal
        eta_current += design.advantage * (2 * design.signal_accuracy - 1) * direction * signal
    eta_full = center + design.advantage * regime
    outcome = (rng_outcome.random(size) < eta_full).astype(np.int64)

    used = slice(schedule.warmup, None)
    after_warmup = np.arange(size - schedule.warmup) + schedule.label_delay
    forecasts = GateInputs(_readonly(target[used]), _readonly(auxiliary[used]))
    truth = SyntheticTruth(*(_readonly(a[used]) for a in
                             (center, regime, signal, eta_full, eta_current, outcome)),
                           _readonly(after_warmup))
    return SyntheticTrajectory(schedule, forecasts, truth)


def expected_brier(probability, eta):
    """Conditional risk of the binary squared Brier score."""
    return eta * (1 - eta) + (probability - eta)**2


def convex_oracle(expert_probabilities, target):
    """Project eta for the theoretical oracle, or the outcome for hindsight only."""
    return np.clip(target, expert_probabilities.min(axis=1), expert_probabilities.max(axis=1))
