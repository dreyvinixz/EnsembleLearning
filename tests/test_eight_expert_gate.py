import importlib
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy.optimize import check_grad

from ensemble_learning import eight_expert_gate as gate
from ensemble_learning.dame_linear import make_split
from ensemble_learning.predictive_tensor import check_file, read_json
from ensemble_learning.static_aggregation import static_predict

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def runner(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    return importlib.import_module("run_dame_c03")


def test_translation_invariance_and_static_recovery():
    rng = np.random.default_rng(42)
    logits = rng.normal(size=(18, 8))
    np.testing.assert_allclose(gate.gate_weights(logits), gate.gate_weights(logits + 72.0),
                               rtol=0, atol=5e-15)
    np.testing.assert_allclose(gate.CONTRAST.sum(axis=0), 0, rtol=0, atol=5e-16)
    np.testing.assert_allclose(gate.CONTRAST.T @ gate.CONTRAST, np.eye(7), rtol=0, atol=5e-16)
    static = np.arange(1, 9) / 36
    coefficients = np.vstack([gate.constant_coordinates(static), np.zeros((2, 7))])
    experts = rng.uniform(size=(18, 8))
    p, w = gate.predictions(coefficients, rng.normal(size=(18, 2)), experts)
    np.testing.assert_allclose(w, np.tile(static, (18, 1)), rtol=0, atol=3e-16)
    np.testing.assert_allclose(p, static_predict(experts, static), rtol=0, atol=3e-16)
    assert ((p >= experts.min(axis=1)) & (p <= experts.max(axis=1))).all()
    with pytest.raises(ValueError, match="strictly positive"):
        gate.constant_coordinates([1, 0, 0, 0, 0, 0, 0, 0])


def test_outcome_gradient_and_convex_probability_bounds():
    rng = np.random.default_rng(8)
    inputs = gate.design(rng.normal(size=(23, 3)))
    experts = rng.uniform(size=(23, 8))
    labels = rng.integers(0, 2, size=len(experts))
    reference = rng.normal(size=(4, 7))
    penalty = np.array([.0001, .03, .03, .03])[:, None]
    args = (inputs, experts, labels, reference, penalty)
    error = check_grad(lambda z: gate.loss_gradient(z, *args)[0],
                       lambda z: gate.loss_gradient(z, *args)[1], rng.normal(size=28))
    assert error < 1e-7
    p, w = gate.predictions(rng.normal(size=(4, 7)), inputs[:, 1:], experts)
    np.testing.assert_allclose(w.sum(axis=1), 1, rtol=0, atol=1e-15)
    assert np.isfinite(p).all() and (w >= 0).all()
    assert ((p >= experts.min(axis=1)) & (p <= experts.max(axis=1))).all()
    experts[0, 0] = np.nan
    with pytest.raises(ValueError, match="finite"):
        gate.predictions(reference, inputs[:, 1:], experts)


def test_whitening_dimension_and_rank_are_training_only():
    rng = np.random.default_rng(42)
    raw = rng.normal(size=(30, 4))
    features = np.column_stack([raw, raw[:, 0] + raw[:, 1], raw[:, 0] ** 2])
    projection = gate.fit_projection(features[:20], 1e-10, dimension=4)
    assert projection.rank == 5 and projection.components.shape == (6, 4)
    train = projection.transform(features[:20])
    np.testing.assert_allclose(train.mean(axis=0), 0, rtol=0, atol=1e-14)
    np.testing.assert_allclose(train.T @ train / len(train), np.eye(4), rtol=0, atol=1e-14)
    with pytest.raises(ValueError, match="training rank"):
        gate.fit_projection(features[:20], 1e-10, dimension=6)


def test_fitting_and_selection_ignore_current_evaluation_outcomes(runner):
    rng = np.random.default_rng(42)
    dates = np.repeat(pd.date_range("2026-02-02", periods=6).strftime("%Y-%m-%d"), 10)
    anchors = pd.DataFrame({"session_date": dates, "decision_time": pd.to_datetime(dates + "T13:00Z")})
    days = np.unique(dates)
    outer = make_split(anchors, days[:5], days[5:])
    inner = [make_split(anchors, days[:i], days[i:i+1]) for i in (2, 3, 4)]
    splits = [*inner, outer]
    experts = rng.uniform(size=(len(dates), 8))
    inputs, labels = experts[:, :4], rng.integers(2, size=len(dates))
    static = [np.full(8, 1 / 8)] * len(splits)
    config = read_json(ROOT / "reports" / runner.STAGE / "config.json")
    config["slope_penalties"] = [0.03, 0.3]
    args = (splits, static, None, config)
    first = runner.evaluate_view(inputs, experts, labels, *args)
    perturbed = labels.copy()
    perturbed[outer.evaluate] ^= 1
    repeated = runner.evaluate_view(inputs, experts, perturbed, *args)
    np.testing.assert_array_equal(first[0], repeated[0])
    np.testing.assert_array_equal(first[1], repeated[1])
    assert first[2:] == repeated[2:]
    assert 0 < first[3]["effective_df"] < first[3]["free_parameters"]
    assert len(first[2]) == 6 and sum(row["selected"] for row in first[2]) == 3
    with pytest.raises(ValueError, match="chronological"):
        make_split(anchors, days[:5], days[4:])


@pytest.mark.parametrize("blocked", ("may_validation", "test_june", "legacy"))
def test_blocked_partitions_rejected(runner, tmp_path, blocked):
    target = tmp_path / blocked
    target.mkdir()
    (tmp_path / runner.PARTITION).symlink_to(target, target_is_directory=True)
    with pytest.raises(ValueError, match="Only the corrected OOF partition"):
        runner.oof_partition(tmp_path)


def test_source_hashes_and_frozen_control_files(runner):
    c02 = ROOT / "reports" / runner.C02
    b02 = ROOT / "reports/dame-b02-structured-disagreement/manifest.json"
    check_file(b02, runner.B02_HASH)
    check_file(c02 / "manifest.json", runner.C02_HASH)
    manifest = read_json(c02 / "manifest.json")
    for name, digest in manifest["output_sha256"].items():
        check_file(c02 / name, digest)
    expected = pd.DataFrame({name: [0, 1] for name in runner.KEYS})
    valid = expected.assign(p_up=[0.4, 0.6], y_pred=[0, 1])
    runner.assert_aligned(valid, expected)
    with pytest.raises(AssertionError):
        runner.assert_aligned(valid.assign(y_true=[1, 0]), expected)
    with pytest.raises(AssertionError):
        runner.assert_aligned(valid.iloc[::-1], expected)


def test_bootstrap_uses_classes_and_replays_joint_family(runner):
    rows = []
    for method in ("left", "right"):
        for horizon in runner.SCALES:
            for day, fold in (("02", "fold02"), ("03", "fold02"), ("04", "fold03"), ("05", "fold03")):
                for y in (0, 1):
                    rows.append({"method": method, "horizon": horizon, "fold": fold,
                                 "session_date": f"2026-03-{day}", "variant": "seed_mean",
                                 "y_true": y, "y_pred": y if method == "left" else 1 - y,
                                 "p_up": 0.5})
    panel = pd.DataFrame(rows)
    config = {"bootstrap_iterations": 40, "bootstrap_seed": 42}
    paired = runner.paired_intervals(panel, [("left", "right")], config)
    pd.testing.assert_frame_equal(paired, runner.paired_intervals(panel, [("left", "right")], config))
    assert len(paired) == 8 and paired.n_sessions.eq(4).all()
    assert paired.loc[paired.metric.eq("brier"), "difference_left_minus_right"].eq(0).all()
    assert paired.loc[paired.metric.eq("mcc"), "difference_left_minus_right"].eq(2).all()
