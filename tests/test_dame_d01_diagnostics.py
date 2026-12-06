import importlib
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from ensemble_learning.predictive_tensor import check_file, read_json

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def runner(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    return importlib.import_module("run_dame_d01")


def test_brier_expansion_retains_positive_quadratic_cost(runner):
    rng = np.random.default_rng(42)
    y = rng.integers(2, size=1000)
    adaptive = rng.uniform(size=len(y))
    linear, quadratic, difference, error = runner.diag.brier_terms(adaptive, y, y)
    np.testing.assert_array_equal(linear, 0)
    np.testing.assert_array_equal(quadratic, difference)
    assert (quadratic > 0).all() and error == 0
    linear, quadratic, difference, error = runner.diag.brier_terms(adaptive, 0.5*y + 0.25, y)
    np.testing.assert_allclose(linear + quadratic, difference, atol=2e-15, rtol=0)
    assert error <= 2e-15


def test_oracle_information_and_expert_tie_accounting(runner):
    rows = np.tile(np.linspace(.1, .9, 8), (4, 1))
    outcome = np.array([0, 1, 0, 1])
    dates = np.repeat(["march1", "march2"], 2)
    groups = rows.reshape(4, 4, 2).mean(axis=1)
    _, experts, spectrum, oracles = runner.diag.diversity(rows, outcome, groups, dates, {})
    assert oracles["observation_envelope_brier"] == pytest.approx(.01)
    assert oracles["observation_expert_brier"] == oracles["observation_envelope_brier"]
    assert oracles["session_expert_brier"] > oracles["observation_expert_brier"]
    assert sum(expert["fractional_best_frequency"] for expert in experts) == pytest.approx(1.0)
    assert next(r for r in spectrum if r["design"] == "centered")["effective_rank"] == 0
    constant = np.full((4, 8), .5)
    _, experts, spectrum, _ = runner.diag.diversity(constant, outcome, groups, dates, {})
    assert all(row["unique_best_frequency"] == 0 for row in experts)
    assert all(row["fractional_best_frequency"] == .125 for row in experts)
    assert all(row["effective_rank"] == 0 for row in spectrum)


def test_circular_blocks_preserve_order_and_stratum_size(runner):
    for length in (1, 3, 5):
        first = runner.diag.circular_draws(8, length, 50, np.random.default_rng(42))
        again = runner.diag.circular_draws(8, length, 50, np.random.default_rng(42))
        assert first.shape == (50, 8) and first.min() == 0 and first.max() == 7
        np.testing.assert_array_equal(first, again)
        for block in range(0, 8, length):
            assert ((np.diff(first[:, block:block + length], axis=1) % 8) == 1).all()


def test_inference_shares_outcomes_and_replays_for_each_block_size(runner):
    rows = []
    for h in runner.SCALES:
        for month, fold in (("03", "fold02"), ("04", "fold03")):
            for day in range(1, 7):
                for model in ("a", "b"):
                    for y in (0, 1):
                        prediction = y if day % 2 or model == "a" else 1 - y
                        rows.append({
                            "variant": "seed_mean", "method": model, "horizon": h, "fold": fold,
                            "session_date": f"2026-{month}-{day:02}", "p_up": .25 + .5*prediction,
                            "y_pred": prediction, "y_true": y,
                        })
    panel = pd.DataFrame(rows)
    pairs = [("a", "b")]
    result = runner.diag.temporal_inference(panel, pairs, iterations=90)
    pd.testing.assert_frame_equal(result, runner.diag.temporal_inference(panel, pairs, iterations=90))
    assert result.groupby("block_sessions").size().to_dict() == {1: 8, 3: 8, 5: 8}
    assert result.n_sessions.eq(12).all()
    assert result.loc[result.metric.eq("brier"), "difference_left_minus_right"].eq(-.25).all()
    assert result.loc[result.metric.eq("mcc"), "difference_left_minus_right"].eq(1).all()


@pytest.mark.parametrize("blocked", ("may_validation", "test_june", "legacy"))
def test_rejects_non_oof_partitions(runner, tmp_path, blocked):
    blocked_folder = tmp_path / blocked
    blocked_folder.mkdir()
    (tmp_path / "oof_feb_apr").symlink_to(blocked_folder, target_is_directory=True)
    with pytest.raises(ValueError, match="Only the corrected OOF partition"):
        runner.oof_partition(tmp_path)


def test_frozen_intervals_and_alignment(runner):
    for stage, manifest_hash, intervals in (
        (runner.C02, runner.C02_HASH, "paired_max_t.csv"),
        (runner.C03, runner.C03_HASH, "paired_intervals.csv"),
    ):
        directory = ROOT / "reports" / stage
        manifest = directory / "manifest.json"
        check_file(manifest, manifest_hash)
        check_file(directory / intervals, read_json(manifest)["output_sha256"][intervals])
    expected = pd.DataFrame({name: [0, 1] for name in runner.KEYS})
    panel = expected.assign(p_up=[.1, .9], y_pred=[0, 1])
    runner.assert_aligned(panel, expected)
    with pytest.raises(AssertionError):
        runner.assert_aligned(panel.assign(y_true=[1, 0]), expected)


def test_noncircular_blocks_do_not_wrap(runner):
    preliminary = importlib.import_module("run_dame_d01_preliminary_protocol")
    draws = preliminary.noncircular_draws(8, 5, 100, np.random.default_rng(42))
    np.testing.assert_array_equal(
        draws, preliminary.noncircular_draws(8, 5, 100, np.random.default_rng(42))
    )
    assert draws.shape == (100, 8)
    assert ((np.diff(draws[:, :5], axis=1) == 1).all()
            and (np.diff(draws[:, 5:], axis=1) == 1).all())
    assert (draws[:, 0] <= 3).all() and (draws[:, 5] <= 3).all()
