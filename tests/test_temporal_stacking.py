import importlib
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from ensemble_learning import temporal_stacking as ts
from ensemble_learning.dame_linear import make_split
from ensemble_learning.predictive_tensor import check_file

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def runner(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    return importlib.import_module("run_dame_c02")


def test_bootstrap_replays_complete_ordered_sessions_and_rejects_partial_sessions():
    sessions = np.array(["feb02"] * 2 + ["feb03"] * 3 + ["feb04"] * 4 + ["mar02"] * 7)
    dates, blocks = ts.session_blocks(sessions, np.arange(9))
    draws, sample = ts.draw_sessions(blocks, 42)
    replay, indices = ts.draw_sessions(blocks, 42)
    np.testing.assert_array_equal(draws, replay)
    np.testing.assert_array_equal(sample, indices)
    np.testing.assert_array_equal(dates, ["feb02", "feb03", "feb04"])
    assert len(draws) == len(dates)
    cursor = 0
    for index in draws:
        expected = blocks[index]
        np.testing.assert_array_equal(sample[cursor:cursor + len(expected)], expected)
        cursor += len(expected)
    assert cursor == len(sample)
    assert sample.max() < 9
    with pytest.raises(ValueError, match="complete sessions"):
        ts.session_blocks(sessions, np.arange(8))


def synthetic_history():
    dates = np.repeat(pd.date_range("2026-02-02", periods=6).strftime("%Y-%m-%d"), 8)
    start = pd.to_datetime(dates + "T13:00Z")
    anchors = pd.DataFrame({"session_date": dates, "decision_time": start})
    features = np.random.default_rng(1).uniform(0.05, 0.95, (len(anchors), 8))
    labels = np.tile([0, 1], len(anchors) // 2)
    return anchors, features, labels


def test_requires_strict_order_and_label_availability():
    anchors, _, _ = synthetic_history()
    dates = anchors.session_date.unique()
    with pytest.raises(ValueError, match="chronological"):
        make_split(anchors, dates[:2], dates[1:3])
    anchors.loc[anchors.session_date.eq(dates[2]), "decision_time"] = pd.Timestamp(
        dates[1] + "T21:02Z"
    )
    with pytest.raises(ValueError, match="not eligible"):
        make_split(anchors, dates[:2], dates[2:3])


def test_fit_and_selection_ignore_current_evaluation_labels(runner):
    anchors, features, labels = synthetic_history()
    dates = anchors.session_date.unique()
    outer = make_split(anchors, dates[:5], dates[5:])
    inner = [make_split(anchors, dates[:i], dates[i:i+1]) for i in (2, 3, 4)]
    config = {"inverse_regularization": [0.1, 1], "solver": "lbfgs",
              "max_iter": 1000, "tolerance": 1e-9, "bootstrap_replicas": 100}
    base = {"seed": 42, "variant": "42", "fold": "fold02", "horizon": "5m"}
    sessions = anchors.session_date.to_numpy()
    first = runner.fit_cell(features, labels, outer, inner, sessions, base, config)
    perturbed = labels.copy()
    perturbed[outer.evaluate] ^= 1
    second = runner.fit_cell(features, perturbed, outer, inner, sessions, base, config)
    for a, b in zip(first[:3], second[:3], strict=True):
        np.testing.assert_array_equal(a, b)
        assert np.isfinite(a).all() and ((a >= 0) & (a <= 1)).all()
    assert first[3] == second[3]
    members = [row for row in first[3] if row["stage"] == "block_bagging"]
    assert len(members) == len({row["replica_seed"] for row in members}) == 100
    assert all(set(row["sampled_sessions"]) <= set(dates[:5]) for row in members)
    assert all(len(row["sampled_sessions"]) == len(dates[:5]) for row in members)
    draws = []
    for row in members:
        samples = np.concatenate([np.flatnonzero(sessions == date)
                                  for date in row["sampled_sessions"]])
        assert row["n_train"] == len(samples)
        logits = features[outer.evaluate] @ row["coefficients"] + row["intercept"]
        draws.append(1 / (1 + np.exp(-logits)))
    np.testing.assert_allclose(first[1], np.mean(draws, axis=0), rtol=0, atol=1e-15)
    np.testing.assert_allclose(first[2], np.std(draws, axis=0), rtol=0, atol=1e-15)


def test_alignment_rejects_mismatched_keys_labels_and_invalid_probabilities(runner):
    expected = pd.DataFrame({name: [0, 1] for name in runner.KEYS})
    frame = expected.assign(p_up=[0.0, 1.0], y_pred=[0, 1])
    runner.assert_aligned(frame, expected)
    for column in ("anchor_index", "decision_time", "y_true"):
        with pytest.raises(AssertionError):
            runner.assert_aligned(frame.assign(**{column: [1, 0]}), expected)
    with pytest.raises(AssertionError):
        runner.assert_aligned(frame.iloc[:1], expected)
    for invalid in (np.nan, np.inf, -0.001, 1.001):
        with pytest.raises(ValueError, match="Invalid probability"):
            runner.assert_aligned(frame.assign(p_up=[0.0, invalid]), expected)


@pytest.mark.parametrize("blocked", ["may_validation", "test_june", "legacy"])
def test_blocked_partition_symlinks_are_rejected_before_read(runner, tmp_path, monkeypatch, blocked):
    target = tmp_path / blocked
    target.mkdir()
    (tmp_path / runner.PARTITION).symlink_to(target, target_is_directory=True)
    monkeypatch.setattr(runner, "load_oof", lambda *_: pytest.fail("Unexpected read"))
    with pytest.raises(ValueError, match="Only the corrected OOF partition"):
        runner.load_sources(tmp_path, tmp_path, tmp_path)


def test_archived_c01_reporting_artifacts_are_unchanged(runner):
    folder = ROOT / "reports/dame-c01-static-aggregation"
    manifest = folder / "manifest.json"
    check_file(manifest, runner.C01_HASH)
    source = runner.read_json(manifest)
    check_file(folder / "PROTOCOL.md", source["protocol_sha256"])
    for name, checksum in source["output_sha256"].items():
        check_file(folder / name, checksum)
    assert source["b0_historical_availability"] == "NOT_EVALUATED"
