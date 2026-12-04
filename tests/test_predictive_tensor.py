from itertools import product

import numpy as np
import pandas as pd
import pytest

from ensemble_learning import predictive_tensor as tensor


@pytest.fixture
def panel():
    anchors = pd.DataFrame({
        "instrument": ["WINJ26", "WINM26"],
        "session_date": ["2026-02-02", "2026-05-04"],
        "decision_time": pd.to_datetime(["2026-02-02T13:00Z", "2026-05-04T13:00Z"], utc=True),
        "fold": ["fold01", "fold04"],
        "y_5m": [0, 1],
        "y_10m": [1, 0],
        "y_15m": [1, 1],
    })
    reference, labels = tensor.prediction_reference(anchors)
    frame = reference.to_frame(index=False).assign(y_true=labels, p_up=np.linspace(0, 1, 6))
    return anchors, reference, labels, frame


def test_shuffled_and_timezone_shifted_predictions_reconstruct_exactly(panel):
    anchors, reference, labels, frame = panel
    shuffled = frame.sample(frac=1, random_state=43)
    shuffled["decision_time"] = shuffled.decision_time.dt.tz_convert("America/Sao_Paulo")
    positions, values = tensor.align_predictions(shuffled, reference, labels)
    aligned = tensor.canonical_matrix(positions, values, len(anchors))
    np.testing.assert_array_equal(aligned.ravel(), frame.p_up)
    assert tensor.reconstruct(aligned, positions, values) == 0
    aligned[0, 0] += 1e-15
    with pytest.raises(ValueError, match="reconstruction"):
        tensor.reconstruct(aligned, positions, values)


@pytest.mark.parametrize("defect,pattern", [
    ("missing", "joint horizon"), ("duplicate", "Duplicate"), ("key", "joint horizon"),
    ("label", "labels"), ("nan", "probabilities"), ("range", "probabilities"),
    ("june", "outside February–May"),
])
def test_alignment_rejects_incomplete_or_invalid_inputs(panel, defect, pattern):
    _, reference, labels, frame = panel
    if defect == "missing":
        frame = frame.loc[frame.scale != "15m"]
    elif defect == "duplicate":
        frame = pd.concat([frame.iloc[:-1], frame.iloc[[0]]], ignore_index=True)
    elif defect == "key":
        frame.loc[0, "instrument"] = "OTHER"
    elif defect == "label":
        frame.loc[0, "y_true"] = 1
    elif defect == "nan":
        frame.loc[0, "p_up"] = np.nan
    elif defect == "range":
        frame.loc[0, "p_up"] = 1.001
    elif defect == "june":
        frame.loc[0, "session_date"] = "2026-06-01"
    with pytest.raises(ValueError, match=pattern):
        tensor.align_predictions(frame, reference, labels)


def test_private_partition_round_trip_and_group_averages(tmp_path, monkeypatch, panel):
    anchors, _, labels, _ = panel
    monkeypatch.setattr(tensor, "PARTITIONS", {"oof_feb_apr": 1, "may_validation": 1})
    p = np.empty((2, 4, 2, 3, 2))
    for a, architecture, strategy, horizon, seed in product(
        range(2), range(4), range(2), range(3), range(2)
    ):
        p[a, architecture, strategy, horizon, seed] = (
            0.25 * a + 0.03125 * architecture + 0.125 * strategy + 0.015625 * horizon
            + 0.0078125 * seed
        )
    legacy = 1 - p
    classical = np.ones((2, 9, 3))
    hashes, dimensions = tensor.save_partitions(tmp_path, anchors, p, legacy, classical)
    assert len(hashes) == 14
    assert hashes["may_validation/P.npy"] == tensor.sha256(tmp_path / "may_validation/P.npy")
    assert dimensions["oof_feb_apr"]["P"]["shape"] == [1, 4, 2, 3, 2]
    np.testing.assert_array_equal(tensor.read_partition_array(tmp_path, "P"), p)
    np.testing.assert_array_equal(tensor.read_partition_array(tmp_path, "P_legacy_audit"), legacy)
    np.testing.assert_array_equal(tensor.read_partition_array(tmp_path, "P_classical"), classical)
    np.testing.assert_array_equal(tensor.read_partition_array(tmp_path, "y_true").ravel(), labels)
    np.testing.assert_array_equal(
        tensor.read_partition_array(tmp_path, "P_avg"), (p[..., 0] + p[..., 1]) / 2
    )
    expected = p[:, 0, :, :, 0] + 1.5 * 0.03125 + 0.5 * 0.0078125
    np.testing.assert_array_equal(tensor.read_partition_array(tmp_path, "P_group"), expected)
    may = pd.read_parquet(tmp_path / "may_validation" / "anchors.parquet")
    assert (may.anchor_index[0], may.global_anchor_index[0], may.fold[0]) == (0, 1, "fold04")
