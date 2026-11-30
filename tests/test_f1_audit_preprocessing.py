"""Synthetic preprocessing checks; no estimator training or selection."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler

torch = pytest.importorskip("torch")

from ensemble_learning.contracts import feature_columns
from ensemble_learning.neural_training import (
    _fit_normalizer,
    _training_validation_split,
    _transform_features,
    _WindowDataset,
    validate_checkpoint_preprocessor,
)
from ensemble_learning.sequences import build_causal_windows

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from audit_f1_coverage import inner_split


def test_51_features_train_only_normalization_and_window_mask():
    columns = [f"x_{i:02}" for i in range(51)]
    fit = pd.DataFrame({name: np.arange(65, dtype=float) + i for i, name in enumerate(columns)})
    fit.loc[5, columns[0]] = np.nan
    later = fit + 10000
    later.loc[5, columns[0]] = np.nan
    assert feature_columns(fit) == columns
    normalizer = _fit_normalizer(fit, columns)
    assert normalizer == _fit_normalizer(fit.copy(), columns)
    assert _fit_normalizer(later, columns) != normalizer
    values = _transform_features(fit, columns, normalizer)
    assert values.shape == (65, 51) and np.isfinite(values).all()
    imputer = SimpleImputer(strategy="median").fit(fit[columns])
    scaler = StandardScaler().fit(imputer.transform(fit[columns]))
    saved = (imputer.statistics_.copy(), scaler.mean_.copy())
    scaler.transform(imputer.transform(later[columns]))
    np.testing.assert_array_equal(imputer.statistics_, saved[0])
    np.testing.assert_array_equal(scaler.mean_, saved[1])
    checkpoint = {"feature_columns": columns, "normalizer": normalizer}
    validate_checkpoint_preprocessor(checkpoint, columns, normalizer)
    with pytest.raises(ValueError, match="order"):
        validate_checkpoint_preprocessor(checkpoint, columns[::-1], normalizer)

    # Remove one clock minute without fabricating its candle.
    timestamps = pd.date_range("2026-01-02 09:01", periods=66, freq="min", tz="America/Sao_Paulo")
    timestamps = timestamps.delete(20)
    context = fit.assign(instrument="WIN", session_date="2026-01-02", decision_time=timestamps,
                         features_available_at=timestamps, y_5m=1, y_10m=0, y_15m=1)
    windows = build_causal_windows(context, feature_columns=columns,
                                   target_columns=["y_5m", "y_10m", "y_15m"])
    dataset = _WindowDataset(windows, values, ["y_5m", "y_10m", "y_15m"])
    assert dataset.features.shape[1:] == (60, 52)
    absent = windows.row_indices < 0
    np.testing.assert_array_equal(dataset.features[:, :, -1], (~absent).astype(np.float32))
    assert np.all(dataset.features[absent] == 0)
    assert not set(columns) & {"y_5m", "y_10m", "y_15m", "p_5m"}
    assert torch.isfinite(dataset.feature_tensor).all()


def test_audit_internal_split_matches_runner():
    days = pd.date_range("2026-01-01", periods=11, freq="D", tz="UTC")
    frame = pd.DataFrame({"session_date": days.strftime("%Y-%m-%d"), "decision_time": days})
    for h in (5, 10, 15):
        frame[f"y_{h}m"] = 1.0
        frame[f"label_known_at_{h}m"] = days + pd.Timedelta("1h")
        frame[f"label_info_end_{h}m"] = days
    expected = _training_validation_split(frame, validation_fraction=0.2)
    actual = inner_split(frame)
    for left, right in zip(actual, expected, strict=True):
        pd.testing.assert_frame_equal(left, right)
