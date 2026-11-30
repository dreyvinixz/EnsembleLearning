import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from ensemble_learning.contracts import feature_columns, validate_sequence_frame
from ensemble_learning.sequences import build_causal_windows
from ensemble_learning.validation import validate_feature_allowlist


def _snapshot_builder():
    path = Path(__file__).resolve().parents[1] / "scripts/prepare_b0_baseline_snapshot.py"
    spec = importlib.util.spec_from_file_location("sequence_snapshot_builder", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_context_snapshot_retains_candles_before_first_prediction_anchor():
    stamps = pd.date_range("2026-01-05 09:00", periods=90, freq="min")
    rows = []
    for index, stamp in enumerate(stamps):
        close = 100 + index / 10
        row = {
            "instrument": "WIN", "asset_id": 1, "session_date": "2026-01-05",
            "candle_start_local": stamp, "open": close, "high": close + 1,
            "low": close - 1, "close": close, "average": close,
            "volume": index + 1, "business": index + 1, "amount_stock": index + 1,
        }
        row.update({f"y_b0_{h}m": index % 2 for h in (5, 10, 15)})
        rows.append(row)
    source = pd.DataFrame(rows)
    market = source.drop(columns=[f"y_b0_{h}m" for h in (5, 10, 15)])
    labels = source[["instrument", "asset_id", "session_date", "candle_start_local",
                     *[f"y_b0_{h}m" for h in (5, 10, 15)]]]

    context = _snapshot_builder().make_snapshot(market, labels, include_context_bars=True)
    validated = validate_sequence_frame(context)
    windows = build_causal_windows(
        validated, feature_columns=feature_columns(validated),
        target_columns=["y_5m", "y_10m", "y_15m"],
    )

    assert len(validated) == 90
    assert validated.decision_time.min() == pd.Timestamp("2026-01-05T12:01:00Z")
    assert windows.anchors.iloc[0].decision_time == pd.Timestamp("2026-01-05T13:00:00Z")
    assert windows.observed_candles[0] == 60


def test_real_feature_generator_is_invariant_to_truncation_and_future_perturbation():
    stamps = pd.date_range("2026-01-05 09:00", periods=100, freq="min")
    market_rows, label_rows = [], []
    for index, stamp in enumerate(stamps):
        close = 100 + index * 0.07 + np.sin(index / 5)
        keys = {
            "instrument": "WIN", "asset_id": 1, "session_date": "2026-01-05",
            "candle_start_local": stamp,
        }
        market_rows.append({
            **keys, "open": close - 0.1, "high": close + 0.7, "low": close - 0.8,
            "close": close, "average": close + 0.02, "volume": 100 + index,
            "business": 50 + index, "amount_stock": 1000 + 5 * index,
        })
        label_rows.append({**keys, **{f"y_b0_{h}m": index % 2 for h in (5, 10, 15)}})
    market, labels = pd.DataFrame(market_rows), pd.DataFrame(label_rows)
    builder = _snapshot_builder()
    full = builder.make_snapshot(market, labels, include_context_bars=True)
    features = feature_columns(full)

    for position in (65, 80, 95):
        cutoff = stamps[position] + pd.Timedelta(minutes=1)
        prefix = market.loc[market.candle_start_local < cutoff]
        prefix_labels = labels.loc[labels.candle_start_local < cutoff]
        truncated = builder.make_snapshot(
            prefix, prefix_labels, include_context_bars=True
        )
        observed_decision = (stamps[position] + pd.Timedelta(minutes=1)).tz_localize(
            "America/Sao_Paulo"
        )
        full_row = full.loc[full.decision_time.eq(observed_decision), features].iloc[0]
        truncated_row = truncated.loc[
            truncated.decision_time.eq(observed_decision), features
        ].iloc[0]
        np.testing.assert_allclose(full_row.to_numpy(float), truncated_row.to_numpy(float),
                                   equal_nan=True)

        perturbed = market.copy()
        future = perturbed.candle_start_local >= cutoff
        perturbed.loc[future, ["open", "high", "low", "close", "average"]] *= 3.0
        perturbed.loc[future, ["volume", "business", "amount_stock"]] *= 10.0
        changed = builder.make_snapshot(perturbed, labels, include_context_bars=True)
        before_cutoff = full.decision_time <= observed_decision
        np.testing.assert_allclose(
            full.loc[before_cutoff, features].to_numpy(float),
            changed.loc[before_cutoff, features].to_numpy(float),
            equal_nan=True,
        )

    future_injected = full.assign(x_future_close=market.close.shift(-1).to_numpy())
    with pytest.raises(ValueError, match="Target or retrospective"):
        injected_features = feature_columns(future_injected)
        validate_feature_allowlist(injected_features, injected_features)
