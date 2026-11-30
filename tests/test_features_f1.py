import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from ensemble_learning.features_f1 import make_f1_features

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from build_f1_snapshot import assemble


def market(n=90):
    close = np.arange(100.0, 100.0 + n)
    return pd.DataFrame({"instrument": "WIN", "session_date": "2026-01-02",
                         "candle_start_local": pd.date_range("2026-01-02 09:00", periods=n, freq="min"),
                         "high": close + 1, "low": close - 1, "close": close,
                         "volume": close * 2, "amount_stock": 2.0})


def test_formula_values_and_warmup():
    result = make_f1_features(market())
    assert result.shape == (90, 30)
    assert result.loc[3, "x_wma_distance_5"] != result.loc[3, "x_wma_distance_5"]
    assert result.loc[4, "x_wma_distance_5"] == pytest.approx(104 / (1540 / 15) - 1)
    assert result.loc[20, "x_rsi_14"] == pytest.approx(100)
    assert result.loc[20, "x_obv_change_14"] == pytest.approx(1)
    assert result.loc[20, "x_obv_slope_14"] == pytest.approx(1)
    assert result.loc[20, "x_vwap_distance"] == pytest.approx(120 / 110 - 1)
    assert result.loc[20, "x_stochastic_k_14"] == pytest.approx(100 * 14 / 15)
    assert result.loc[20, "x_atr_relative_14"] == pytest.approx(2 / 120)
    assert result.loc[20, "x_cci_14"] == pytest.approx(6.5 / (0.015 * 3.5))


def test_truncation_future_perturbation_and_group_isolation():
    a = market()
    b = market().assign(instrument="OTHER", close=lambda x: x.close * 3)
    both = pd.concat([a, b], ignore_index=True)
    full = make_f1_features(both)
    pd.testing.assert_frame_equal(full.iloc[:90].reset_index(drop=True), make_f1_features(a))
    prefix = make_f1_features(a.iloc[:55])
    pd.testing.assert_frame_equal(prefix, full.iloc[:55].reset_index(drop=True))
    changed = a.copy()
    changed.loc[55:, ["high", "low", "close", "volume"]] *= 2
    pd.testing.assert_frame_equal(prefix, make_f1_features(changed).iloc[:55])
    next_session = a.copy()
    next_session["session_date"] = "2026-01-05"
    next_session["candle_start_local"] += pd.Timedelta(days=3)
    joined = make_f1_features(pd.concat([a, next_session], ignore_index=True))
    pd.testing.assert_frame_equal(joined.iloc[90:].reset_index(drop=True), make_f1_features(next_session))


def test_zero_denominators_missing_and_june_rejected():
    data = market()
    data.loc[:, ["close", "high", "low", "volume", "amount_stock"]] = 0
    features = make_f1_features(data)
    assert not np.isinf(features.to_numpy()).any()
    assert features["x_vwap_distance"].isna().all()
    assert features["x_rsi_14"].isna().all()
    assert features["x_adx_14"].isna().all()
    data.loc[0, "close"] = np.nan
    with pytest.raises(ValueError, match="Invalid close"):
        make_f1_features(data)
    data = market()
    data["session_date"] = "2026-06-01"
    with pytest.raises(ValueError, match="June"):
        make_f1_features(data)


def test_assembly_preserves_originals_and_rejects_missing_keys():
    source = market(70)
    f0 = source[["instrument", "session_date"]].copy()
    f0["decision_time"] = (source.candle_start_local + pd.Timedelta(minutes=1)).dt.tz_localize(
        "America/Sao_Paulo"
    ).astype(str)
    for n in range(21):
        f0[f"x_original_{n}"] = np.arange(70) * (n + 0.5)
    for h in (5, 10, 15):
        f0[f"y_{h}m"] = np.arange(70) % 2
    result = assemble(f0, source)
    for name in [c for c in f0 if c.startswith(("x_", "y_"))]:
        pd.testing.assert_series_equal(result[name], f0[name])
    with pytest.raises(ValueError, match="keys"):
        assemble(f0, source.iloc[:-1])
