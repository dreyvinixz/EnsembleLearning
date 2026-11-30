"""Session-local causal F1 indicators; conventions are in feature-engineering-f1.md."""
from __future__ import annotations

import numpy as np
import pandas as pd


def _divide(a: pd.Series, b: pd.Series) -> pd.Series:
    return a.div(b.replace(0, np.nan)).replace([np.inf, -np.inf], np.nan)


def _ema(s: pd.Series, n: int, *, wilder: bool = False) -> pd.Series:
    return s.ewm(alpha=1 / n if wilder else 2 / (n + 1), adjust=False, min_periods=n).mean()


def _indicators(g: pd.DataFrame) -> pd.DataFrame:
    c, h, low, qty = (g[k].astype(float) for k in ("close", "high", "low", "amount_stock"))
    out: dict[str, pd.Series] = {}
    for n in (5, 15, 30, 60):
        out[f"x_ema_distance_{n}"] = _divide(c, _ema(c, n)) - 1
        weights = np.arange(1, n + 1, dtype=float)
        wma = c.rolling(n).apply(lambda x, w=weights: np.dot(x, w) / w.sum(), raw=True)
        out[f"x_wma_distance_{n}"] = _divide(c, wma) - 1
    delta = c.diff()
    for n in (7, 14, 21):
        gain = _ema(delta.clip(lower=0), n, wilder=True)
        loss = _ema(-delta.clip(upper=0), n, wilder=True)
        out[f"x_rsi_{n}"] = 100 * _divide(gain, gain + loss)
    macd = _ema(c, 12) - _ema(c, 26)
    signal = _ema(macd, 9)
    for name, values in (("line", macd), ("signal", signal), ("histogram", macd - signal)):
        out[f"x_macd_{name}"] = _divide(values, c)
    mean = c.rolling(20).mean()
    std = c.rolling(20).std(ddof=0)
    out["x_bollinger_percent_b"] = _divide(c - (mean - 2 * std), 4 * std)
    out["x_bollinger_width"] = _divide(4 * std, mean)
    prev = c.shift()
    tr = pd.concat([h - low, (h - prev).abs(), (low - prev).abs()], axis=1).max(axis=1)
    for n in (7, 14, 21):
        out[f"x_atr_relative_{n}"] = _divide(_ema(tr, n, wilder=True), c)
    up, down = h.diff(), -low.diff()
    plus = up.where((up > down) & (up > 0), 0.0)
    minus = down.where((down > up) & (down > 0), 0.0)
    smoothed_tr = _ema(tr, 14, wilder=True)
    pdi = 100 * _divide(_ema(plus, 14, wilder=True), smoothed_tr)
    mdi = 100 * _divide(_ema(minus, 14, wilder=True), smoothed_tr)
    dx = 100 * _divide((pdi - mdi).abs(), pdi + mdi)
    out["x_adx_14"] = _ema(dx, 14, wilder=True).where(dx.notna())
    out["x_plus_di_14"] = pdi
    out["x_minus_di_14"] = mdi
    flow = np.sign(delta).fillna(0) * qty
    obv = flow.cumsum()
    out["x_obv_change_14"] = _divide(flow.rolling(14).sum(), qty.rolling(14).sum())
    weights = np.arange(14, dtype=float) - 6.5
    slope = obv.rolling(14).apply(lambda x: np.dot(x, weights) / np.dot(weights, weights), raw=True)
    out["x_obv_slope_14"] = _divide(slope, qty.rolling(14).mean())
    vwap = _divide(g["volume"].astype(float).cumsum(), qty.cumsum())
    out["x_vwap_distance"] = _divide(c, vwap) - 1
    lowest, highest = low.rolling(14).min(), h.rolling(14).max()
    k = 100 * _divide(c - lowest, highest - lowest)
    out["x_stochastic_k_14"] = k
    out["x_stochastic_d_3"] = k.rolling(3).mean()
    typical = (h + low + c) / 3
    for n in (14, 20, 30):
        avg = typical.rolling(n).mean()
        mad = typical.rolling(n).apply(lambda x: np.abs(x - x.mean()).mean(), raw=True)
        out[f"x_cci_{n}"] = _divide(typical - avg, 0.015 * mad)
    return pd.DataFrame(out, index=g.index)


def make_f1_features(market: pd.DataFrame) -> pd.DataFrame:
    """Return 30 ordered features aligned to input rows; reject invalid or June data."""
    required = {"instrument", "session_date", "candle_start_local", "high", "low", "close",
                "volume", "amount_stock"}
    missing = required - set(market.columns)
    if missing:
        raise ValueError(f"Missing market columns: {sorted(missing)}")
    frame = market.reset_index(drop=True).copy()
    dates = pd.to_datetime(frame.session_date, errors="raise")
    times = pd.to_datetime(frame.candle_start_local, errors="raise")
    if dates.isna().any() or times.isna().any() or (dates >= pd.Timestamp("2026-06-01")).any():
        raise ValueError("Missing dates or reserved June and later are forbidden")
    if not (dates.dt.date == times.dt.date).all():
        raise ValueError("Candle and session dates differ")
    keys = ["instrument", "session_date", "candle_start_local"]
    if frame[keys].isna().any().any() or frame.duplicated(keys).any():
        raise ValueError("Missing or duplicate candle keys")
    for col in ("high", "low", "close", "volume", "amount_stock"):
        values = pd.to_numeric(frame[col], errors="raise")
        if not np.isfinite(values).all() or (values < 0).any():
            raise ValueError(f"Invalid {col}")
    ordered = frame.sort_values(keys, kind="stable")
    parts = [_indicators(g) for _, g in ordered.groupby(["instrument", "session_date"], sort=False)]
    return pd.concat(parts).sort_index().reset_index(drop=True)
