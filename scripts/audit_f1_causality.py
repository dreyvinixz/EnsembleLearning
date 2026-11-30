"""Read-only causal audit of approved Jan-May F1 and its extracted market source."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from ensemble_learning.features_f1 import make_f1_features
from ensemble_learning.sequences import build_causal_windows

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/processed"
F1 = DATA / "win_2026_single_contract_sequence_jan_may_f1_v2.csv"
MARKET = DATA / "win_2026_single_contract_jan_may_v1/market_candles.parquet"
OUT = ROOT / "reports/win_f1_v2/audit/causality_verified_v2.json"
EXPECTED = {
    F1: "ad690c5829ca412ef3468454847be5306576b80225dde968d90206dcd05b8294",
    MARKET: "1430e2f0139e1c2f68cc6a5acef957a4acb13f1f8a7dfeff19805a83032a15d2",
}


def sha(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def main() -> None:
    if OUT.exists():
        raise FileExistsError(OUT)
    for path, expected in EXPECTED.items():
        if sha(path) != expected:
            raise ValueError(f"Unexpected hash: {path.name}")
    f1 = pd.read_csv(F1, float_precision="round_trip")
    market = pd.read_parquet(MARKET)
    if not f1.session_date.between("2026-01-01", "2026-05-31").all():
        raise ValueError("F1 outside authorized dates")
    if not market.session_date.between("2026-01-01", "2026-05-31").all():
        raise ValueError("Market outside authorized dates")
    features = [c for c in f1 if c.startswith("x_")]
    added = features[21:]
    if len(features) != 51 or len(added) != 30:
        raise ValueError("Unexpected feature schema")
    windows = build_causal_windows(f1, feature_columns=features,
                                   target_columns=["y_5m", "y_10m", "y_15m"])
    keys = ["instrument", "session_date", "decision_time"]
    anchors = windows.anchors[keys].copy()
    f1["decision_time"] = pd.to_datetime(f1.decision_time, utc=True)
    anchors["decision_time"] = pd.to_datetime(anchors.decision_time, utc=True)
    anchor_slots = {tuple(row): slots for row, slots in zip(
        anchors.itertuples(index=False, name=None), windows.row_indices, strict=True
    )}
    market["decision_time"] = (pd.to_datetime(market.candle_start_local) + pd.Timedelta("1min"))\
        .dt.tz_localize("America/Sao_Paulo").dt.tz_convert("UTC")
    merged = market.merge(f1[keys + added], on=keys, validate="one_to_one", how="inner")
    if len(merged) != len(f1) or len(merged) != len(market):
        raise ValueError("Market/snapshot key mismatch")
    checks = {"sessions": 0, "instants": 0, "snapshot_values": 0,
              "truncation": 0, "future_perturbation": 0,
              "session_isolation": 0, "contract_isolation": 0, "gap_checks": 0}
    atol, rtol = 1e-10, 1e-10
    grouped_anchors = {(a, b): x for (a, b), x in anchors.groupby(keys[:2])}
    for key, group in merged.groupby(keys[:2], sort=True):
        group = group.sort_values("decision_time").reset_index(drop=True)
        eligible = grouped_anchors.get(key)
        if eligible is None or len(eligible) < 3:
            raise ValueError(f"Session lacks 3 eligible anchors: {key}")
        calculated = make_f1_features(group)
        np.testing.assert_allclose(calculated[added], group[added], rtol=rtol, atol=atol,
                                   equal_nan=True, err_msg=f"snapshot {key}")
        checks["snapshot_values"] += len(group) * len(added)
        anchor_times = eligible.decision_time.sort_values().reset_index(drop=True)
        chosen = anchor_times.iloc[[0, len(anchor_times) // 2, len(anchor_times) - 1]]
        for cutoff in chosen:
            before = group.loc[group.decision_time <= cutoff].reset_index(drop=True)
            truncated = make_f1_features(before)
            np.testing.assert_allclose(truncated[added].iloc[-1],
                                       calculated.loc[len(before) - 1, added],
                                       rtol=rtol, atol=atol, equal_nan=True)
            fields = ["high", "low", "close", "volume", "amount_stock"]
            modified = group.copy().astype({c: float for c in fields})
            later = modified.decision_time > cutoff
            modified.loc[later, fields] *= 1.23
            perturbed = make_f1_features(modified)
            np.testing.assert_allclose(perturbed.loc[len(before) - 1, added],
                                       calculated.loc[len(before) - 1, added],
                                       rtol=rtol, atol=atol, equal_nan=True)
            slots = anchor_slots[(key[0], key[1], cutoff)]
            expected_times = pd.date_range(end=cutoff, periods=60, freq="min")
            actual_times = set(before.decision_time)
            expected_mask = np.array([t in actual_times for t in expected_times])
            np.testing.assert_array_equal(slots >= 0, expected_mask)
            checks["truncation"] += 1
            checks["future_perturbation"] += 1
            checks["gap_checks"] += 1
            checks["instants"] += 1
        other = group.copy()
        other["instrument"] = "OTHER_ISOLATION"
        other[["high", "low", "close", "volume"]] *= 1.37
        combined = make_f1_features(pd.concat([group, other], ignore_index=True))
        np.testing.assert_allclose(combined.iloc[:len(group)][added], calculated[added],
                                   rtol=rtol, atol=atol, equal_nan=True)
        checks["contract_isolation"] += 1
        other = group.copy()
        other["session_date"] = "2026-01-01" if key[1] != "2026-01-01" else "2026-01-02"
        other["candle_start_local"] = pd.to_datetime(other.session_date) + (
            pd.to_datetime(group.candle_start_local) - pd.to_datetime(group.session_date)
        )
        other[["high", "low", "close", "volume"]] *= 1.37
        combined = make_f1_features(pd.concat([group, other], ignore_index=True))
        np.testing.assert_allclose(combined.iloc[:len(group)][added], calculated[added],
                                   rtol=rtol, atol=atol, equal_nan=True)
        checks["session_isolation"] += 1
        checks["sessions"] += 1
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps({"status": "PASS", "checks": checks, "rtol": rtol, "atol": atol,
                               "sources": {p.name: h for p, h in EXPECTED.items()},
                               "sample": "first, middle and last eligible anchor of each session"},
                              indent=2) + "\n", encoding="utf-8")
    print(json.dumps(checks))


if __name__ == "__main__":
    main()
