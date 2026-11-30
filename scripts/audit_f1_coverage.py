"""Audit F1 coverage and train-only redundancy, without fitting models."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from ensemble_learning.contracts import feature_columns, validate_sequence_frame
from ensemble_learning.sequences import build_causal_windows
from ensemble_learning.tracking import walk_forward_folds

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "data/processed/win_2026_single_contract_sequence_jan_may_f1_v2.csv"
OUT = ROOT / "reports/win_f1_v2/audit/revision2"
HASH = "ad690c5829ca412ef3468454847be5306576b80225dde968d90206dcd05b8294"
TARGETS = ["y_5m", "y_10m", "y_15m"]


def warmup_length(name: str) -> int | None:
    if name.startswith(("x_ema_distance_", "x_wma_distance_", "x_atr_relative_", "x_cci_")):
        return int(name.rsplit("_", 1)[1])
    if name.startswith("x_rsi_"):
        return int(name.rsplit("_", 1)[1]) + 1
    return {"x_macd_line": 26, "x_macd_signal": 34, "x_macd_histogram": 34,
            "x_bollinger_percent_b": 20, "x_bollinger_width": 20, "x_adx_14": 27,
            "x_plus_di_14": 14, "x_minus_di_14": 14, "x_obv_change_14": 14,
            "x_obv_slope_14": 14, "x_vwap_distance": 1, "x_stochastic_k_14": 14,
            "x_stochastic_d_3": 16}.get(name)


def stats(frame: pd.DataFrame, weights: np.ndarray, features: list[str], meta: dict) -> list[dict]:
    rows = []
    ordinal = frame.groupby(["instrument", "session_date"], sort=False).cumcount().to_numpy() + 1
    for name in features:
        vals = frame[name].to_numpy(dtype=float)
        finite = np.isfinite(vals)
        valid_weights = weights[finite]
        total = int(weights.sum())
        valid = int(valid_weights.sum())
        missing = int(weights[np.isnan(vals)].sum())
        minimum = warmup_length(name)
        warmup = int(weights[np.isnan(vals) & (ordinal < minimum)].sum()) if minimum else None
        nonfinite = total - valid - missing
        if valid:
            data = vals[finite]
            mean = float(np.average(data, weights=valid_weights))
            variance = float(np.average((data - mean) ** 2, weights=valid_weights))
        else:
            variance = None
        rows.append({**meta, "feature": name, "observed_positions": total,
                     "finite": valid, "finite_fraction": valid / total if total else None,
                     "missing_feature": missing, "missing_fraction": missing / total if total else None,
                     "missing_minimum_warmup": warmup,
                     "missing_after_minimum_warmup": missing - warmup if warmup is not None else None,
                     "infinite": nonfinite, "variance": variance,
                     "zero_variance": variance == 0 if variance is not None else None,
                     "all_missing": valid == 0})
    return rows


def inner_split(train: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    # Matches _training_validation_split(..., validation_fraction=0.2); labels
    # are irrelevant to features, but its label availability purge is reproduced.
    sessions = sorted(train.session_date.astype(str).unique())
    count = max(1, int(np.ceil(len(sessions) * 0.2)))
    fit = train.loc[train.session_date.astype(str).isin(sessions[:-count])].copy()
    val = train.loc[train.session_date.astype(str).isin(sessions[-count:])].copy()
    known = fit[[f"label_known_at_{h}m" for h in (5, 10, 15)]].max(axis=1)
    fit.loc[known.ge(val.decision_time.min()), TARGETS] = np.nan
    return fit, val


def main() -> None:
    with SOURCE.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != HASH:
            raise ValueError("Unexpected F1 hash")
    if (OUT / "coverage.csv").exists():
        raise FileExistsError("Audit output already exists")
    OUT.mkdir(parents=True, exist_ok=True)
    raw = pd.read_csv(SOURCE, float_precision="round_trip")
    if not raw.session_date.between("2026-01-01", "2026-05-31").all():
        raise ValueError("Reserved or out-of-scope dates")
    frame = validate_sequence_frame(raw)
    features = feature_columns(frame)
    if len(features) != 51 or any(c.startswith(("y_", "p_")) for c in features):
        raise ValueError("Unexpected feature set")
    records, pair_records, partitions = [], [], []
    for fold in walk_forward_folds(frame):
        name = fold["fold"]
        inner_train, inner_val = inner_split(fold["train"])
        sections = {"inner_train": inner_train, "inner_validation": inner_val,
                    "full_train": fold["train"],
                    "may_validation" if name == "fold04" else "oof": fold["oof"]}
        for section, data in sections.items():
            data = data.reset_index(drop=True)
            windows = build_causal_windows(data, feature_columns=features, target_columns=TARGETS)
            positions = windows.row_indices
            observed = positions[positions >= 0]
            weights = np.bincount(observed, minlength=len(data))
            anchor_weights = np.zeros(len(data), dtype=np.int64)
            # The last present slot is always the anchor candle itself.
            if not np.array_equal(positions[:, -1] >= 0, np.ones(len(positions), dtype=bool)):
                raise ValueError("An anchor candle is absent from its final slot")
            np.add.at(anchor_weights, positions[:, -1], 1)
            for population, counts in (("classical_anchors", anchor_weights),
                                       ("neural_observed_slots", weights)):
                records.extend(stats(data, counts, features,
                                     {"fold": name, "partition": section, "population": population,
                                      "anchors": len(positions), "slots_total": int(positions.size),
                                      "slots_absent_candle": int((positions < 0).sum())}))
            partitions.append({"fold": name, "partition": section, "rows": len(data),
                               "sessions": int(data.session_date.nunique()),
                               "start": str(data.session_date.min()), "end": str(data.session_date.max()),
                               "anchors": len(positions), "slots": int(positions.size),
                               "absent_slots": int((positions < 0).sum())})
            if section == "full_train":
                anchors = data.loc[anchor_weights > 0, features]
                for method in ("pearson", "spearman"):
                    matrix = anchors.corr(method=method)
                    matrix.to_csv(OUT / f"{name}_{method}.csv", float_format="%.12g")
                    for i, left in enumerate(features):
                        for right in features[i + 1:]:
                            value = matrix.loc[left, right]
                            if pd.notna(value) and abs(value) > 0.9:
                                pair_records.append({"fold": name, "method": method, "left": left,
                                                     "right": right, "correlation": value,
                                                     "above_095": abs(value) > 0.95,
                                                     "pairwise_finite": int(anchors[[left, right]].dropna().shape[0])})
                for feature in features:
                    vals = anchors[feature].dropna()
                    concentration = float(vals.value_counts(normalize=True).iloc[0]) if len(vals) else None
                    pair_records.append({"fold": name, "method": "concentration", "left": feature,
                                         "right": "", "correlation": concentration,
                                         "above_095": None, "pairwise_finite": len(vals)})
        print(name, flush=True)
    pd.DataFrame(records).to_csv(OUT / "coverage.csv", index=False)
    pd.DataFrame(pair_records).to_csv(OUT / "redundancy_pairs.csv", index=False)
    (OUT / "partitions.json").write_text(json.dumps(partitions, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
