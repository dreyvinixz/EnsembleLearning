"""Descriptive IL/MTL analysis on the canonical A04 OOF partition."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, log_loss, matthews_corrcoef, roc_auc_score

from ensemble_learning.feature_contract import F0_SHA256
from ensemble_learning.pairing import KEYS
from ensemble_learning.predictive_tensor import (
    ANCHOR_KEYS,
    ARCHITECTURES,
    SCALES,
    SEEDS,
    STRATEGIES,
    check_file,
    read_json,
    require,
    summarize_neural,
)

PARTITION = "oof_feb_apr"
A04_MANIFEST_SHA256 = "d76bd7dee037574e7f63e4d58c50f058729d73763444b7ede3bba61e8fbbb2b8"
N = 26_978
AXES = {
    "P": ["anchor", "architecture", "strategy", "horizon", "seed"],
    "P_avg": ["anchor", "architecture", "strategy", "horizon"],
    "P_group": ["anchor", "strategy", "horizon"],
    "y_true": ["anchor", "horizon"],
}
SHAPES = {"P": (N, 4, 2, 3, 2), "P_avg": (N, 4, 2, 3),
          "P_group": (N, 2, 3), "y_true": (N, 3)}
FOLD_MONTH = {"fold01": "2026-02", "fold02": "2026-03", "fold03": "2026-04"}
FOLD_N = {"fold01": 7858, "fold02": 10091, "fold03": 9029}


def load_oof(partition: Path, manifest_path: Path):
    """Read exactly the five requested OOF files from an A04 build."""
    check_file(manifest_path, A04_MANIFEST_SHA256)
    manifest = read_json(manifest_path)
    require(
        manifest["schema_version"] == 1 and manifest["snapshot_sha256"] == F0_SHA256
        and manifest["feature_contract"] == "F0-historical"
        and manifest["target_contract"] == "b0_retrospective"
        and manifest["target_class_mapping"] == {"0": "DOWNTREND", "1": "UPTREND"}
        and manifest["b0_historical_availability"] == "NOT_EVALUATED"
        and manifest["test_june_accessed"] is False
        and manifest["decision_time_timezone"] == "UTC"
        and manifest["session_timezone"] == "America/Sao_Paulo"
        and manifest["anchor_keys"] == ANCHOR_KEYS and manifest["prediction_keys"] == KEYS
        and manifest["joint_eligibility"] == {
            "window_minutes": 60, "minimum_observed_candles": 48,
            "first_decision_local": "10:00", "require_all_horizons": True,
        }
        and manifest["partition_anchors"][PARTITION] == N,
        "A04 manifest contract mismatch",
    )
    ids = {"architecture": ARCHITECTURES, "strategy": STRATEGIES, "horizon": SCALES, "seed": SEEDS}
    for axis, values in ids.items():
        require(tuple(manifest["axis_identities"][axis]) == values, f"A04 axis mismatch: {axis}")
    hashes = {
        name: manifest["output_sha256"][f"{PARTITION}/{name}"]
        for name in ("anchors.parquet", *(f"{name}.npy" for name in AXES))
    }
    for name, digest in hashes.items():
        check_file(partition / name, digest)
    anchors = pd.read_parquet(partition / "anchors.parquet")
    arrays = {}
    for name, axes in AXES.items():
        a = np.load(partition / f"{name}.npy", allow_pickle=False)
        dtype = "uint8" if name == "y_true" else "float64"
        require(
            manifest["array_axes"][name] == axes
            and manifest["dimensions"][PARTITION][name]
            == {"shape": list(SHAPES[name]), "dtype": dtype}
            and a.shape == SHAPES[name] and a.dtype == dtype,
            f"A04 shape, dtype or axis mismatch: {name}",
        )
        require(np.isfinite(a).all() and ((a >= 0) & (a <= 1)).all(), f"Invalid A04 values: {name}")
        arrays[name] = a
    validate_anchors(anchors)
    p_avg, p_group = summarize_neural(arrays["P"])
    require(np.array_equal(p_avg, arrays["P_avg"]) and np.array_equal(p_group, arrays["P_group"]),
            "A04 aggregate arrays differ from their declared uniform means")
    return anchors, arrays, hashes


def validate_anchors(anchors):
    require(not anchors[ANCHOR_KEYS].isna().any().any()
            and not anchors.duplicated(ANCHOR_KEYS).any(), "Null or duplicate anchor keys")
    require(np.array_equal(anchors.anchor_index, np.arange(N))
            and np.array_equal(anchors.global_anchor_index, np.arange(N)),
            "Anchor indices are missing or out of order")
    require(anchors.fold.value_counts().to_dict() == FOLD_N
            and anchors.fold.map(FOLD_MONTH).eq(anchors.session_date.str[:7]).all()
            and anchors.session_date.between("2026-02-01", "2026-04-30").all(),
            "Anchors do not match the three OOF folds")
    times = anchors.decision_time
    require(str(times.dt.tz) == "UTC"
            and times.dt.tz_convert("America/Sao_Paulo").dt.strftime("%Y-%m-%d")
            .eq(anchors.session_date).all(), "Anchor timestamp and session date differ")
    require(anchors.sort_values(["fold", "session_date", "decision_time", "instrument"])
            .index.equals(anchors.index), "Anchors are not in canonical order")


def pearson(a, b):
    a, b = np.asarray(a), np.asarray(b)
    if len(a) < 2 or np.ptp(a) == 0 or np.ptp(b) == 0:
        return None
    return float(np.corrcoef(a, b)[0, 1])


def scores(y, p):
    both_classes = len(np.unique(y)) == 2
    return {
        "mcc": float(matthews_corrcoef(y, p >= 0.5)),
        "brier": float(np.mean(np.square(y - p))),
        "log_loss": float(log_loss(y, np.clip(p, 1e-7, 1 - 1e-7), labels=[0, 1])),
        "roc_auc": float(roc_auc_score(y, p)) if both_classes else None,
        "average_precision": float(average_precision_score(y, p)) if both_classes else None,
    }


def paired_statistics(y, il, mtl):
    il_correct, mtl_correct = (il >= 0.5) == y, (mtl >= 0.5) == y
    return {
        **{f"{key}_il": value for key, value in scores(y, il).items()},
        **{f"{key}_mtl": value for key, value in scores(y, mtl).items()},
        "prediction_pearson": pearson(il, mtl),
        "residual_pearson": pearson(y - il, y - mtl),
        "disagreement": float(np.mean((il >= 0.5) != (mtl >= 0.5))),
        "both_correct": float(np.mean(il_correct & mtl_correct)),
        "il_only_correct": float(np.mean(il_correct & ~mtl_correct)),
        "mtl_only_correct": float(np.mean(~il_correct & mtl_correct)),
        "double_fault": float(np.mean(~il_correct & ~mtl_correct)),
        "mean_abs_probability_disagreement": float(np.mean(np.abs(il - mtl))),
    }


def advantage(y, il, mtl):
    d = il - mtl
    delta = np.square(y - mtl) - np.square(y - il)
    residual = delta - 2 * d * (y - (il + mtl) / 2)
    error = float(np.max(np.abs(residual)))
    require(error <= 8 * np.finfo(np.float64).eps, "Relative Brier identity failed")
    return d, delta, error


def advantage_summary(d, delta, weights=None):
    mean = float(np.average(delta, weights=weights))
    return {
        "n": len(delta),
        "mean_d": float(np.average(d, weights=weights)),
        "mean_abs_d": float(np.average(np.abs(d), weights=weights)),
        "delta_mean": mean,
        "delta_sd": float(np.sqrt(np.average(np.square(delta - mean), weights=weights))),
        "delta_positive": float(np.average(delta > 0, weights=weights)),
        "delta_negative": float(np.average(delta < 0, weights=weights)),
        "delta_zero": float(np.average(delta == 0, weights=weights)),
    }


def session_weights(sessions):
    _, inverse, counts = np.unique(sessions, return_inverse=True, return_counts=True)
    return 1 / counts[inverse]


def oracle_comparison(y, il, mtl, sessions):
    """Retrospective probability selectors using the same Brier objective as evaluation."""
    _, delta, _ = advantage(y, il, mtl)
    by_session = pd.Series(delta).groupby(sessions).transform("mean").to_numpy()
    uniform = (il + mtl) / 2
    rows = []
    for weighting, weights in (("observation", np.ones(len(y))),
                               ("equal_session", session_weights(sessions))):
        il_fixed = np.average(delta, weights=weights) >= 0
        predictions = {
            "il_group": (il, np.ones(len(y), dtype=bool)),
            "mtl_group": (mtl, np.zeros(len(y), dtype=bool)),
            "uniform": (uniform, None),
            "best_fixed_retrospective": (il if il_fixed else mtl, np.full(len(y), il_fixed)),
            "session_oracle_retrospective": (np.where(by_session >= 0, il, mtl), by_session >= 0),
            "observation_oracle_retrospective": (np.where(delta >= 0, il, mtl), delta >= 0),
        }
        brier = {name: float(np.average(np.square(y - p), weights=weights))
                 for name, (p, _) in predictions.items()}
        for name, (p, chosen_il) in predictions.items():
            rows.append({
                "weighting": weighting, "method": name, "n": len(y),
                "n_sessions": len(np.unique(sessions)),
                "brier": brier[name],
                "gain_vs_fixed": brier["best_fixed_retrospective"] - brier[name],
                "gain_vs_uniform": brier["uniform"] - brier[name],
                "il_selection_fraction": None if chosen_il is None else
                float(np.average(chosen_il, weights=weights)),
                "fixed_strategy": "il" if il_fixed else "mtl",
                "observation_weighted_scores": scores(y, p) if weighting == "observation" else None,
            })
    return rows


def scopes(arrays):
    for index, architecture in enumerate(ARCHITECTURES):
        yield architecture, "mean", arrays["P_avg"][:, index]
        for j, seed in enumerate(SEEDS):
            yield architecture, str(seed), arrays["P"][:, index, :, :, j]
    yield "group", "mean", arrays["P_group"]
    for j, seed in enumerate(SEEDS):
        yield "group", str(seed), arrays["P"][:, :, :, :, j].mean(axis=1)


def analyze(anchors, arrays):
    sessions = anchors.session_date.to_numpy()
    months = anchors.session_date.str[:7].to_numpy()
    y = arrays["y_true"]
    tables = {name: [] for name in (
        "complementarity", "session_advantage", "month_advantage", "dependence", "oracle_comparison"
    )}
    max_error = 0.0
    for scope, seed, probabilities in scopes(arrays):
        session_curves = []
        delta_curves = []
        for h, scale in enumerate(SCALES):
            meta = {"scope": scope, "seed": seed, "horizon": scale}
            il, mtl = probabilities[:, :, h].T
            d, delta, error = advantage(y[:, h], il, mtl)
            max_error = max(max_error, error)
            delta_curves.append(delta)
            pair = paired_statistics(y[:, h], il, mtl)
            session_means = []
            for session, ids in anchors.groupby("session_date", sort=True).indices.items():
                row = advantage_summary(d[ids], delta[ids])
                session_means.append(row["delta_mean"])
                tables["session_advantage"].append({**meta, "session_date": session,
                    "month": session[:7], "fold": FOLD_MONTH_INV[session[:7]], **row})
            session_curves.append(session_means)
            for month in np.unique(months):
                selected = months == month
                for weighting, weights in (
                    ("observation", None), ("equal_session", session_weights(sessions[selected]))
                ):
                    row = advantage_summary(d[selected], delta[selected], weights)
                    tables["month_advantage"].append({**meta, "month": month,
                        "weighting": weighting, "n_sessions": len(np.unique(sessions[selected])), **row})
            lag1 = pearson(session_means[:-1], session_means[1:])
            tables["dependence"].append({**meta, "kind": "consecutive_sessions",
                "other_horizon": scale, "pearson": lag1, "n_pairs": len(session_means) - 1})
            for weighting, weights in (
                ("observation", None), ("equal_session", session_weights(sessions))
            ):
                tables["complementarity"].append({
                    **meta, "weighting": weighting,
                    "n_sessions": len(session_means),
                    **(pair if weighting == "observation" else {}),
                    **advantage_summary(d, delta, weights),
                    "session_delta_min": float(min(session_means)),
                    "session_delta_max": float(max(session_means)),
                    "session_delta_sd": float(np.std(session_means)),
                    "positive_sessions": int(np.count_nonzero(np.asarray(session_means) > 0)),
                    "negative_sessions": int(np.count_nonzero(np.asarray(session_means) < 0)),
                })
            if (scope, seed) == ("group", "mean"):
                tables["oracle_comparison"].extend(
                    {"horizon": scale, **row} for row in oracle_comparison(y[:, h], il, mtl, sessions)
                )
        for a, scale in enumerate(SCALES):
            for b in range(a + 1, len(SCALES)):
                for kind, curves in (("cross_horizon_anchor", delta_curves),
                                     ("cross_horizon_session", session_curves)):
                    tables["dependence"].append({
                        "scope": scope, "seed": seed, "horizon": scale,
                        "kind": kind, "other_horizon": SCALES[b],
                        "pearson": pearson(curves[a], curves[b]), "n_pairs": len(curves[a]),
                    })
    return tables, max_error


FOLD_MONTH_INV = {value: key for key, value in FOLD_MONTH.items()}



if __name__ == "__main__":
    from ensemble_learning.complementarity_report import main

    main()
