"""B01 descriptive IL/MTL complementarity on the A04 February-April OOF tensor."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    log_loss,
    matthews_corrcoef,
    roc_auc_score,
)

BASE = "1b5b0d732283180017e60ea9f9cbf63344974b31"
MANIFEST_BLOB = "6636a087ac22147c9b79881155902487f5823ff5"
PARTITION = "oof_feb_apr"
N = 26978
ARCHITECTURES = ("mlp", "cnn1d", "lstm", "gru")
HORIZONS = ("5m", "10m", "15m")
SEEDS = (42, 43)
SHAPES = {
    "P": (N, 4, 2, 3, 2), "P_avg": (N, 4, 2, 3),
    "P_group": (N, 2, 3), "y_true": (N, 3),
}
AXES = {
    "P": ["anchor", "architecture", "strategy", "horizon", "seed"],
    "P_avg": ["anchor", "architecture", "strategy", "horizon"],
    "P_group": ["anchor", "strategy", "horizon"],
    "y_true": ["anchor", "horizon"],
}
ANCHOR_KEYS = ["instrument", "session_date", "decision_time", "fold"]
SORT = ["fold", "session_date", "decision_time", "instrument"]
EPS = 1e-7


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read_oof(root, manifest_path):
    """Read only the five approved OOF inputs, checking against the committed manifest."""
    raw = manifest_path.read_bytes()
    git_blob = hashlib.sha1(b"blob " + str(len(raw)).encode() + b"\0" + raw).hexdigest()
    require(git_blob == MANIFEST_BLOB, "A04 manifest differs from committed base")
    m = json.loads(raw)
    axes = m["axis_identities"]
    require(m["schema_version"] == 1 and m["feature_contract"] == "F0-historical"
            and m["b0_historical_availability"] == "NOT_EVALUATED"
            and m["test_june_accessed"] is False
            and m["joint_eligibility"]["require_all_horizons"] is True
            and m["partition_anchors"][PARTITION] == N, "Unexpected A04 contract")
    require(axes["architecture"] == list(ARCHITECTURES)
            and axes["strategy"] == ["independent", "mtl"]
            and axes["horizon"] == list(HORIZONS) and axes["seed"] == list(SEEDS),
            "Unexpected neural axis identities")
    require(m["anchor_keys"] == ANCHOR_KEYS and m["anchor_sort"] == SORT,
            "Unexpected anchor contract")
    require(m["aggregation"]["seed_weights"] == [0.5, 0.5]
            and m["aggregation"]["architecture_weights"] == [0.25] * 4,
            "Unexpected averaging protocol")
    arrays = {}
    hashes = {}
    for name, shape in SHAPES.items():
        relative = f"{PARTITION}/{name}.npy"
        path = root / relative
        hashes[relative] = sha256(path)
        require(hashes[relative] == m["output_sha256"][relative], f"Hash mismatch: {relative}")
        arr = np.load(path, allow_pickle=False)
        dtype = "uint8" if name == "y_true" else "float64"
        require(m["array_axes"][name] == AXES[name]
                and m["dimensions"][PARTITION][name] == {"shape": list(shape), "dtype": dtype}
                and arr.shape == shape and str(arr.dtype) == dtype, f"Array contract: {name}")
        arrays[name] = arr
    relative = f"{PARTITION}/anchors.parquet"
    hashes[relative] = sha256(root / relative)
    require(hashes[relative] == m["output_sha256"][relative], "Anchor hash mismatch")
    anchors = pd.read_parquet(root / relative)
    validate_arrays(anchors, arrays, N)
    require(anchors.fold.value_counts().to_dict() ==
            {"fold01": 7858, "fold02": 10091, "fold03": 9029}, "Unexpected OOF fold counts")
    return anchors, arrays, hashes, sha256(manifest_path)


def validate_arrays(anchors, arrays, count):
    require(len(anchors) == count and not anchors[ANCHOR_KEYS].isna().any().any()
            and not anchors.duplicated(ANCHOR_KEYS).any(), "Invalid anchor identities")
    require(np.array_equal(anchors.anchor_index, np.arange(count))
            and np.array_equal(anchors.global_anchor_index, np.arange(count)),
            "Invalid anchor order")
    require(anchors.reset_index(drop=True).equals(
        anchors.sort_values(SORT).reset_index(drop=True)), "Noncanonical anchor sort")
    date = anchors.session_date.astype(str)
    require(date.between("2026-02-01", "2026-04-30").all()
            and date.str.slice(0, 7).map({"2026-02": "fold01", "2026-03": "fold02",
                                         "2026-04": "fold03"}).eq(anchors.fold).all(),
            "Not February-April OOF")
    require(str(anchors.decision_time.dt.tz) == "UTC"
            and anchors.decision_time.dt.tz_convert("America/Sao_Paulo")
            .dt.strftime("%Y-%m-%d").eq(date).all(), "Session/timestamp mismatch")
    for name, shape in SHAPES.items():
        p = arrays[name]
        require(p.shape == (count, *shape[1:]) and np.isfinite(p).all()
                and ((p >= 0) & (p <= 1)).all(), f"Invalid array: {name}")
    require(np.isin(arrays["y_true"], [0, 1]).all(), "Invalid binary labels")
    require(np.array_equal(arrays["P"].mean(axis=4), arrays["P_avg"])
            and np.array_equal(arrays["P_avg"].mean(axis=1), arrays["P_group"]),
            "A04 aggregation mismatch")


def correlation(a, b):
    if len(a) < 2 or np.ptp(a) == 0 or np.ptp(b) == 0:
        return None
    return float(np.corrcoef(a, b)[0, 1])


def advantage(y, il, mtl):
    """Raw Brier difference, positive when IL is better; no clipping."""
    y = np.asarray(y, dtype=float)
    d = il - mtl
    delta = (y - mtl) ** 2 - (y - il) ** 2
    np.testing.assert_allclose(delta, 2 * d * (y - (il + mtl) / 2),
                               rtol=0, atol=1e-15)
    return d, delta


def summary(delta, d):
    return {
        "n": len(delta), "delta_mean": float(delta.mean()),
        "delta_sd": float(delta.std(ddof=0)), "delta_median": float(np.median(delta)),
        "delta_q05": float(np.quantile(delta, .05)),
        "delta_q95": float(np.quantile(delta, .95)),
        "positive": float((delta > 0).mean()), "negative": float((delta < 0).mean()),
        "zero": float((delta == 0).mean()), "d_mean": float(d.mean()),
        "mean_abs_probability_disagreement": float(np.abs(d).mean()),
    }


def scores(y, p):
    return {
        "mcc": float(matthews_corrcoef(y, p >= .5)),
        "brier": float(np.mean((y - p) ** 2)),
        "log_loss": float(log_loss(y, np.clip(p, EPS, 1 - EPS), labels=[0, 1])),
        "roc_auc": float(roc_auc_score(y, p)) if len(np.unique(y)) == 2 else None,
        "average_precision": float(average_precision_score(y, p))
        if len(np.unique(y)) == 2 else None,
    }


def pair_metrics(y, il, mtl):
    d, delta = advantage(y, il, mtl)
    a, b = (il >= .5) == y, (mtl >= .5) == y
    return {
        **{f"il_{k}": v for k, v in scores(y, il).items()},
        **{f"mtl_{k}": v for k, v in scores(y, mtl).items()},
        "probability_correlation": correlation(il, mtl),
        "residual_correlation": correlation(y - il, y - mtl),
        "classification_disagreement": float(((il >= .5) != (mtl >= .5)).mean()),
        "both_correct": float((a & b).mean()), "il_only_correct": float((a & ~b).mean()),
        "mtl_only_correct": float((~a & b).mean()), "double_fault": float((~a & ~b).mean()),
        **summary(delta, d),
    }


def grouped_advantage(y, il, mtl, sessions):
    d, delta = advantage(y, il, mtl)
    rows = []
    for session in sorted(np.unique(sessions)):
        mask = sessions == session
        rows.append({"session_date": session, **summary(delta[mask], d[mask])})
    return pd.DataFrame(rows)


def oracle(y, il, mtl, sessions):
    """Choose with retrospective squared errors. Ties deterministically select IL."""
    il_loss, mtl_loss = (y - il) ** 2, (y - mtl) ** 2
    fixed = "il" if il_loss.mean() <= mtl_loss.mean() else "mtl"
    selected = np.empty_like(il)
    for session in np.unique(sessions):
        mask = sessions == session
        selected[mask] = il[mask] if il_loss[mask].mean() <= mtl_loss[mask].mean() else mtl[mask]
    methods = {
        "il": il, "mtl": mtl, "uniform": (il + mtl) / 2,
        "best_fixed": il if fixed == "il" else mtl,
        "session_oracle": selected, "observation_oracle": np.where(il_loss <= mtl_loss, il, mtl),
    }
    losses = {name: (y - p) ** 2 for name, p in methods.items()}
    rows = []
    for name, p in methods.items():
        loss = losses[name]
        rows.append({
            "method": name, "selected_fixed": fixed, "n": len(y),
            "sessions": len(np.unique(sessions)), **scores(y, p),
            "brier_equal_session": float(np.mean([
                loss[sessions == session].mean() for session in np.unique(sessions)
            ])),
            "gain_over_best_fixed": float((losses["best_fixed"] - loss).mean()),
            "gain_over_uniform": float((losses["uniform"] - loss).mean()),
        })
    return rows


def analyze(anchors, arrays):
    sessions = anchors.session_date.astype(str).to_numpy()
    y = arrays["y_true"].astype(float)
    comparisons, session_rows, months, dependence, oracles = [], [], [], [], []
    modes = [("seed_average", arrays["P_avg"], arrays["P_group"])]
    modes += [
        (str(seed), arrays["P"][..., i], arrays["P"][..., i].mean(axis=1))
        for i, seed in enumerate(SEEDS)
    ]
    for seed, archs, groups in modes:
        pairs = [(name, archs[:, i, :, :]) for i, name in enumerate(ARCHITECTURES)]
        pairs.append(("group", groups))
        for arch, p in pairs:
            delta_matrix, session_means = [], []
            for h, horizon in enumerate(HORIZONS):
                il, mtl, truth = p[:, 0, h], p[:, 1, h], y[:, h]
                d, delta = advantage(truth, il, mtl)
                meta = {"seed": seed, "architecture": arch, "horizon": horizon}
                s = grouped_advantage(truth, il, mtl, sessions)
                equal = {f"equal_session_{col}": float(s[col].mean()) for col in
                         ("delta_mean", "positive", "negative", "zero")}
                comparisons.append({
                    **meta, **pair_metrics(truth, il, mtl), **equal, "sessions": len(s),
                    "session_delta_sd": float(s.delta_mean.std(ddof=0)),
                    "consecutive_session_delta_correlation": correlation(
                        s.delta_mean.to_numpy()[:-1], s.delta_mean.to_numpy()[1:]),
                })
                session_rows.extend(s.assign(**meta).to_dict("records"))
                for month in sorted({date[:7] for date in sessions}):
                    mask = np.char.startswith(sessions.astype(str), month)
                    sm = s.loc[s.session_date.str.startswith(month)]
                    months.append({**meta, "month": month, **summary(delta[mask], d[mask]),
                                   "sessions": len(sm),
                                   "equal_session_delta_mean": float(sm.delta_mean.mean()),
                                   "equal_session_positive": float(sm.positive.mean()),
                                   "equal_session_negative": float(sm.negative.mean()),
                                   "equal_session_zero": float(sm.zero.mean())})
                delta_matrix.append(delta)
                session_means.append(s.delta_mean.to_numpy())
                if arch == "group":
                    oracles.extend([{**meta, **row} for row in oracle(truth, il, mtl, sessions)])
            for i, h1 in enumerate(HORIZONS):
                for j in range(i + 1, len(HORIZONS)):
                    dependence.append({
                        "seed": seed, "architecture": arch, "horizon_1": h1,
                        "horizon_2": HORIZONS[j],
                        "observation_correlation": correlation(delta_matrix[i], delta_matrix[j]),
                        "session_mean_correlation": correlation(session_means[i], session_means[j]),
                        "n": len(y), "sessions": len(np.unique(sessions)),
                    })
    return tuple(pd.DataFrame(x) for x in
                 (comparisons, session_rows, months, dependence, oracles))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tensor-root", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    from ensemble_learning.complementarity_report import write_report

    anchors, arrays, hashes, manifest_hash = read_oof(args.tensor_root, args.manifest)
    write_report(args.output, anchors, arrays, analyze(anchors, arrays), hashes, manifest_hash)


if __name__ == "__main__":
    main()
