"""Chronological Ridge estimation of conditional Brier advantage."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from ensemble_learning.complementarity import (
    A04_MANIFEST_SHA256,
    PARTITION,
    validate_anchors,
)
from ensemble_learning.feature_contract import F0_SHA256
from ensemble_learning.predictive_tensor import (
    ARCHITECTURES,
    SCALES,
    SEEDS,
    STRATEGIES,
    check_file,
    read_json,
    require,
)
from ensemble_learning.structured_disagreement import extract_features, supervised_targets

BASE = "7dad705de0fc01c05ffcb81b3771b0047035bee7"
B02_MANIFEST_SHA256 = "808da1941637c17b4bf12c9ba24af29a7ce7b8c720cb60ca1c110d0a4cfc0643"
ALPHAS = (0.1, 1.0, 10.0, 100.0, 1000.0)
LAMBDAS = (0.0, 0.0001, 0.001, 0.01, 0.1)
RIDGE_VIEWS = ("LOCAL_RAW", "FULL_RAW", "FULL_STRUCTURED", "FULL_RAW_STRUCTURED")
SPECIALISTS = ("catboost", "lightgbm")


@dataclass(frozen=True)
class Split:
    train: np.ndarray
    evaluate: np.ndarray
    metadata: dict


@dataclass(frozen=True)
class Fit:
    model: object
    constant: float
    alpha: float | None
    aggregation_lambda: float
    rank: int
    effective_df: float
    tuning_seconds: float
    fit_seconds: float
    selection: list[dict]

    def predict(self, x):
        return np.full(len(x), self.constant) if self.model is None else self.model.predict(x)


def load_inputs(root: Path, manifest_path: Path, a04_partition: Path, a04_manifest_path: Path):
    check_file(manifest_path, B02_MANIFEST_SHA256)
    check_file(a04_manifest_path, A04_MANIFEST_SHA256)
    manifest = read_json(manifest_path)
    a04 = read_json(a04_manifest_path)
    require(
        manifest["schema_version"] == 1 and manifest["partition"] == PARTITION
        and manifest["a04_manifest_sha256"] == A04_MANIFEST_SHA256
        and manifest["snapshot_sha256"] == F0_SHA256 and manifest["feature_contract"] == "F0-historical"
        and manifest["axis_identities"] == {k: a04["axis_identities"][k] for k in
                                           ("architecture", "strategy", "horizon", "seed")}
        and manifest["variant_seeds"]["seed_mean"] == list(SEEDS)
        and manifest["target_contract"] == "b0_retrospective"
        and manifest["target_class_mapping"] == a04["target_class_mapping"]
        and manifest["b0_historical_availability"] == "NOT_EVALUATED"
        and all(manifest[k] is False for k in (
            "may_validation_loaded", "test_june_accessed", "legacy_loaded")),
        "B02 input contract mismatch",
    )
    n = manifest["anchor_count"]
    used_hashes = {}

    def load_array(spec, shape, dtype, axes=None):
        require(spec["shape"] == list(shape) and spec["dtype"] == dtype
                and (axes is None or spec["axes"] == axes), f"B02 schema mismatch: {spec['file']}")
        path = spec["file"]
        digest = manifest["private_output_sha256"][path]
        check_file(root / path, digest)
        a = np.load(root / path, allow_pickle=False)
        require(a.shape == shape and a.dtype == dtype and np.isfinite(a).all(),
                f"Invalid B02 array: {path}")
        used_hashes[path] = digest
        return a

    ident = manifest["anchor_mapping"]
    require(ident == {"file": "anchors.parquet", "index": "anchor_index",
                      "order": "identical to A04 OOF"}, "Unexpected anchor mapping")
    for name in ("anchors.parquet", "P.npy", "P_avg.npy", "P_group.npy", "y_true.npy"):
        require(manifest["source_sha256"][name] == a04["output_sha256"][f"{PARTITION}/{name}"],
                f"A04 provenance differs for {name}")
    anchor_hash = a04["output_sha256"][f"{PARTITION}/anchors.parquet"]
    require(anchor_hash == manifest["private_output_sha256"]["anchors.parquet"],
            "B02 and A04 anchor hashes differ")
    check_file(root / "anchors.parquet", anchor_hash)
    used_hashes["anchors.parquet"] = anchor_hash
    anchors = pd.read_parquet(root / "anchors.parquet")
    validate_anchors(anchors)
    require(len(anchors) == n, "Unexpected B02 anchor count")

    fields = manifest["features"]["seed_mean"]
    views = manifest["feature_views"]
    targets = manifest["targets"]["seed_mean"]
    raw = load_array(fields["FULL_RAW"], (n, 24), "float64")
    rebuilt = extract_features(raw.reshape(n, len(SCALES), len(ARCHITECTURES), len(STRATEGIES))
                               .transpose(0, 2, 3, 1))
    x = {}
    for representation in RIDGE_VIEWS:
        for horizon in SCALES:
            key = views[horizon][representation]
            names, values = rebuilt.matrix(representation, horizon)
            require(key == (f"LOCAL_RAW__{horizon}" if representation == "LOCAL_RAW"
                            else representation) and list(names) == fields[key]["columns"],
                    f"Feature order mismatch: {key}")
            if key not in x:
                x[key] = raw if key == "FULL_RAW" else load_array(fields[key], values.shape, "float64")
            require(np.array_equal(x[key], values), f"Feature reconstruction mismatch: {key}")
    group = load_array(manifest["group_probabilities"]["seed_mean"], (n, 2, 3), "float64",
                       ["anchor", "strategy", "horizon"])
    require(np.array_equal(group, rebuilt.group_probabilities), "Group probabilities differ")
    y = load_array(targets["y_true"], (n, 3), "uint8", ["anchor", "horizon"])
    reconstructed, _ = supervised_targets(group, y)
    delta = load_array(targets["delta"], (n, 3), "float64", ["anchor", "horizon"])
    d2 = load_array(targets["d_squared"], (n, 3), "float64", ["anchor", "horizon"])
    require(np.array_equal(delta, reconstructed["delta"])
            and np.array_equal(d2, reconstructed["d_squared"]), "B02 supervised target mismatch")

    # The archived original prediction files mix OOF and May. Read only A04's OOF copy.
    classical_path = a04_partition / "P_classical.npy"
    classical_hash = a04["output_sha256"][f"{PARTITION}/P_classical.npy"]
    check_file(classical_path, classical_hash)
    classical = np.load(classical_path, allow_pickle=False)
    model_ids = a04["axis_identities"]["model"]
    require(a04["array_axes"]["P_classical"] == ["anchor", "model", "horizon"]
            and all(model_ids.count(name) == 1 for name in SPECIALISTS)
            and classical.shape == (n, 9, 3) and classical.dtype == "float64"
            and np.isfinite(classical).all() and ((classical >= 0) & (classical <= 1)).all(),
            "Invalid A04 OOF classical predictions")
    specialist = {name: classical[:, model_ids.index(name), :] for name in SPECIALISTS}
    return anchors, x, views, group, y, delta, d2, specialist, {
        "b02_manifest_sha256": B02_MANIFEST_SHA256, "a04_manifest_sha256": A04_MANIFEST_SHA256,
        "b02_input_sha256": used_hashes, "a04_oof_classical_sha256": classical_hash,
        "a04_classical_source_sha256": {name: a04["sources"][name]["predictions_sha256"]
                                       for name in SPECIALISTS},
    }


def make_split(anchors, train_sessions, evaluate_sessions):
    train_dates, eval_dates = list(train_sessions), list(evaluate_sessions)
    require(bool(train_dates) and bool(eval_dates) and max(train_dates) < min(eval_dates),
            "Need nonempty chronological, disjoint trading sessions")
    train = np.flatnonzero(anchors.session_date.isin(train_dates))
    evaluate = np.flatnonzero(anchors.session_date.isin(eval_dates))
    require(set(anchors.session_date.iloc[train]) == set(train_dates)
            and set(anchors.session_date.iloc[evaluate]) == set(eval_dates),
            "Split contains unknown trading sessions")
    release = pd.Timestamp(f"{max(train_dates)} 18:02", tz="America/Sao_Paulo").tz_convert("UTC")
    cutoff = anchors.decision_time.iloc[evaluate].min()
    require(release < cutoff, "Training labels not eligible at the evaluation cutoff")
    return Split(train, evaluate, {
        "train_sessions": train_dates, "evaluation_sessions": eval_dates,
        "n_train": len(train), "n_evaluation": len(evaluate),
        "latest_assumed_label_release_utc": release.isoformat(), "cutoff_utc": cutoff.isoformat(),
    })


def temporal_splits(anchors):
    sessions = anchors.groupby("fold", sort=True).session_date.agg(lambda s: sorted(set(s)))
    require(tuple(sessions.index) == ("fold01", "fold02", "fold03"), "Unexpected OOF folds")
    history = list(sessions.iloc[0])
    for fold in ("fold02", "fold03"):
        outer = make_split(anchors, history, sessions[fold])
        inner = []
        warmup = len(history) // 2
        require(warmup > 0 and len(history) - warmup >= 3, "Insufficient inner trading sessions")
        for validation in np.array_split(history[warmup:], 3):
            inner.append(make_split(anchors, [t for t in history if t < validation[0]], validation))
        yield fold, outer, inner
        history = [*history, *sessions[fold]]


def aggregate(estimate, il, mtl, d_squared, aggregation_lambda):
    """Return probabilities, IL weights and strict clipping indicators."""
    a, il, mtl, d2 = (np.asarray(v, dtype=np.float64) for v in (estimate, il, mtl, d_squared))
    require(a.shape == il.shape == mtl.shape == d2.shape and np.isfinite(a).all(),
            "Invalid advantage estimates or shape")
    require(np.isfinite(aggregation_lambda) and aggregation_lambda >= 0, "Invalid lambda")
    require(np.isfinite(il).all() and np.isfinite(mtl).all() and ((il >= 0) & (il <= 1)).all()
            and ((mtl >= 0) & (mtl <= 1)).all() and np.array_equal(d2, np.square(il - mtl)),
            "Invalid group probabilities or squared differences")
    meaningful = il != mtl
    denominator = d2 + aggregation_lambda
    lower = meaningful & (a < -denominator)
    upper = meaningful & (a > denominator)
    interior = meaningful & ~lower & ~upper & (denominator > 0)
    w = np.full(a.shape, 0.5)
    w[lower], w[upper] = 0.0, 1.0
    w[interior] += 0.5 * (a[interior] / denominator[interior])
    return convex_probability(w, il, mtl), w, lower | upper


def convex_probability(w, il, mtl):
    require(np.isfinite(w).all() and ((w >= 0) & (w <= 1)).all(), "Invalid IL weights")
    return np.clip(w * il + (1 - w) * mtl, np.minimum(il, mtl), np.maximum(il, mtl))


def static_weight(y, il, mtl):
    d = il - mtl
    squared = np.sum(np.square(d))
    return float(np.clip(np.sum((y - mtl) * d) / squared, 0, 1)) if squared else 0.5


def advantage_scores(delta, estimate, reference):
    error = np.square(delta - estimate).mean()
    reference_error = np.square(delta - reference).mean()
    return {
        "delta_mse": float(error),
        "delta_mae": float(np.mean(np.abs(delta - estimate))),
        "delta_r2_vs_historical_mean": float(1 - error / reference_error)
        if reference_error else None,
        "delta_sign_accuracy": float(np.mean(np.sign(delta) == np.sign(estimate))),
    }


def _ridge(x, delta, alpha):
    return make_pipeline(StandardScaler(), Ridge(alpha=alpha, solver="svd")).fit(x, delta)


def fit_history(x, delta, y, il, mtl, d2, inner):
    """Select and refit using history only. Inner indices are local to that history."""
    started = perf_counter()
    require(len(inner) > 0 and all(
        len(t) and len(v) and 0 <= t.min() < len(y) and 0 <= v.min()
        and t.max() < v.min() and v.max() < len(y) for t, v in inner
    ), "Invalid or non-chronological inner history indices")
    candidates = ALPHAS if x is not None else (None,)
    rows, estimates = [], {}
    for alpha in candidates:
        inner_estimates = []
        for block, (train, val) in enumerate(inner, 1):
            if alpha is None:
                estimate = np.full(len(val), delta[train].mean())
            else:
                estimate = _ridge(x[train], delta[train], alpha).predict(x[val])
            inner_estimates.append(estimate)
            rows.append({"stage": "alpha_mse", "inner_block": block, "alpha": alpha,
                         "lambda": None, "score": float(np.mean(np.square(delta[val] - estimate))),
                         "n_validation": len(val)})
        estimates[alpha] = np.concatenate(inner_estimates)
    validation = np.concatenate([val for _, val in inner])
    mses = {a: float(np.mean(np.square(delta[validation] - p))) for a, p in estimates.items()}
    selected_alpha = min(candidates, key=mses.get)
    for alpha, mse in mses.items():
        rows.append({"stage": "alpha_mse", "inner_block": "pooled", "alpha": alpha,
                     "lambda": None, "score": mse, "n_validation": len(validation),
                     "selected": alpha == selected_alpha})
    losses = {}
    for penalty in LAMBDAS:
        p, _, _ = aggregate(estimates[selected_alpha], il[validation], mtl[validation],
                            d2[validation], penalty)
        errors = np.square(y[validation] - p)
        losses[penalty] = float(errors.mean())
        offset = 0
        for block, (_, val) in enumerate(inner, 1):
            rows.append({"stage": "lambda_brier", "inner_block": block, "alpha": selected_alpha,
                         "lambda": penalty, "score": float(errors[offset:offset + len(val)].mean()),
                         "n_validation": len(val)})
            offset += len(val)
    selected_lambda = min(LAMBDAS, key=losses.get)
    for penalty, loss in losses.items():
        rows.append({"stage": "lambda_brier", "inner_block": "pooled", "alpha": selected_alpha,
                     "lambda": penalty, "score": loss, "n_validation": len(validation),
                     "selected": penalty == selected_lambda})
    tuning_seconds = perf_counter() - started

    started = perf_counter()
    constant = float(delta.mean())
    model = _ridge(x, delta, selected_alpha) if x is not None else None
    fit_seconds = perf_counter() - started
    rank, effective_df = 0, 1.0
    if model is not None:
        scaled = model.named_steps["standardscaler"].transform(x)
        singular = np.linalg.svd(scaled, full_matrices=False, compute_uv=False)
        rank = int(np.count_nonzero(singular > singular[0] * max(x.shape) * np.finfo(float).eps))
        s2 = np.square(singular)
        effective_df += float(np.sum(s2 / (s2 + selected_alpha)))
    return Fit(model, constant, selected_alpha, selected_lambda, rank, effective_df,
               tuning_seconds, fit_seconds, rows)
