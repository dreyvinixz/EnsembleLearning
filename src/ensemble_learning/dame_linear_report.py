"""Execute and report the frozen March–April DAME-L evaluation."""

from __future__ import annotations

import argparse
import importlib.metadata
import json
import tempfile
from pathlib import Path
from time import perf_counter

import joblib
import matplotlib
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score

matplotlib.use("Agg")

import matplotlib.pyplot as plt

from ensemble_learning import dame_linear as dl
from ensemble_learning.complementarity import scores
from ensemble_learning.predictive_tensor import SCALES, require, sha256

METHODS = (
    "il_group", "mtl_group", "uniform", "best_fixed_history", "static_convex_history",
    "catboost", "lightgbm", "constant_delta", "ridge_local_raw", "ridge_full_raw",
    "ridge_full_structured", "dame_l",
)
FIT_VIEWS = dict(zip(METHODS[8:], dl.RIDGE_VIEWS, strict=True)) | {"constant_delta": None}
FOLD_NAMES = {"fold02": "March", "fold03": "April", "pooled": "March–April"}
METRICS = ("mcc", "brier", "log_loss", "accuracy", "macro_f1", "roc_auc", "average_precision",
           "delta_mse", "delta_mae", "delta_r2_vs_historical_mean", "delta_sign_accuracy")
COSTS = ("tuning_seconds", "fit_seconds", "inference_seconds")


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def strategy_arrays(anchors, x, views, group, y, delta, squared, specialist, checkpoint_dir):
    predictions, fits, trials, splits = [], [], [], []
    for fold, split, inner in dl.temporal_splits(anchors):
        tr, ev = split.train, split.evaluate
        local_inner = [(np.searchsorted(tr, i.train), np.searchsorted(tr, i.evaluate)) for i in inner]
        splits.append({"fold": fold, **split.metadata,
                       "inner": [i.metadata | {"block": j} for j, i in enumerate(inner, 1)]})
        ev_anchors = anchors.iloc[ev][
            ["anchor_index", "instrument", "session_date", "decision_time", "fold"]
        ].reset_index(drop=True)
        for h, scale in enumerate(SCALES):
            il, mtl = group[:, :, h].T
            y_train, delta_train = y[tr, h], delta[tr, h]
            a, b, d2 = il[ev], mtl[ev], squared[ev, h]
            prediction_inputs = ev_anchors.assign(
                horizon=scale, y_true=y[ev, h], delta=delta[ev, h],
                reference_delta=np.full(len(ev), delta_train.mean()), zero_disagreement=a == b,
            )
            base = {"fold": fold, "horizon": scale, "n_train": len(tr), "n_evaluation": len(ev)}
            for method in METHODS:
                fit_record = base | {"method": method, **dict.fromkeys(COSTS)}
                advantage = weight = clipped = None
                if method in FIT_VIEWS:
                    view = FIT_VIEWS[method]
                    features = x[views[scale][view]] if view is not None else None
                    fitted = dl.fit_history(
                        features[tr] if features is not None else None, delta_train, y_train,
                        il[tr], mtl[tr], squared[tr, h], local_inner,
                    )
                    start = perf_counter()
                    advantage = fitted.predict(features[ev] if features is not None else a)
                    p, weight, clipped = dl.aggregate(advantage, a, b, d2, fitted.aggregation_lambda)
                    fit_record.update(
                        inference_seconds=perf_counter() - start, tuning_seconds=fitted.tuning_seconds,
                        fit_seconds=fitted.fit_seconds, alpha=fitted.alpha,
                        aggregation_lambda=fitted.aggregation_lambda, rank=fitted.rank,
                        effective_df=fitted.effective_df,
                        representation=view, features=features.shape[1] if features is not None else 0,
                    )
                    trials.extend(base | {"method": method} | row for row in fitted.selection)
                    filename = checkpoint_dir / f"{fold}__{scale}__{method}"
                    if fitted.model is not None:
                        joblib.dump(fitted.model, filename.with_suffix(".joblib"))
                    else:
                        write_json(filename.with_suffix(".json"), {
                            "delta_mean": fitted.constant, "aggregation_lambda": fitted.aggregation_lambda
                        })
                elif method in SPECIALIST_NAMES:
                    p = specialist[method][ev, h]
                else:
                    if method == "best_fixed_history":
                        start = perf_counter()
                        constant = float(delta_train.mean() >= 0)
                        fit_record["fit_seconds"] = perf_counter() - start
                    elif method == "static_convex_history":
                        start = perf_counter()
                        constant = dl.static_weight(y_train, il[tr], mtl[tr])
                        fit_record["fit_seconds"] = perf_counter() - start
                    else:
                        constant = {"il_group": 1.0, "mtl_group": 0.0, "uniform": 0.5}[method]
                    start = perf_counter()
                    weight = np.full(len(ev), constant)
                    p = dl.convex_probability(weight, a, b)
                    fit_record["inference_seconds"] = perf_counter() - start
                    fit_record["constant_weight"] = constant
                require(np.isfinite(p).all() and ((p >= 0) & (p <= 1)).all(),
                        f"Invalid probabilities from {method}")
                predictions.append(prediction_inputs.assign(
                    method=method, p_up=p,
                    estimated_advantage=np.nan if advantage is None else advantage,
                    il_weight=np.nan if weight is None else weight,
                    clipped=pd.array([pd.NA] * len(ev) if clipped is None else clipped,
                                     dtype="boolean"),
                ))
                fits.append(fit_record)
    panel = pd.concat(predictions, ignore_index=True)
    keys = ["anchor_index", "fold", "horizon"]
    reference = panel.loc[panel.method.eq("uniform"), keys + ["y_true"]].reset_index(drop=True)
    # Compare in output block order, preserving the exact anchor and target pairing.
    for method in METHODS:
        pd.testing.assert_frame_equal(
            panel.loc[panel.method.eq(method), keys + ["y_true"]].reset_index(drop=True), reference
        )
    require(not panel.duplicated(keys + ["method"]).any(), "Duplicate evaluation prediction keys")
    return panel, fits, trials, splits


SPECIALIST_NAMES = set(dl.SPECIALISTS)


def summarize(panel):
    periods = list(panel.groupby("fold", sort=True)) + [("pooled", panel)]
    rows, weights = [], []
    for period, frame in periods:
        for (method, horizon), group in frame.groupby(["method", "horizon"], sort=True):
            y, p = group.y_true.to_numpy(), group.p_up.to_numpy()
            row = {"period": period, "method": method, "horizon": horizon, "n": len(group)}
            rows.append(row | scores(y, p) | {
                "accuracy": float(accuracy_score(y, p >= 0.5)),
                "macro_f1": float(f1_score(y, p >= 0.5, labels=[0, 1], average="macro",
                                          zero_division=0)),
            } | (dl.advantage_scores(group.delta.to_numpy(),
                                     group.estimated_advantage.to_numpy(dtype=float),
                                     group.reference_delta.to_numpy())
                 if group.estimated_advantage.notna().all() else {}))
            if group.il_weight.notna().all():
                w = group.il_weight.to_numpy(dtype=float)
                weights.append(row | {
                    "mean": float(w.mean()), "sd": float(w.std()), "min": float(w.min()),
                    "max": float(w.max()), "p05": float(np.quantile(w, 0.05)),
                    "p50": float(np.median(w)), "p95": float(np.quantile(w, 0.95)),
                    "weight_zero_rate": float(np.mean(w == 0)),
                    "weight_one_rate": float(np.mean(w == 1)),
                    "strict_clip_rate": float(group.clipped.astype(bool).mean())
                    if group.clipped.notna().all() else None,
                    "zero_disagreement_rate": float(group.zero_disagreement.mean()),
                })
        for method in METHODS:
            parts = [row for row in rows if row["period"] == period and row["method"] == method
                     and row["horizon"] in SCALES]
            require(len(parts) == len(SCALES), "Missing horizon in macro summary")
            rows.append({"period": period, "method": method, "horizon": "macro", "n": parts[0]["n"],
                         **{m: float(np.mean([r[m] for r in parts]))
                            if all(r.get(m) is not None for r in parts) else None for m in METRICS}})
            parts = [row for row in weights if row["period"] == period and row["method"] == method
                     and row["horizon"] in SCALES]
            if parts:
                weights.append({"period": period, "method": method, "horizon": "macro",
                                "n": parts[0]["n"], **{
                                    k: float(np.mean([r[k] for r in parts]))
                                    if all(r[k] is not None for r in parts) else None
                                    for k in parts[0] if k not in ("period", "method", "horizon", "n")
                                }})
    return rows, weights


def save_plot(fig, output, name):
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(output / f"{name}.{ext}", dpi=180)
    plt.close(fig)


def figures(panel, comparison, output):
    labels = {
        "il_group": "IL", "mtl_group": "MTL", "uniform": "Uniform",
        "best_fixed_history": "Best fixed", "static_convex_history": "Static convex",
        "catboost": "CatBoost", "lightgbm": "LightGBM", "constant_delta": "Constant Δ",
        "ridge_local_raw": "Ridge local raw", "ridge_full_raw": "Ridge full raw",
        "ridge_full_structured": "Ridge full structured", "dame_l": "DAME-L (primary)",
    }
    macros = comparison.loc[comparison.horizon.eq("macro")]
    fig, axes = plt.subplots(1, 2, figsize=(10.8, 5.1), sharey=True)
    for axis, metric, title in zip(axes, ("brier", "mcc"),
                                   ("Brier gain vs uniform", "MCC change vs uniform"), strict=True):
        for offset, period, marker in zip((-0.2, 0, 0.2), FOLD_NAMES, ("o", "^", "s"), strict=True):
            values = macros.loc[macros.period.eq(period)].set_index("method")[metric]
            difference = values.loc[list(METHODS)] - values["uniform"]
            axis.scatter(-difference if metric == "brier" else difference,
                         np.arange(len(METHODS)) + offset, marker=marker, label=FOLD_NAMES[period])
        axis.axvline(0, color="#64748b", lw=0.8)
        axis.set(title=title, xlabel="Score difference (positive favors method)",
                 yticks=range(len(METHODS)), yticklabels=[labels[m] for m in METHODS])
        axis.grid(axis="x", alpha=0.2)
    axes[0].invert_yaxis()
    axes[1].legend(loc="best")
    fig.suptitle("OOF evaluation · unweighted horizon macro-averages · 10,091 March / 9,029 April")
    save_plot(fig, output, "performance")
    primary = panel.loc[panel.method.eq("dame_l")]
    fig, axes = plt.subplots(2, 3, figsize=(11.4, 6.1), sharex=True, sharey=True)
    for i, fold in enumerate(("fold02", "fold03")):
        for j, horizon in enumerate(SCALES):
            group = primary.loc[primary.fold.eq(fold) & primary.horizon.eq(horizon)]
            w = group.il_weight.to_numpy(dtype=float)
            axes[i, j].hist(w, bins=np.linspace(0, 1, 21),
                            weights=np.full(len(w), 100 / len(w)), color="#176c8c")
            axes[i, j].set_title(f"{FOLD_NAMES[fold]} · {horizon} · n={len(w):,}")
            if i == 1:
                axes[i, j].set_xlabel("IL weight")
            if j == 0:
                axes[i, j].set_ylabel("Anchors per bin (%)")
    fig.suptitle("DAME-L · clipped IL weight distributions")
    save_plot(fig, output, "weight_distribution")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("b02-root", "b02-manifest", "a04-oof", "a04-manifest", "private-output", "report-output"):
        parser.add_argument(f"--{arg}", type=Path, required=True)
    parser.add_argument("--protocol", type=Path, default=Path("reports/dame-b03-linear/PROTOCOL.md"))
    args = parser.parse_args()
    protocol_sha = sha256(args.protocol)
    require(not args.private_output.exists(), f"Private artifact already exists: {args.private_output}")
    *inputs, provenance = dl.load_inputs(args.b02_root, args.b02_manifest, args.a04_oof,
                                        args.a04_manifest)
    args.private_output.parent.mkdir(parents=True, exist_ok=True)
    args.report_output.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.private_output.parent, prefix=".dame-l-") as temporary:
        staging = Path(temporary) / "artifact"
        staging.mkdir(mode=0o700)
        checkpoints = staging / "checkpoints"
        checkpoints.mkdir()
        panel, fits, selection, splits = strategy_arrays(*inputs, checkpoints)
        panel.to_parquet(staging / "predictions.parquet", index=False)
        pd.testing.assert_frame_equal(pd.read_parquet(staging / "predictions.parquet"), panel)
        private_hashes = {str(p.relative_to(staging)): sha256(p)
                          for p in sorted(staging.rglob("*")) if p.is_file()}
        staging.rename(args.private_output)
    metrics, weights = summarize(panel)
    report_tables = {
        "comparison.csv": metrics, "hyperparameter_selection.csv": selection,
        "weights.csv": weights, "fits.csv": fits,
    }
    for name, values in report_tables.items():
        pd.DataFrame(values).to_csv(args.report_output / name, index=False)
    write_json(args.report_output / "metrics.json", {
        "results": metrics, "weight_distributions": weights, "fits": fits,
    })
    figures(panel, pd.DataFrame(metrics), args.report_output)
    filenames = [*report_tables, "metrics.json", "performance.png", "performance.pdf",
                 "weight_distribution.png", "weight_distribution.pdf"]
    write_json(args.report_output / "manifest.json", {
        "base_commit": dl.BASE,
        "protocol_sha256": protocol_sha,
        **provenance,
        "implementation_sha256": sha256(Path(dl.__file__)),
        "report_sha256": sha256(Path(__file__)),
        "private_output_sha256": private_hashes,
        "output_sha256": {name: sha256(args.report_output / name) for name in filenames},
        "primary_representation": "FULL_RAW_STRUCTURED", "seed_variant": "seed_mean",
        "inner_scores": {"alpha": "pooled delta MSE", "lambda": "pooled Brier loss"},
        "alphas": dl.ALPHAS, "aggregation_lambdas": dl.LAMBDAS, "splits": splits,
        "sign_ties": "Zero is its own class, exact match required",
        "b0_historical_availability": "NOT_EVALUATED",
        "may_validation_loaded": False, "test_june_accessed": False, "legacy_loaded": False,
        "specialists_retrained": False,
        "versions": {package: importlib.metadata.version(package) for package in
                     ("numpy", "pandas", "scikit-learn", "joblib", "pyarrow", "matplotlib")},
    })
    print(f"Evaluation predictions and fitted models: {args.private_output}")


if __name__ == "__main__":
    main()
