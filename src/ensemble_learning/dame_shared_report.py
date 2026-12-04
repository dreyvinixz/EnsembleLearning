"""Execute the frozen B04 experiment against archived B03 evaluation predictions."""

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
from ensemble_learning import dame_shared as ds
from ensemble_learning.complementarity import scores
from ensemble_learning.predictive_tensor import SCALES, check_file, read_json, require, sha256

BASE = "cc3a01f581000a5fe07663685c680835158b226f"
B03_SHA256 = "4cdcdb32363e6496e259477bda4e72142a12c564b990f9e248e52aaa2ead82e2"
ARCHIVED_METHODS = ("il_group", "mtl_group", "uniform", "constant_delta", "dame_l",
                    "catboost", "lightgbm")
NEW_METHODS = {
    "fully_shared": ("FULL_RAW_STRUCTURED", True),
    "dame_s_full_raw": ("FULL_RAW", False),
    "dame_s_full_raw_structured": ("FULL_RAW_STRUCTURED", False),
}
METHODS = ARCHIVED_METHODS + tuple(NEW_METHODS)
KEYS = ["anchor_index", "instrument", "session_date", "decision_time", "fold", "horizon", "y_true"]
PERIODS = {"fold02": "March", "fold03": "April", "pooled": "March–April"}
METRICS = ("mcc", "brier", "log_loss", "accuracy", "macro_f1", "roc_auc", "average_precision",
           "delta_mse", "delta_mae", "delta_r2_vs_historical_mean", "delta_sign_accuracy")


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def fixed_schedule(anchors, manifest):
    plans = list(dl.temporal_splits(anchors))
    declarations = [
        {"fold": fold, **outer.metadata,
         "inner": [split.metadata | {"block": i} for i, split in enumerate(inner, 1)]}
        for fold, outer, inner in plans
    ]
    require(declarations == manifest["splits"], "B04 temporal splits differ from archived B03")
    return plans


def block_metadata(anchors, y, delta, fold, outer, h):
    ev = outer.evaluate
    require(anchors.fold.iloc[ev].eq(fold).all(), "Unexpected evaluation fold")
    return anchors.iloc[ev][KEYS[:5]].reset_index(drop=True).assign(
        horizon=SCALES[h], y_true=y[ev, h], delta=delta[ev, h],
        reference_delta=np.full(len(ev), delta[outer.train, h].mean()),
    )


def archived_panel(path, digest, anchors, group, y, delta, specialist, plans):
    check_file(path, digest)
    panel = pd.read_parquet(path).loc[lambda x: x.method.isin(ARCHIVED_METHODS)].reset_index(drop=True)
    expected = pd.concat([block_metadata(anchors, y, delta, fold, outer, h)
                          for fold, outer, _ in plans for h in range(len(SCALES))], ignore_index=True)
    require(len(expected) == 19_120 * len(SCALES)
            and len(panel) == len(expected) * len(ARCHIVED_METHODS)
            and not panel.duplicated(["anchor_index", "horizon", "method"]).any(),
            "Archived B03 prediction population mismatch")
    for method in ARCHIVED_METHODS:
        rows = panel.loc[panel.method.eq(method)].reset_index(drop=True)
        pd.testing.assert_frame_equal(rows[expected.columns], expected)
        indices = rows.anchor_index.to_numpy()
        h = rows.horizon.map({s: i for i, s in enumerate(SCALES)}).to_numpy()
        if method in specialist:
            reference = specialist[method][indices, h]
        else:
            il, mtl = group[indices, :, h].T
            reference = dl.convex_probability(rows.il_weight.to_numpy(), il, mtl)
        require(np.array_equal(rows.p_up, reference), f"B03 prediction values differ: {method}")
    return panel


def new_predictions(anchors, x, group, y, delta, squared, plans, checkpoint_dir):
    predictions, trials, fits, costs = [], [], [], []
    for fold, outer, inner in plans:
        tr, ev = outer.train, outer.evaluate
        local_inner = [(np.searchsorted(tr, s.train), np.searchsorted(tr, s.evaluate)) for s in inner]
        for method, (representation, shared_only) in NEW_METHODS.items():
            features = x[representation]
            model, alpha, lambdas, selections, seconds = ds.choose_penalties(
                features[tr], delta[tr], y[tr], group[tr], squared[tr], local_inner,
                shared_only=shared_only,
            )
            shared, specific = alpha
            base = {"fold": fold, "method": method, "representation": representation,
                    "alpha_shared": shared, "alpha_specific": specific if not shared_only else None,
                    "shared_only": shared_only, "features": features.shape[1], "rank": model.rank,
                    "joint_effective_df": model.effective_df, "n_train": len(tr), "n_evaluation": len(ev),
                    "shared_norm": float(np.linalg.norm(model.shared))}
            trials.extend({"fold": fold, "method": method, **row} for row in selections)
            started = perf_counter()
            estimate = model.predict(features[ev])
            prediction_time = perf_counter() - started
            aggregation_times = []
            for h, (horizon, penalty) in enumerate(zip(SCALES, lambdas, strict=True)):
                a, b = group[ev, :, h].T
                started = perf_counter()
                p, weight, clipped = dl.aggregate(estimate[:, h], a, b, squared[ev, h], penalty)
                aggregation_times.append(perf_counter() - started)
                predictions.append(block_metadata(anchors, y, delta, fold, outer, h).assign(
                    zero_disagreement=a == b, method=method, p_up=p,
                    estimated_advantage=estimate[:, h], il_weight=weight,
                    clipped=pd.array(clipped, dtype="boolean"),
                ))
                fits.append(base | {"horizon": horizon, "aggregation_lambda": penalty,
                                    "specific_norm": float(np.linalg.norm(model.specific[h])),
                                    "aggregation_seconds": aggregation_times[-1],
                                    "effective_df_per_horizon": model.effective_df / len(SCALES)})
            costs.append({"period": fold, "method": method, "tuning_seconds": seconds[0],
                          "fit_seconds": seconds[1],
                          "inference_seconds": prediction_time + sum(aggregation_times),
                          "joint_prediction_seconds": prediction_time,
                          "joint_fit": True})
            joblib.dump(model, checkpoint_dir / f"{fold}__{method}.joblib")
    return pd.concat(predictions, ignore_index=True), trials, fits, costs


def add_feasibility(panel, group):
    h = panel.horizon.map({s: i for i, s in enumerate(SCALES)}).to_numpy()
    il, mtl = group[panel.anchor_index.to_numpy(), :, h].T
    lower, upper = ds.feasible_interval(il, mtl)
    estimate = panel.estimated_advantage.to_numpy(dtype=float)
    valid = np.isfinite(estimate)
    outside = pd.array((estimate < lower) | (estimate > upper), dtype="boolean")
    outside[~valid] = pd.NA
    return panel.assign(feasible_lower=lower, feasible_upper=upper, advantage_outside=outside)


def add_macros(rows, values):
    result = []
    grouped = {}
    for row in rows:
        grouped.setdefault((row["period"], row["method"]), []).append(row)
    for (period, method), items in grouped.items():
        require(sorted(r["horizon"] for r in items) == sorted(SCALES), "Incomplete macro inputs")
        result.append({"period": period, "method": method, "horizon": "macro", "n": items[0]["n"],
                       **{k: float(np.mean([r[k] for r in items]))
                          if all(r.get(k) is not None for r in items) else None for k in values}})
    return rows + result


def summarize(panel):
    rows, weights = [], []
    weight_metrics = ("mean_weight", "weight_sd", "weight_p05", "weight_p50", "weight_p95",
                      "weight_zero_rate", "weight_one_rate", "saturation_rate", "strict_clip_rate",
                      "outside_feasible_rate", "zero_disagreement_rate")
    periods = list(panel.groupby("fold", sort=True)) + [("pooled", panel)]
    for period, frame in periods:
        for (method, horizon), part in frame.groupby(["method", "horizon"], sort=True):
            y, p, estimate = part.y_true.to_numpy(), part.p_up.to_numpy(), part.estimated_advantage
            base = {"period": period, "method": method, "horizon": horizon, "n": len(part)}
            rows.append(base | scores(y, p) | {
                "accuracy": float(accuracy_score(y, p >= 0.5)),
                "macro_f1": float(f1_score(y, p >= 0.5, labels=[0, 1], average="macro",
                                          zero_division=0)),
            } | (dl.advantage_scores(part.delta.to_numpy(), estimate.to_numpy(dtype=float),
                                     part.reference_delta.to_numpy())
                 if estimate.notna().all() else {}))
            if part.il_weight.notna().all():
                w = part.il_weight.to_numpy(dtype=float)
                weights.append(base | {
                    "mean_weight": float(w.mean()), "weight_sd": float(w.std()),
                    "weight_p05": float(np.quantile(w, 0.05)), "weight_p50": float(np.median(w)),
                    "weight_p95": float(np.quantile(w, 0.95)),
                    "weight_zero_rate": float(np.mean(w == 0)), "weight_one_rate": float(np.mean(w == 1)),
                    "saturation_rate": float(np.mean((w == 0) | (w == 1))),
                    "strict_clip_rate": float(part.clipped.mean()) if part.clipped.notna().all() else None,
                    "outside_feasible_rate": float(part.advantage_outside.mean())
                    if part.advantage_outside.notna().all() else None,
                    "zero_disagreement_rate": float(part.zero_disagreement.mean()),
                })
    return add_macros(rows, METRICS), add_macros(weights, weight_metrics)


def paired_differences(metrics):
    index = {(r["period"], r["horizon"], r["method"]): r for r in metrics}
    rows = []
    for row in metrics:
        if row["method"] in NEW_METHODS:
            for baseline in ("dame_l", "constant_delta"):
                ref = index[row["period"], row["horizon"], baseline]
                rows.append({
                    "period": row["period"], "horizon": row["horizon"],
                    "method": row["method"], "reference": baseline,
                    "mse_gain": ref["delta_mse"] - row["delta_mse"],
                    "brier_gain": ref["brier"] - row["brier"],
                    "mcc_change": row["mcc"] - ref["mcc"],
                })
    return rows


def verify_published_metrics(rows, b03_report, manifest):
    path = b03_report / "metrics.json"
    check_file(path, manifest["output_sha256"]["metrics.json"])
    index = {(r["period"], r["horizon"], r["method"]): r for r in read_json(path)["results"]}
    for row in rows:
        if row["method"] in ARCHIVED_METHODS:
            expected = index[row["period"], row["horizon"], row["method"]]
            for key in METRICS:
                a, b = row.get(key), expected.get(key)
                require(a == b or (a is not None and b is not None and abs(a - b) <= 1e-14),
                        f"B03 metric changed: {row['method']} {key}")


def build_cost_table(costs, b03_report, manifest):
    path = b03_report / "fits.csv"
    check_file(path, manifest["output_sha256"]["fits.csv"])
    archived = pd.read_csv(path)
    for row in archived.loc[archived.method.isin(ARCHIVED_METHODS)].to_dict("records"):
        costs.append({"period": row["fold"], "horizon": row["horizon"], "method": row["method"],
                      "tuning_seconds": row["tuning_seconds"], "fit_seconds": row["fit_seconds"],
                      "inference_seconds": row["inference_seconds"], "joint_fit": False,
                      "source": "B03 archive"})
    frame = pd.DataFrame(costs)
    frame.loc[frame.joint_fit, "source"] = "B04 measured"
    values = ["tuning_seconds", "fit_seconds", "inference_seconds"]
    totals = frame.groupby(["period", "method"], sort=True)[values].sum(min_count=1).reset_index()
    totals["source"] = "fold_total"
    pooled = totals.groupby("method", sort=True)[values].sum(min_count=1).reset_index()
    pooled["period"] = "pooled"
    pooled["source"] = "two_fold_total"
    return pd.concat([frame, totals, pooled], ignore_index=True)


def save_plot(fig, output, name):
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    for ext in ("pdf", "png"):
        fig.savefig(output / f"{name}.{ext}", dpi=180)
    plt.close(fig)


def figures(metrics, weights, output):
    models = ["constant_delta", "dame_l", *NEW_METHODS]
    names = ["Constant Δ", "DAME-L", "Fully shared", "DAME-S raw", "DAME-S structured"]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
    for axis, key, title in zip(axes, ("delta_r2_vs_historical_mean", "brier"),
                               ("Delta R² vs historical mean", "Brier gain vs DAME-L"), strict=True):
        for period, offset, marker in zip(PERIODS, (-0.15, 0, 0.15), ("o", "^", "s"), strict=True):
            current = metrics.query("period == @period and horizon == 'macro'").set_index("method")
            values = current.loc[models, key]
            if key == "brier":
                values = current.loc["dame_l", key] - values
            axis.scatter(values, np.arange(len(models)) + offset, marker=marker, label=PERIODS[period])
        axis.axvline(0, color="#64748b", lw=0.8)
        axis.set(title=title, xlabel="Score", yticks=range(len(models)), yticklabels=names)
        axis.grid(axis="x", alpha=0.25)
    axes[0].invert_yaxis()
    axes[1].ticklabel_format(axis="x", style="sci", scilimits=(-4, -4), useMathText=True)
    fig.legend(*axes[1].get_legend_handles_labels(), loc="lower center", ncols=3, frameon=False)
    fig.suptitle("OOF macro scores · 10,091 March / 9,029 April anchors per horizon")
    save_plot(fig, output, "performance")
    shown = weights.query("period == 'pooled' and horizon != 'macro'").set_index(["method", "horizon"])
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
    for axis, metric, title in zip(axes, ("strict_clip_rate", "outside_feasible_rate"),
                                   ("Strict weight clipping", "Advantage outside feasible interval"),
                                   strict=True):
        for i, (h, marker) in enumerate(zip(SCALES, ("o", "^", "s"), strict=True)):
            axis.scatter([100 * shown.loc[m, h][metric] for m in models],
                         np.arange(len(models)) + (i - 1) * 0.15, marker=marker, label=h)
        axis.set(title=title, xlabel="March–April anchors (%)",
                 yticks=range(len(models)), yticklabels=names)
        axis.set_xlim((-3, 103) if metric == "strict_clip_rate" else (-1, 30))
        axis.grid(axis="x", alpha=0.25)
    axes[0].invert_yaxis()
    fig.legend(*axes[1].get_legend_handles_labels(), loc="lower center", ncols=3, frameon=False)
    fig.suptitle("Weight and advantage diagnostics · 19,120 anchors per horizon")
    save_plot(fig, output, "weight_diagnostics")


def coefficient_summaries(fits):
    metrics = ("shared_norm", "specific_norm", "rank", "joint_effective_df",
               "effective_df_per_horizon", "aggregation_seconds")
    result = []
    for scope in PERIODS:
        scoped = [f for f in fits if scope == "pooled" or f["fold"] == scope]
        for method in NEW_METHODS:
            for horizon in (*SCALES, "macro"):
                rows = [f for f in scoped if f["method"] == method
                        and (horizon == "macro" or f["horizon"] == horizon)]
                result.append({"period": scope, "method": method, "horizon": horizon,
                               **{k: float(np.mean([r[k] for r in rows])) for k in metrics}})
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("b02-root", "b02-manifest", "a04-oof", "a04-manifest", "b03-root", "b03-report",
                "private-output", "report-output"):
        parser.add_argument(f"--{arg}", type=Path, required=True)
    parser.add_argument("--protocol", type=Path, default=Path("reports/dame-b04-shared/PROTOCOL.md"))
    args = parser.parse_args()
    protocol_hash = sha256(args.protocol)
    require(not args.private_output.exists(), f"Private artifact already exists: {args.private_output}")
    b03_manifest = args.b03_report / "manifest.json"
    check_file(b03_manifest, B03_SHA256)
    archive = read_json(b03_manifest)
    anchors, x, _, group, y, delta, squared, specialist, provenance = dl.load_inputs(
        args.b02_root, args.b02_manifest, args.a04_oof, args.a04_manifest
    )
    require(all(archive[k] == v for k, v in provenance.items()), "B03 input provenance differs")
    plans = fixed_schedule(anchors, archive)
    baseline = archived_panel(args.b03_root / "predictions.parquet",
                              archive["private_output_sha256"]["predictions.parquet"], anchors,
                              group, y, delta, specialist, plans)
    args.private_output.parent.mkdir(parents=True, exist_ok=True)
    args.report_output.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".dame-shared-", dir=args.private_output.parent) as temp:
        staging = Path(temp) / "artifact"
        staging.mkdir(mode=0o700)
        checkpoints = staging / "checkpoints"
        checkpoints.mkdir()
        new, trials, fits, costs = new_predictions(
            anchors, x, group, y, delta, squared, plans, checkpoints
        )
        keys = baseline.loc[baseline.method.eq("uniform"), KEYS].reset_index(drop=True)
        for method in NEW_METHODS:
            pd.testing.assert_frame_equal(new.loc[new.method.eq(method), KEYS].reset_index(drop=True),
                                          keys)
        panel = add_feasibility(pd.concat([baseline, new], ignore_index=True), group)
        require(len(panel) == 19_120 * len(SCALES) * len(METHODS), "Incomplete evaluation population")
        panel.to_parquet(staging / "predictions.parquet", index=False)
        pd.testing.assert_frame_equal(pd.read_parquet(staging / "predictions.parquet"), panel)
        private_hashes = {str(p.relative_to(staging)): sha256(p)
                          for p in sorted(staging.rglob("*")) if p.is_file()}
        staging.rename(args.private_output)
    metrics, weights = summarize(panel)
    verify_published_metrics(metrics, args.b03_report, archive)
    differences = paired_differences(metrics)
    fit_summary = coefficient_summaries(fits)
    tables = {
        "comparison.csv": pd.DataFrame(metrics), "hyperparameter_selection.csv": pd.DataFrame(trials),
        "weight_diagnostics.csv": pd.DataFrame(weights), "fits.csv": pd.DataFrame(fits),
        "fit_summary.csv": pd.DataFrame(fit_summary), "paired_differences.csv": pd.DataFrame(differences),
        "costs.csv": build_cost_table(costs, args.b03_report, archive),
    }
    for name, frame in tables.items():
        frame.to_csv(args.report_output / name, index=False)
    write_json(args.report_output / "metrics.json", {
        "results": metrics, "weights": weights, "fits": fits, "fit_summary": fit_summary,
        "paired_differences": differences, "costs": json.loads(tables["costs.csv"].to_json(orient="records")),
    })
    figures(tables["comparison.csv"], tables["weight_diagnostics.csv"], args.report_output)
    filenames = [*tables, "metrics.json", "performance.pdf", "performance.png",
                 "weight_diagnostics.pdf", "weight_diagnostics.png"]
    write_json(args.report_output / "manifest.json", {
        "base_commit": BASE, "protocol_sha256": protocol_hash, **provenance,
        "b03_manifest_sha256": B03_SHA256,
        "b03_private_predictions_sha256": archive["private_output_sha256"]["predictions.parquet"],
        "b03_verified_reports": {k: archive["output_sha256"][k] for k in ("metrics.json", "fits.csv")},
        "implementation_sha256": sha256(Path(ds.__file__)),
        "report_sha256": sha256(Path(__file__)), "private_output_sha256": private_hashes,
        "output_sha256": {name: sha256(args.report_output / name) for name in filenames},
        "primary_representation": "FULL_RAW_STRUCTURED", "seed_variant": "seed_mean",
        "splits": archive["splits"], "shared_alphas": ds.SHARED_ALPHAS,
        "specific_alphas": ds.SPECIFIC_ALPHAS, "aggregation_lambdas": dl.LAMBDAS,
        "penalty_candidates": {"fully_shared": 3, "dame_s_full_raw": 9,
                               "dame_s_full_raw_structured": 9},
        "sign_ties": archive["sign_ties"], "b0_historical_availability": "NOT_EVALUATED",
        "may_validation_loaded": False, "test_june_accessed": False, "legacy_loaded": False,
        "specialists_retrained": False,
        "versions": {package: importlib.metadata.version(package) for package in
                     ("numpy", "pandas", "scikit-learn", "joblib", "pyarrow", "matplotlib")},
    })
    print(f"Evaluation predictions and fitted shared models: {args.private_output}")


if __name__ == "__main__":
    main()
