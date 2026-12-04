"""Run C01 on frozen corrected OOF experts and verified archived predictions."""

from __future__ import annotations

import argparse
import importlib.metadata
import json
import tempfile
from pathlib import Path
from time import perf_counter

import matplotlib
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, matthews_corrcoef

matplotlib.use("Agg")

import matplotlib.pyplot as plt

from ensemble_learning import static_aggregation as sa
from ensemble_learning.complementarity import A04_MANIFEST_SHA256, load_oof, scores
from ensemble_learning.dame_verification import B03_SHA256, B04_SHA256, temporal_audit
from ensemble_learning.predictive_tensor import SCALES, check_file, read_json, require, sha256

BASE = "fa077476a154414fe29852158e932b54a2befb21"
B05_SHA256 = "13b938854a7c7f1ce4728ecaec7839bdafe2a7816ab62f3b0fc5b49d2cbac3e9"
PERIODS = {"fold02": "March", "fold03": "April", "pooled": "March–April"}
ARCHIVES = {
    "B03": ("il_group", "mtl_group", "uniform", "static_convex_history",
            "constant_delta", "dame_l", "catboost", "lightgbm"),
    "B04": ("dame_s_full_raw_structured",),
}
NEURAL = tuple(f"expert__{expert}" for expert in sa.EXPERTS)
NEW = ("hard_vote", "soft_vote", "best_expert_history", "static_eight")
METHODS = tuple(ARCHIVES["B03"]) + tuple(ARCHIVES["B04"]) + NEURAL + NEW
KEYS = ["anchor_index", "instrument", "session_date", "decision_time", "fold", "horizon", "y_true"]
METRICS = ("mcc", "accuracy", "macro_f1", "brier", "log_loss", "roc_auc", "average_precision")


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def expected_panel(anchors, labels, schedule):
    blocks = []
    for fold in ("fold02", "fold03"):
        info = next(s for s in schedule if s["fold"] == fold)
        block = anchors.loc[anchors.session_date.isin(info["evaluation_sessions"]), KEYS[:5]]
        require(block.fold.eq(fold).all() and len(block) == info["n_evaluation"],
                "Unexpected evaluation fold")
        indices = block.anchor_index.to_numpy()
        for h, horizon in enumerate(SCALES):
            blocks.append(block.assign(horizon=horizon, y_true=labels[indices, h]))
    return pd.concat(blocks, ignore_index=True)


def load_archive(root, report, tag, manifest, expected, group):
    path = root / "predictions.parquet"
    check_file(path, manifest["private_output_sha256"][path.name])
    methods = ARCHIVES[tag]
    frame = pd.read_parquet(path, columns=KEYS + ["method", "p_up"])
    outputs = []
    for method in methods:
        selected = frame.loc[frame.method.eq(method)].reset_index(drop=True)
        pd.testing.assert_frame_equal(selected[KEYS], expected[KEYS], check_exact=True)
        require(np.isfinite(selected.p_up).all() and selected.p_up.between(0, 1).all(),
                f"Invalid archived probabilities: {method}")
        if method in ("il_group", "mtl_group", "uniform"):
            indices = selected.anchor_index.to_numpy()
            h = selected.horizon.map({scale: i for i, scale in enumerate(SCALES)}).to_numpy()
            paired = group[indices, :, h]
            target = paired.mean(axis=1) if method == "uniform" else paired[:, int(method == "mtl_group")]
            np.testing.assert_array_equal(selected.p_up, target)
        outputs.append(selected.assign(y_pred=(selected.p_up >= 0.5).astype("uint8"),
                                       positive_vote_fraction=np.nan))
    source = report / "metrics.json"
    check_file(source, manifest["output_sha256"][source.name])
    return outputs, read_json(source)


def evaluate_occurrence(train, y_train, evaluation):
    """Only training labels enter fits; evaluation expert scores are passed without labels."""
    fitted_times, inferred_times = {}, {}
    start = perf_counter()
    chosen, historical_losses = sa.best_expert(train, y_train)
    fitted_times["best_expert_history"] = perf_counter() - start
    start = perf_counter()
    fitted = sa.fit_static(train, y_train)
    fitted_times["static_eight"] = perf_counter() - start
    outputs = {}
    for name in NEW:
        start = perf_counter()
        if name == "hard_vote":
            p, classes = sa.hard_vote(evaluation)
        else:
            if name == "soft_vote":
                p = sa.soft_vote(evaluation)
            elif name == "best_expert_history":
                p = evaluation[:, chosen]
            else:
                p = sa.static_predict(evaluation, fitted.weights)
            classes = (p >= 0.5).astype("uint8")
        inferred_times[name] = perf_counter() - start
        outputs[name] = p, classes
    return outputs, chosen, historical_losses, fitted, fitted_times, inferred_times


def construct_new(anchors, arrays, schedule, expected):
    y = arrays["y_true"]
    group = arrays["P_group"]
    outputs, weights, solvers, costs, oracle_rows = [], [], [], [], []
    uniform_error = 0.0
    for spec in schedule:
        fold = spec["fold"]
        train = anchors.session_date.isin(spec["train_sessions"]).to_numpy()
        for h, horizon in enumerate(SCALES):
            features = arrays["P_avg"][:, :, :, h].reshape(len(y), len(sa.EXPERTS))
            keys = expected.loc[expected.fold.eq(fold) & expected.horizon.eq(horizon)].copy()
            indices = keys.anchor_index.to_numpy()
            evaluation = features[indices]
            p, chosen, losses, fitted, fit_times, infer_times = evaluate_occurrence(
                features[train], y[train, h], evaluation
            )
            base = {"period": fold, "horizon": horizon, "n_train": int(train.sum()),
                    "n_evaluation": len(indices)}
            soft_error = float(np.abs(p["soft_vote"][0] - group[indices, :, h].mean(axis=1)).max())
            require(soft_error <= 2e-15, "Eight-expert uniform differs from uniform IL/MTL")
            uniform_error = max(uniform_error, soft_error)
            for i, name in enumerate(NEURAL):
                score = evaluation[:, i]
                outputs.append(keys.assign(method=name, p_up=score,
                                           y_pred=(score >= 0.5).astype("uint8"),
                                           positive_vote_fraction=np.nan))
            for name, (score, predicted) in p.items():
                outputs.append(keys.assign(
                    method=name, p_up=score, y_pred=predicted,
                    positive_vote_fraction=score if name == "hard_vote" else np.nan,
                ))
                costs.append(base | {
                    "method": name, "fit_seconds": fit_times.get(name, 0.0),
                    "inference_seconds": infer_times[name], "tuning_seconds": None,
                    "scope": "one_horizon", "source": "C01 aggregator",
                })
            for i, expert in enumerate(sa.EXPERTS):
                weights.append(base | {
                    "expert": expert, "axis_index": i, "static_weight": float(fitted.weights[i]),
                    "historical_expert_brier": float(losses[i]),
                    "best_historical_expert": i == chosen, "uniform_weight": 1 / len(sa.EXPERTS),
                })
            solvers.append(base | {
                "success": True, "status": fitted.status, "message": fitted.message,
                "iterations": fitted.iterations, "historical_static_brier": fitted.brier,
                "historical_best_expert_brier": float(losses[chosen]),
                "historical_uniform_brier": float(np.mean(np.square(
                    features[train].mean(axis=1) - y[train, h]
                ))),
                "simplex_sum_abs_error": fitted.sum_error,
                "direct_brier_abs_error": fitted.objective_error, "optimality_gap": fitted.optimality_gap,
                "min_weight": float(fitted.weights.min()), "max_weight": float(fitted.weights.max()),
                "weight_hhi": fitted.concentration, "effective_experts": 1 / fitted.concentration,
                "weights_above_1e_8": int(np.count_nonzero(fitted.weights > 1e-8)),
                "selected_expert": sa.EXPERTS[chosen],
            })
            truth = y[indices, h]
            group_oracle, expert_oracle = sa.retrospective_projection(
                evaluation, group[indices, :, h], truth
            )
            squared_group = np.square(group_oracle - truth)
            squared_expert = np.square(expert_oracle - truth)
            oracle_rows.append({
                "period": fold, "horizon": horizon, "n": len(truth),
                "two_group_oracle_brier": float(squared_group.mean()),
                "eight_expert_oracle_brier": float(squared_expert.mean()),
                "additional_hindsight_gain": float((squared_group - squared_expert).mean()),
                "anchors_improved_share": float(np.mean(squared_group - squared_expert > sa.LOSS_TOL)),
            })
    return outputs, weights, solvers, costs, oracle_rows, uniform_error


def append_macros(rows, columns, group_key):
    result = list(rows)
    for keys, frame in pd.DataFrame(rows).groupby(list(group_key), sort=True):
        if not isinstance(keys, tuple):
            keys = (keys,)
        require(set(frame.horizon) == set(SCALES) and len(frame) == len(SCALES),
                f"Incomplete horizon metrics: {keys}")
        result.append(dict(zip(group_key, keys, strict=True)) | {
            "horizon": "macro", "n": int(frame.n.iloc[0]),
            **{name: float(frame[name].mean()) for name in columns},
        })
    return result


def metric_summary(panel):
    rows = []
    for period, data in [*panel.groupby("fold"), ("pooled", panel)]:
        for (method, horizon), frame in data.groupby(["method", "horizon"]):
            y, class_hat = frame.y_true.to_numpy(), frame.y_pred.to_numpy()
            row = scores(y, frame.p_up.to_numpy())
            # In hard voting the score is not the majority class at exactly four votes.
            row.update(mcc=float(matthews_corrcoef(y, class_hat)),
                       accuracy=float(accuracy_score(y, class_hat)),
                       macro_f1=float(f1_score(y, class_hat, labels=[0, 1], average="macro",
                                               zero_division=0)))
            rows.append({"period": period, "method": method, "horizon": horizon, "n": len(frame), **row})
    return append_macros(rows, METRICS, ("period", "method"))


def summarize_oracles(rows):
    frame = pd.DataFrame(rows)
    columns = ("two_group_oracle_brier", "eight_expert_oracle_brier", "additional_hindsight_gain",
               "anchors_improved_share")
    pooled = [{"period": "pooled", "horizon": h, "n": int(f.n.sum()),
               **{c: float(np.average(f[c], weights=f.n)) for c in columns}}
              for h, f in frame.groupby("horizon")]
    return append_macros(rows + pooled, columns, ("period",))


def verify_archived_scores(rows, archives):
    indexed = {(v["period"], v["method"], v["horizon"]): v
               for m in archives for v in m["results"]}
    error = 0.0
    for row in rows:
        method = row["method"]
        if any(method in names for names in ARCHIVES.values()):
            record = indexed[(row["period"], method, row["horizon"])]
            for name in METRICS:
                error = max(error, abs(row[name] - record[name]))
    require(error <= 1e-14, "An archived scoring result changed")
    return error


def cost_summary(current, b03_report, b04_report, b03, b04):
    path = b03_report / "fits.csv"
    check_file(path, b03["output_sha256"]["fits.csv"])
    data = pd.read_csv(path)
    for row in data.loc[data.method.isin(ARCHIVES["B03"])].to_dict("records"):
        current.append({"period": row["fold"], "horizon": row["horizon"], "method": row["method"],
                        "fit_seconds": row["fit_seconds"], "inference_seconds": row["inference_seconds"],
                        "tuning_seconds": row["tuning_seconds"], "scope": "one_horizon",
                        "source": "B03 archive"})
    path = b04_report / "costs.csv"
    check_file(path, b04["output_sha256"]["costs.csv"])
    data = pd.read_csv(path)
    for row in data.loc[data.method.isin(ARCHIVES["B04"]) & data.source.eq("B04 measured")].to_dict("records"):
        current.append({"period": row["period"], "horizon": "joint", "method": row["method"],
                        "fit_seconds": row["fit_seconds"], "inference_seconds": row["inference_seconds"],
                        "tuning_seconds": row["tuning_seconds"], "scope": "three_horizons_joint",
                        "source": "B04 archive"})
    for period in ("fold02", "fold03"):
        for horizon in SCALES:
            current.extend({"period": period, "horizon": horizon, "method": method,
                            "scope": "no_aggregation", "source": "frozen expert"}
                           for method in NEURAL)
    table = pd.DataFrame(current)
    columns = ["fit_seconds", "inference_seconds", "tuning_seconds"]
    totals = table.groupby(["period", "method"])[columns].sum(min_count=1).reset_index()
    totals["scope"] = "three_horizon_total"
    pooled = totals.groupby("method")[columns].sum(min_count=1).reset_index()
    pooled["period"], pooled["scope"] = "pooled", "two_fold_total"
    pooled_by_horizon = (
        table.loc[table.horizon.isin(SCALES)].groupby(["method", "horizon"])[columns]
        .sum(min_count=1).reset_index()
    )
    pooled_by_horizon["period"], pooled_by_horizon["scope"] = "pooled", "two_fold_horizon_total"
    macro = pooled.copy()
    macro[columns] /= len(SCALES)
    macro["horizon"], macro["scope"] = "macro", "two_fold_total_divided_by_three"

    path = b04_report / "fits.csv"
    check_file(path, b04["output_sha256"]["fits.csv"])
    measured = pd.read_csv(path)
    b04_horizons = measured.loc[measured.method.isin(ARCHIVES["B04"]),
                               ["fold", "horizon", "method", "aggregation_seconds"]].rename(
        columns={"fold": "period", "aggregation_seconds": "inference_seconds"}
    ).assign(scope="horizon_weighting_only_already_in_joint_total", source="B04 archive")
    return pd.concat([table, totals, pooled, pooled_by_horizon, macro, b04_horizons], ignore_index=True)


def save_plot(fig, output, name):
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    for ext in ("png", "pdf"):
        fig.savefig(output / f"{name}.{ext}", dpi=180)
    plt.close(fig)


def figures(rows, weights, output):
    comparisons = pd.DataFrame(rows).query("horizon == 'macro'")
    fig, axes = plt.subplots(1, 2, figsize=(11, 7.7), sharey=True)
    names = {m: m.replace("expert__", "").replace("__", " / ").replace("_", " ") for m in METHODS}
    for axis, metric, title in zip(axes, ("brier", "mcc"), ("Brier gain vs uniform", "MCC gain vs uniform"),
                                   strict=True):
        for offset, (period, label), marker in zip((-0.2, 0, 0.2), PERIODS.items(), ("o", "^", "s"),
                                                   strict=True):
            data = comparisons.loc[comparisons.period.eq(period)].set_index("method")[metric]
            difference = data.loc[list(METHODS)] - data["uniform"]
            axis.scatter(-difference if metric == "brier" else difference,
                         np.arange(len(METHODS)) + offset, marker=marker, s=23, label=label)
        axis.set(title=title, xlabel="Score difference (positive favors method)",
                 yticks=range(len(METHODS)), yticklabels=[names[m] for m in METHODS])
        axis.axvline(0, color="#64748b", lw=0.8)
        axis.grid(axis="x", alpha=0.22)
    axes[0].invert_yaxis()
    fig.legend(*axes[1].get_legend_handles_labels(), loc="lower center", ncols=3, frameon=False)
    fig.suptitle("OOF macro-averages · 10,091 March / 9,029 April anchors per horizon")
    save_plot(fig, output, "performance")

    frame = pd.DataFrame(weights)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.8), sharey=True, layout=None)
    for axis, period in zip(axes, ("fold02", "fold03"), strict=True):
        panel = frame.loc[frame.period.eq(period)].pivot(
            index="expert", columns="horizon", values="static_weight"
        ).loc[list(sa.EXPERTS), list(SCALES)]
        array = panel.to_numpy()
        panel_image = axis.imshow(array, cmap="Blues", vmin=0, vmax=1, aspect="auto")
        for i, j in np.ndindex(array.shape):
            axis.text(j, i, f"{100*array[i, j]:.1f}", ha="center", va="center",
                      color="white" if array[i, j] > 0.55 else "#172554")
        axis.set(title=PERIODS[period], xlabel="Horizon", xticks=range(3), xticklabels=SCALES,
                 yticks=range(8), yticklabels=[n.replace("__", " / ") for n in sa.EXPERTS])
        fig.colorbar(panel_image, ax=axis, label="Weight fraction")
    fig.suptitle("Fitted static simplex weights · cell values in percent")
    save_plot(fig, output, "expert_weight_distribution")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for argument in ("a04-oof", "a04-manifest", "b03-root", "b03-report", "b04-root", "b04-report",
                     "b05-verification", "private-output", "report-output"):
        parser.add_argument(f"--{argument}", required=True, type=Path)
    parser.add_argument("--protocol", type=Path,
                        default=Path("reports/dame-c01-static-aggregation/PROTOCOL.md"))
    args = parser.parse_args()
    require(not args.private_output.exists(), f"Private output exists: {args.private_output}")
    protocol_hash = sha256(args.protocol)
    check_file(args.b05_verification, B05_SHA256)
    verified = read_json(args.b05_verification)
    require(verified["status"] == "PASS" and all(x["status"] == "PASS" for x in verified["matrix"].values()),
            "B05 archive is not fully verified")
    manifests = []
    for tag, root, digest in (("B03", args.b03_report, B03_SHA256), ("B04", args.b04_report, B04_SHA256)):
        path = root / "manifest.json"
        check_file(path, digest)
        require(verified["evidence"]["archive_hashes"][tag]["manifest_sha256"] == digest,
                "B05 referred to a different archive")
        manifests.append(read_json(path))
    b03, b04 = manifests
    anchors, arrays, a04_hashes = load_oof(args.a04_oof, args.a04_manifest)
    schedule = b03["splits"]
    temporal = temporal_audit(anchors, [schedule, b04["splits"]])
    expected = expected_panel(anchors, arrays["y_true"], schedule)
    require(len(expected) == 19_120 * len(SCALES)
            and not expected.duplicated(["anchor_index", "horizon"]).any(), "Incorrect OOF evaluation keys")
    archive_l, metrics_l = load_archive(args.b03_root, args.b03_report, "B03", b03, expected, arrays["P_group"])
    archive_s, metrics_s = load_archive(args.b04_root, args.b04_report, "B04", b04, expected, arrays["P_group"])
    new, weights, solvers, costs, oracle_rows, uniform_error = construct_new(anchors, arrays, schedule, expected)
    panel = pd.concat([*archive_l, *archive_s, *new], ignore_index=True)
    require(len(panel) == len(expected) * len(METHODS)
            and not panel.duplicated(["anchor_index", "horizon", "method"]).any(),
            "Unexpected C01 population or duplicate predictions")
    for name in METHODS:
        observed = panel.loc[panel.method.eq(name), KEYS].reset_index(drop=True)
        pd.testing.assert_frame_equal(observed, expected, check_exact=True)
    hard = panel.loc[panel.method.eq("hard_vote")]
    hard_ties = [{"period": f, "horizon": h, "n": len(part),
                  "ties": int(part.positive_vote_fraction.eq(0.5).sum()),
                  "tie_rate": float(part.positive_vote_fraction.eq(0.5).mean())}
                 for (f, h), part in hard.groupby(["fold", "horizon"])]
    oracle = summarize_oracles(oracle_rows)
    comparison = metric_summary(panel)
    archive_score_error = verify_archived_scores(comparison, (metrics_l, metrics_s))
    cost_frame = cost_summary(costs, args.b03_report, args.b04_report, b03, b04)

    args.private_output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".static-aggregation-", dir=args.private_output.parent) as temp:
        root = Path(temp) / "artifact"
        root.mkdir(mode=0o700)
        file = root / "predictions.parquet"
        panel.to_parquet(file, index=False)
        pd.testing.assert_frame_equal(pd.read_parquet(file), panel, check_exact=True)
        prediction_hash = sha256(file)
        root.rename(args.private_output)
    args.report_output.mkdir(parents=True, exist_ok=True)
    tables = {
        "comparison.csv": pd.DataFrame(comparison),
        "expert_weights.csv": pd.DataFrame(weights),
        "solver_diagnostics.csv": pd.DataFrame(solvers),
        "oracle_comparison.csv": pd.DataFrame(oracle),
        "aggregation_costs.csv": cost_frame,
        "hard_vote_ties.csv": pd.DataFrame(hard_ties),
    }
    for name, data in tables.items():
        data.to_csv(args.report_output / name, index=False)
    write_json(args.report_output / "metrics.json", {
        "results": comparison, "oracle_non_deployable": oracle,
        "expert_weights": weights, "solver_diagnostics": solvers, "hard_vote_ties": hard_ties,
        "aggregation_costs": json.loads(cost_frame.to_json(orient="records", double_precision=15)),
    })
    figures(comparison, weights, args.report_output)
    filenames = [*tables, "metrics.json", "performance.png", "performance.pdf",
                 "expert_weight_distribution.png", "expert_weight_distribution.pdf"]
    write_json(args.report_output / "manifest.json", {
        "base_commit": BASE, "protocol_sha256": protocol_hash, "a04_manifest_sha256": A04_MANIFEST_SHA256,
        "a04_input_sha256": a04_hashes, "b05_verification_sha256": B05_SHA256,
        "archive_manifest_sha256": {"B03": B03_SHA256, "B04": B04_SHA256},
        "archive_predictions_sha256": {
            "B03": b03["private_output_sha256"]["predictions.parquet"],
            "B04": b04["private_output_sha256"]["predictions.parquet"],
        },
        "archive_metrics_max_abs_error": archive_score_error,
        "soft_uniform_max_abs_error": uniform_error, "soft_uniform_tolerance": 2e-15,
        "implementation_sha256": sha256(Path(sa.__file__)), "report_sha256": sha256(Path(__file__)),
        "evaluation_anchors_per_horizon": 19_120, "n_methods": len(METHODS), "exact_keys": KEYS,
        "expert_order": sa.EXPERTS, "horizon_order": SCALES, "methods": METHODS,
        "hard_voting_tie_class": 0, "hard_voting_score": "uncalibrated positive vote fraction",
        "solver": {"method": "SLSQP", "initial_weights": "uniform", "ftol": sa.FTOL,
                   "maxiter": sa.MAXITER, "simplex_sum_tolerance": sa.SUM_TOL,
                   "objective_tolerance": sa.LOSS_TOL, "gap_tolerance": sa.GAP_TOL},
        "splits": schedule, "temporal_audit": temporal,
        "oracle_uses_realized_evaluation_labels": True,
        "private_output_sha256": {"predictions.parquet": prediction_hash},
        "output_sha256": {name: sha256(args.report_output / name) for name in filenames},
        "b0_historical_availability": "NOT_EVALUATED", "may_validation_loaded": False,
        "test_june_accessed": False, "legacy_loaded": False, "specialists_retrained": False,
        "versions": {package: importlib.metadata.version(package) for package in
                     ("numpy", "pandas", "scipy", "scikit-learn", "pyarrow", "matplotlib")},
    })
    print(f"Private C01 predictions: {args.private_output}")


if __name__ == "__main__":
    main()
