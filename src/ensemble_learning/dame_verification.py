"""Read-only B05 reconstruction of the published DAME-L and DAME-S experiments."""

from __future__ import annotations

import argparse
import importlib.metadata
import json
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    log_loss,
    matthews_corrcoef,
    roc_auc_score,
)

from ensemble_learning import dame_linear as dl
from ensemble_learning import dame_shared as ds
from ensemble_learning.dame_shared_report import B03_SHA256
from ensemble_learning.predictive_tensor import SCALES, check_file, read_json, require, sha256
from ensemble_learning.structured_disagreement import extract_features

BASE = "dd3672267f1405358012168bf30b849ad65b95e4"
B04_SHA256 = "5f05fa4029f5a46396bfb69ac0ad15ba2856b5c6839c1dc2a48b5bd464bdc988"
B01_SHA256 = "974636a85048bd0207a46c45bd96c16c08bde4122d5b0074235d27dbb520c8d7"
TOL = {"brier_identity": 2e-15, "numerical_weight": 1e-7, "numerical_objective": 1e-13,
       "advantage_replay": 1e-12, "weight_replay": 1e-10, "probability_replay": 1e-12,
       "train_scaler": 1e-12, "score": 1e-14, "coefficient_norm": 1e-12,
       "selected_inner_score": 1e-15, "permutation": 2e-15}
KEYS = ["anchor_index", "instrument", "session_date", "decision_time", "fold", "horizon", "y_true"]
CLASSIFICATION = ("mcc", "brier", "log_loss", "accuracy", "macro_f1", "roc_auc", "average_precision")
ADVANTAGE = ("delta_mse", "delta_mae", "delta_r2_vs_historical_mean", "delta_sign_accuracy")


def max_error(observed, expected, tolerance, label):
    actual, target = np.asarray(observed), np.asarray(expected)
    require(actual.shape == target.shape, f"Shape differs: {label}")
    error = float(np.abs(actual - target).max())
    require(np.isfinite(error) and error <= tolerance, f"{label}: error {error} > {tolerance}")
    return error


def math_audit():
    """Check the weight against a numerical optimizer and probe float64 boundary cases."""
    rng = np.random.default_rng(500)
    il, mtl = rng.uniform(0, 1, (2, 256))
    y = rng.integers(0, 2, len(il))
    d = il - mtl
    delta = np.square(y - mtl) - np.square(y - il)
    identity_error = max_error(delta, 2 * d * (y - (il + mtl) / 2),
                               TOL["brier_identity"], "Brier identity")
    low, high = ds.feasible_interval(il, mtl)
    require(((delta >= low) & (delta <= high)).all()
            and np.array_equal(delta > 0, np.abs(y - il) < np.abs(y - mtl)), "Sign/feasible interval")
    realized, _, _ = dl.aggregate(delta, il, mtl, np.square(d), 0)
    projection_error = max_error(realized, np.clip(y, np.minimum(il, mtl), np.maximum(il, mtl)),
                                 TOL["brier_identity"], "Realized convex optimum")
    w = rng.random(len(il))
    realized_loss = np.square(y - (w*il + (1-w)*mtl)) - np.square(y - (il+mtl)/2)
    expansion_error = max_error(realized_loss, d*d*(w-.5)**2-delta*(w-.5),
                                TOL["brier_identity"], "Expanded weighting objective")
    # Use a positive scale, preserving the minimizer even for tiny disagreements.
    largest_weight_error = largest_loss_error = 0.0
    penalties = (0.0, 0.0001, 0.01, 0.1)
    estimates = delta + rng.normal(0, 0.08, len(delta))
    for penalty in penalties:
        p, weights, _ = dl.aggregate(estimates, il, mtl, np.square(d), penalty)
        require(((p >= np.minimum(il, mtl)) & (p <= np.maximum(il, mtl))).all(), "Convex bounds")
        for a, q, chosen in zip(estimates, np.square(d) + penalty, weights, strict=True):
            scale = max(abs(a), q)

            def objective(weight, a=a, q=q, scale=scale):
                return q/scale*(weight-.5)**2 - a/scale*(weight-.5)

            result = minimize_scalar(objective, bounds=(0, 1), method="bounded",
                                     options={"xatol": 1e-13})
            require(result.success, "Numerical minimizer failed")
            numeric = min((0.0, float(result.x), 1.0), key=objective)
            largest_weight_error = max(largest_weight_error, max_error(
                chosen, numeric, TOL["numerical_weight"], "Numerical optimum weight"))
            largest_loss_error = max(largest_loss_error, max_error(
                objective(chosen), objective(numeric), TOL["numerical_objective"], "Numerical loss"))
    point = 0.5
    il = np.array([point, np.nextafter(point, 1.0), point, np.nextafter(0.0, 1.0)])
    mtl = np.array([point, point, np.nextafter(point, 1.0), 0.0])
    tiny = np.square(il - mtl)
    p, w, c = dl.aggregate(np.array([1., tiny[1]/2, -tiny[2]/2, 1.]), il, mtl, tiny, 0)
    require(np.array_equal(w, [0.5, 0.75, 0.25, 1.0]) and np.array_equal(c, [False, False, False, True])
            and ((p >= np.minimum(il, mtl)) & (p <= np.maximum(il, mtl))).all(),
            "Exact/near-zero disagreement behavior changed")
    return {
        "brier_identity_max_abs_error": identity_error, "convex_projection_error": projection_error,
        "weighting_objective_expansion_error": expansion_error, "optimizer_cases": len(d)*len(penalties),
        "optimizer_max_weight_error": largest_weight_error,
        "optimizer_max_normalized_objective_error": largest_loss_error,
        "near_zero_distances": (il - mtl).tolist(), "near_zero_weights": w.tolist(),
        "squared_subnormal_underflows_to_zero": bool(tiny[-1] == 0.0),
    }


def permutation_audit():
    p = np.random.default_rng(511).uniform(size=(19, 4, 2, 3))
    permutation = [2, 0, 3, 1]
    horizon_order = [2, 0, 1]
    original = extract_features(p)
    reordered = extract_features(p[:, permutation, :, :][:, :, :, horizon_order])
    return {
        "architecture_permutation": permutation, "horizon_permutation": horizon_order,
        "signed_differences": max_error(reordered.signed, original.signed[:, permutation, :][:, :, horizon_order],
                                       0, "Signed permutation"),
        "group_mean": max_error(reordered.group_probabilities, original.group_probabilities[:, :, horizon_order],
                                TOL["permutation"], "Group mean permutation"),
        "population_variance": max_error(reordered.variance, original.variance[:, :, horizon_order],
                                         TOL["permutation"], "Variance permutation"),
        "cross_horizon_contrasts": max_error(
            reordered.contrasts, original.contrasts[:, permutation, :, :][:, :, horizon_order, :][
                :, :, :, horizon_order], 0, "Contrast permutation"),
    }


def verified_archive(report, private, digest, module, runner):
    check_file(report / "manifest.json", digest)
    m = read_json(report / "manifest.json")
    require(m["b0_historical_availability"] == "NOT_EVALUATED"
            and all(m[k] is False for k in ("may_validation_loaded", "test_june_accessed",
                                            "legacy_loaded", "specialists_retrained")),
            "Archived scope changed")
    check_file(Path(module.__file__), m["implementation_sha256"])
    check_file(Path(runner.__file__), m["report_sha256"])
    check_file(report / "PROTOCOL.md", m["protocol_sha256"])
    for root, files in ((report, "output_sha256"), (private, "private_output_sha256")):
        for path, expected in m[files].items():
            check_file(root / path, expected)
    return m


def temporal_audit(anchors, schedules):
    require(schedules[0] == schedules[1], "B04 changed the B03 schedule")
    dates = anchors.groupby("fold").session_date.agg(lambda s: sorted(set(s))).to_dict()
    require(list(dates) == ["fold01", "fold02", "fold03"] and len(dates["fold01"]) == 17
            and all(d.startswith("2026-02") for d in dates["fold01"]), "February history differs")
    require([s["fold"] for s in schedules[0]] == ["fold02", "fold03"], "Unexpected outer folds")

    def inspect(spec, expected_train, expected_eval):
        train, valid = spec["train_sessions"], spec["evaluation_sessions"]
        require(train == expected_train and valid == expected_eval and max(train) < min(valid),
                "Whole-session chronology differs")
        t, v = anchors.session_date.isin(train), anchors.session_date.isin(valid)
        require(not (t & v).any() and (int(t.sum()), int(v.sum()))
                == (spec["n_train"], spec["n_evaluation"]), "Split anchor membership differs")
        cutoff = anchors.loc[v, "decision_time"].min()
        releases = (
            pd.DatetimeIndex([f"{date} 18:02" for date in train])
            .tz_localize("America/Sao_Paulo").tz_convert("UTC")
        )
        require((releases < cutoff).all() and cutoff.isoformat() == spec["cutoff_utc"]
                and releases.max().isoformat() == spec["latest_assumed_label_release_utc"],
                "Simulated label availability differs")
        return {"n_train": int(t.sum()), "n_evaluation": int(v.sum()),
                "n_train_sessions": len(train), "n_evaluation_sessions": len(valid),
                "cutoff_utc": cutoff.isoformat(), "latest_release_utc": releases.max().isoformat(),
                "eligibility_margin_seconds": float((cutoff - releases.max()).total_seconds())}

    history = list(dates["fold01"])
    audit = []
    for spec in schedules[0]:
        fold = spec["fold"]
        evidence = inspect(spec, history, dates[fold])
        inner = spec["inner"]
        chunks = np.array_split(history[len(history)//2:], 3)
        require([s["block"] for s in inner] == [1, 2, 3], "Inner blocks differ")
        evidence["inner"] = [
            inspect(s, [d for d in history if d < expected[0]], expected.tolist())
            for s, expected in zip(inner, chunks, strict=True)
        ]
        audit.append({"fold": fold, **evidence})
        history += dates[fold]
    require([a["n_evaluation"] for a in audit] == [10_091, 9_029]
            and not set(dates["fold02"]) & set(dates["fold03"]),
            "Expected nonoverlapping 19,120 March–April anchors per horizon")
    return audit


def audit_frozen_selection(path, variant, schedule, fits):
    """Verify the recorded selection from saved inner scores; never fit or tune again."""
    table = pd.read_csv(path, float_precision="round_trip", dtype={"inner_block": str})
    if variant == "B03":
        columns = ["fold", "method", "horizon", "stage", "alpha", "lambda"]
        count = "n_validation"
    else:
        columns = ["fold", "method", "stage", "alpha_shared", "alpha_specific", "horizon", "lambda"]
        count = "n_scalar_targets"
    schedules = {s["fold"]: {str(i["block"]): i["n_evaluation"] for i in s["inner"]}
                 for s in schedule}
    max_score_error = 0.0
    candidate_count = 0
    for key, block in table.groupby(columns, dropna=False, sort=False):
        fold, *rest = key
        horizons = len(SCALES) if variant == "B04" and rest[1] == "penalties_mse" else 1
        individual = block.loc[block.inner_block.ne("pooled")]
        pooled = block.loc[block.inner_block.eq("pooled")]
        require(
            dict(zip(individual.inner_block, individual[count], strict=True))
            == {k: n*horizons for k, n in schedules[fold].items()}
            and len(individual) == len(schedules[fold]) and len(pooled) == 1
            and pooled[count].iloc[0] == individual[count].sum(),
            "Archived inner score counts differ",
        )
        error = max_error(pooled.score.iloc[0], np.average(individual.score, weights=individual[count]),
                          TOL["selected_inner_score"], "Archived pooled validation score")
        max_score_error = max(error, max_score_error)
        candidate_count += 1
    require(len(table) == candidate_count * 4, "Missing or duplicated archived score rows")
    pooled = table.loc[table.inner_block.eq("pooled")]
    keys = ["fold", "method", "horizon", "stage"]
    for _, group in pooled.groupby(keys):
        order = ["score", *[c for c in columns if c.startswith("alpha")], "lambda"]
        winner = group.sort_values(order).index[0]
        checked = group.index[group.selected.eq(True)]
        require(len(checked) == 1 and winner == checked[0],
                "Recorded selection does not minimize the archived score")
    penalty_stage = "alpha_mse" if variant == "B03" else "penalties_mse"
    alpha_cols = [col for col in columns if col.startswith("alpha")]
    alpha_keys = ["fold", "method"] + (["horizon"] if variant == "B03" else [])
    winners = pooled.loc[pooled.stage.eq(penalty_stage) & pooled.selected.eq(True)]
    # A null penalty denotes the historical constant or the fully shared constraint.
    candidates = table.loc[table.stage.eq("lambda_brier")].merge(
        winners[alpha_keys + alpha_cols], on=alpha_keys, suffixes=("", "_selected"),
        validate="many_to_one",
    )
    require(len(candidates) == int(table.stage.eq("lambda_brier").sum()), "Missing penalty winner")
    for col in alpha_cols:
        chosen = candidates[f"{col}_selected"]
        require((candidates[col].eq(chosen) | (candidates[col].isna() & chosen.isna())).all(),
                "Lambda was scored with the wrong archived penalty")
    checked_fits = 0
    selected = pooled.loc[pooled.selected.eq(True)]
    for fit in fits:
        if "aggregation_lambda" not in fit:
            continue
        common = selected.loc[selected.fold.eq(fit["fold"]) & selected.method.eq(fit["method"])]
        winner = common.loc[common.stage.eq("lambda_brier") & common.horizon.eq(fit["horizon"])]
        require(len(winner) == 1 and winner["lambda"].iloc[0] == fit["aggregation_lambda"],
                "Fitted aggregation lambda differs from the published selection")
        for col in alpha_cols:
            value = winner[col].iloc[0]
            require((pd.isna(value) and fit[col] is None) or value == fit[col],
                    "Fitted penalty differs from the published selection")
        checked_fits += 1
    require(checked_fits == (30 if variant == "B03" else 18), "Incomplete fitted settings audit")
    return {"score_rows": len(table), "pooled_candidates": candidate_count,
            "fits_matched_to_selection": checked_fits,
            "selected_entries": int(pooled.selected.eq(True).sum()),
            "max_weighted_score_error": max_score_error}


def aligned_panel(path, anchors, y, delta, groups, specialist, schedule, expected_methods):
    panel = pd.read_parquet(path)
    anchor_ids = anchors.index.to_numpy()
    require(np.array_equal(anchors.anchor_index, anchor_ids), "Unexpected input anchor index")
    require(set(panel.method) == set(expected_methods)
            and len(panel) == 19_120 * len(SCALES) * len(expected_methods)
            and not panel.duplicated(["anchor_index", "horizon", "method"]).any(),
            "Evaluation grain or population mismatch")
    n_rows = []
    for spec in schedule:
        history = anchors.session_date.isin(spec["train_sessions"]).to_numpy()
        selected = anchors.loc[anchors.fold.eq(spec["fold"]), KEYS[:5]]
        indices = selected.anchor_index.to_numpy()
        for h, scale in enumerate(SCALES):
            expected = selected.assign(horizon=scale, y_true=y[indices, h])
            for name in expected_methods:
                p = panel.loc[panel.fold.eq(spec["fold"]) & panel.horizon.eq(scale)
                              & panel.method.eq(name)].reset_index(drop=True)
                pd.testing.assert_frame_equal(p[KEYS], expected.reset_index(drop=True))
                np.testing.assert_array_equal(p.delta, delta[indices, h])
                np.testing.assert_array_equal(p.reference_delta,
                                              np.full(len(p), delta[history, h].mean()))
                il, mtl = groups[indices, :, h].T
                np.testing.assert_array_equal(p.zero_disagreement, il == mtl)
                require(np.isfinite(p.p_up).all() and p.p_up.between(0, 1).all(),
                        "Non-probability in archive")
                if name in specialist:
                    np.testing.assert_array_equal(p.p_up, specialist[name][indices, h])
                else:
                    w = p.il_weight.to_numpy(dtype=float)
                    require(np.isfinite(w).all() and ((w >= 0) & (w <= 1)).all()
                            and p.p_up.between(np.minimum(il, mtl), np.maximum(il, mtl)).all(),
                            "Archive violates convex bounds")
            n_rows.append({"fold": spec["fold"], "horizon": scale, "matched_anchors": len(indices)})
    return panel, {"rows": len(panel), "methods": len(expected_methods), "anchor_counts": n_rows}


def scaler_audit(scaler, train_features):
    require(scaler.n_samples_seen_ == len(train_features)
            and scaler.n_features_in_ == train_features.shape[1], "Scaler training counts differ")
    variance = train_features.var(axis=0)
    # StandardScaler uses scale 1 for constant features. The audited columns all vary.
    require((variance > 0).all(), "Unexpected constant column in the frozen training history")
    return {
        "mean": max_error(scaler.mean_, train_features.mean(axis=0), TOL["train_scaler"], "Scaler mean"),
        "variance": max_error(scaler.var_, variance, TOL["train_scaler"], "Scaler variance"),
        "scale": max_error(scaler.scale_, np.sqrt(variance), TOL["train_scaler"], "Scaler scale"),
        "n_train": len(train_features),
    }


def replay_errors(data, estimate, il, mtl, d2, aggregation_lambda):
    p, w, clipped = dl.aggregate(estimate, il, mtl, d2, aggregation_lambda)
    np.testing.assert_array_equal(data.clipped, clipped)
    if "advantage_outside" in data:
        lower, upper = ds.feasible_interval(il, mtl)
        np.testing.assert_array_equal(data.feasible_lower, lower)
        np.testing.assert_array_equal(data.feasible_upper, upper)
        np.testing.assert_array_equal(data.advantage_outside, (estimate < lower) | (estimate > upper))
    return {
        "n_replayed": len(data),
        "advantage_error": max_error(data.estimated_advantage, estimate, TOL["advantage_replay"],
                                     "Replay advantage"),
        "weight_error": max_error(data.il_weight, w, TOL["weight_replay"], "Replay IL weight"),
        "probability_error": max_error(data.p_up, p, TOL["probability_replay"], "Replay probability"),
    }


def replay_checkpoints(variant, private, metrics, panel, anchors, x, views, group, delta, squared, plan):
    fits = metrics["fits"]
    history = {s["fold"]: anchors.session_date.isin(s["train_sessions"]).to_numpy() for s in plan}
    cache = {}
    evidence = []
    for row in fits:
        fold, method, horizon = (row[key] for key in ("fold", "method", "horizon"))
        if method not in {"constant_delta", "dame_l", "ridge_local_raw", "ridge_full_raw",
                          "ridge_full_structured", "fully_shared", "dame_s_full_raw",
                          "dame_s_full_raw_structured"}:
            continue
        part = panel.loc[panel.fold.eq(fold) & panel.method.eq(method) & panel.horizon.eq(horizon)]
        index = part.anchor_index.to_numpy()
        h = SCALES.index(horizon)
        train = history[fold]
        il, mtl = group[index, :, h].T
        scaler = None
        if method == "constant_delta":
            file = private / "checkpoints" / f"{fold}__{horizon}__{method}.json"
            trained = read_json(file)
            max_error(trained["delta_mean"], delta[train, h].mean(), TOL["advantage_replay"],
                      "Historical constant")
            require(row["aggregation_lambda"] == trained["aggregation_lambda"], "Constant lambda")
            estimate = np.full(len(part), trained["delta_mean"])
        elif variant == "B03":
            file = private / "checkpoints" / f"{fold}__{horizon}__{method}.joblib"
            model = joblib.load(file)  # All files verified against the pinned archive first.
            feature = x[views[horizon][row["representation"]]]
            require(model.named_steps["ridge"].alpha == row["alpha"], "Ridge alpha differs")
            scaler = scaler_audit(model.named_steps["standardscaler"], feature[train])
            estimate = model.predict(feature[index])
        else:
            file = private / "checkpoints" / f"{fold}__{method}.joblib"
            if file not in cache:
                cache[file] = joblib.load(file)
            model = cache[file]
            feature = x[row["representation"]]
            scaler = scaler_audit(model.scaler, feature[train])
            require(model.rank == row["rank"], "Shared checkpoint rank differs")
            for label, actual in (("joint_effective_df", model.effective_df),
                                  ("shared_norm", np.linalg.norm(model.shared)),
                                  ("specific_norm", np.linalg.norm(model.specific[h]))):
                max_error(actual, row[label], TOL["coefficient_norm"], label)
            estimate = model.predict(feature[index])[:, h]
        errors = replay_errors(part, estimate, il, mtl, squared[index, h], row["aggregation_lambda"])
        evidence.append({"fold": fold, "method": method, "horizon": horizon,
                         "checkpoint": file.name, "scaler_errors": scaler, **errors})
    require(len(evidence) == (30 if variant == "B03" else 18), "Incomplete checkpoint replay")
    return evidence


def primary_scores(part):
    y = part.y_true.to_numpy()
    p = part.p_up.to_numpy()
    pred = p >= 0.5
    result = {
        "mcc": matthews_corrcoef(y, pred), "brier": float(np.square(y - p).mean()),
        "log_loss": log_loss(y, np.clip(p, 1e-7, 1-1e-7), labels=[0, 1]),
        "accuracy": accuracy_score(y, pred), "macro_f1": f1_score(y, pred, labels=[0, 1],
                                                                 average="macro", zero_division=0),
        "roc_auc": roc_auc_score(y, p), "average_precision": average_precision_score(y, p),
    }
    if part.estimated_advantage.notna().all():
        delta = part.delta.to_numpy()
        estimate = part.estimated_advantage.to_numpy()
        mse = np.square(delta - estimate).mean()
        result.update(
            delta_mse=float(mse), delta_mae=float(np.abs(delta - estimate).mean()),
            delta_r2_vs_historical_mean=float(1 - mse / np.square(delta - part.reference_delta).mean()),
            delta_sign_accuracy=float(np.mean(np.sign(delta) == np.sign(estimate))),
        )
    return result


def metric_audit(panel, published):
    calculated = {}
    for period, rows in [*panel.groupby("fold"), ("pooled", panel)]:
        for method, part in rows.groupby("method"):
            scores = []
            for h, across in part.groupby("horizon"):
                calculated[(period, method, h)] = primary_scores(across)
                scores.append(calculated[(period, method, h)])
            require(len(scores) == len(SCALES), "Incomplete horizon macro")
            calculated[(period, method, "macro")] = {key: float(np.mean([row[key] for row in scores]))
                                                       for key in scores[0]}
    require(len(calculated) == len(published["results"]), "Published score population differs")
    largest = dict.fromkeys(CLASSIFICATION + ADVANTAGE, 0.0)
    checked = 0
    for record in published["results"]:
        scored = calculated[(record["period"], record["method"], record["horizon"])]
        for name in CLASSIFICATION + ADVANTAGE:
            if record.get(name) is None:
                require(name not in scored, "Missing published metric")
                continue
            largest[name] = max(largest[name], max_error(scored[name], record[name], TOL["score"], name))
            checked += 1
    return {"comparison_rows": len(calculated), "scalar_metrics_checked": checked,
            "max_abs_errors": largest}


def synthetic_regressions(repo):
    """Reuse the existing synthetic model checks, including both outer-label flips."""
    files = ["tests/test_dame_linear.py", "tests/test_dame_shared.py", "tests/test_dame_verification.py"]
    with tempfile.TemporaryDirectory(prefix="dame-verification-tests-") as temporary:
        output = Path(temporary) / "results.xml"
        result = subprocess.run(
            [sys.executable, "-m", "pytest", "-q", *files, f"--junitxml={output}"],
            cwd=repo, check=False, capture_output=True, text=True,
        )
        if result.returncode:
            raise ValueError(result.stdout + result.stderr)
        tests = ET.parse(output).findall(".//testcase")
        cases = [{"name": t.attrib["name"], "module": t.attrib["classname"]} for t in tests]
        require(len(cases) >= 17 and all(t.find("skipped") is None for t in tests),
                "Synthetic verification cases missing or skipped")
        return {"count": len(cases), "cases": cases}


def scientific_limitations(repo, b03, b04):
    path = repo / "reports/dame-b01-complementarity"
    check_file(path / "manifest.json", B01_SHA256)
    b01 = read_json(path / "manifest.json")
    check_file(path / "complementarity.csv", b01["output_sha256"]["complementarity.csv"])
    complementarity = pd.read_csv(path / "complementarity.csv")
    diversity = complementarity.query("scope == 'group' and seed == 'mean' and weighting == 'observation'")
    old = read_json(b03 / "metrics.json")
    new = read_json(b04 / "metrics.json")

    def pooled(metrics, method, key):
        return next(r[key] for r in metrics if (r["period"], r["horizon"], r["method"])
                    == ("pooled", "macro", method))

    return {
        "delta_r2": {"DAME-L": pooled(old["results"], "dame_l", "delta_r2_vs_historical_mean"),
                     "DAME-S": pooled(new["results"], "dame_s_full_raw_structured",
                                      "delta_r2_vs_historical_mean")},
        "strict_clip_rate": {"DAME-L": pooled(new["weights"], "dame_l", "strict_clip_rate"),
                             "DAME-S": pooled(new["weights"], "dame_s_full_raw_structured",
                                              "strict_clip_rate")},
        "outside_feasible_rate": {"DAME-L": pooled(new["weights"], "dame_l", "outside_feasible_rate"),
                                  "DAME-S": pooled(new["weights"], "dame_s_full_raw_structured",
                                                   "outside_feasible_rate")},
        "upper_grid_primary_fit_count": {
            "DAME-L": sum(r.get("alpha") == max(dl.ALPHAS) for r in old["fits"] if r["method"] == "dame_l"),
            "DAME-S_joint": len({r["fold"] for r in new["fits"] if r["method"] == "dame_s_full_raw_structured"
                                 and r.get("alpha_shared") == max(ds.SHARED_ALPHAS)
                                 and r.get("alpha_specific") == max(ds.SPECIFIC_ALPHAS)}),
        },
        "frozen_group_diversity": diversity[
            ["horizon", "prediction_pearson", "residual_pearson", "disagreement"]
        ].to_dict("records"),
        "equivalent_capacity_and_penalty_controls": "not established",
        "predictive_effectiveness_status": "not verified by mathematical or temporal correctness",
    }


def verify(args):
    from ensemble_learning import dame_linear_report as linear
    from ensemble_learning import dame_shared_report as shared

    matrix, evidence = {}, {}

    def record(name, tolerance, operation, *params):
        try:
            evidence[name] = operation(*params)
        except (ValueError, OSError, AssertionError, KeyError) as error:
            matrix[name] = {"status": "FAIL", "tolerance": tolerance, "detail": str(error)}
            raise
        else:
            matrix[name] = {"status": "PASS", "tolerance": tolerance}

    outcome = {"base_commit": BASE, "matrix": matrix, "evidence": evidence,
               "b0_historical_availability": "NOT_EVALUATED",
               "may_loaded": False, "june_loaded": False, "real_data_fits": 0}
    try:
        record("mathematical_checks", "Brier ≤2e-15; optimizer weight ≤1e-7 and loss ≤1e-13; exact bounds",
               math_audit)
        record("feature_permutations", "exact differences and contrasts; means/variances ≤2e-15",
               permutation_audit)
        record("synthetic_model_regressions",
               "exact outer predictions and selections; synthetic least-squares limits at 1e-12",
               lambda: synthetic_regressions(args.repo_root))

        def archives():
            return (
                verified_archive(args.b03_report, args.b03_root, B03_SHA256, dl, linear),
                verified_archive(args.b04_report, args.b04_root, B04_SHA256, ds, shared),
            )

        loaded = []

        def archive_hashes():
            loaded.extend(archives())
            return {
                tag: {"manifest_sha256": digest, "public_artifacts": len(m["output_sha256"]),
                      "private_artifacts": len(m["private_output_sha256"]), "source_files_verified": 3}
                for tag, m, digest in zip(("B03", "B04"), loaded, (B03_SHA256, B04_SHA256), strict=True)
            }

        record("archive_hashes", "exact SHA-256 for pinned manifests, outputs, code and protocols",
               archive_hashes)
        b03, b04 = loaded
        inputs = []

        def input_provenance():
            inputs.extend(dl.load_inputs(args.b02_root, args.b02_manifest, args.a04_oof, args.a04_manifest))
            provenance = inputs[-1]
            require(all(m[k] == v for m in loaded for k, v in provenance.items()),
                    "Archived input provenance differs")
            require(b04["b03_manifest_sha256"] == B03_SHA256
                    and b04["b03_private_predictions_sha256"] == b03["private_output_sha256"]["predictions.parquet"]
                    and all(b03["output_sha256"][k] == v for k, v in b04["b03_verified_reports"].items()),
                    "B04 does not point to the pinned B03 archive")
            return provenance

        record("input_provenance", "exact hashes, ordered schema and reconstructed targets", input_provenance)
        anchors, x, views, group, y, delta, squared, specialist, _ = inputs
        plan = b03["splits"]
        record("whole_session_chronology", "exact lists/counts; each simulated release strictly before cutoff",
               lambda: temporal_audit(anchors, [plan, b04["splits"]]))
        b03_panel = None
        for tag, archive, report, private, methods in (
            ("B03", b03, args.b03_report, args.b03_root, linear.METHODS),
            ("B04", b04, args.b04_report, args.b04_root, shared.METHODS),
        ):
            panel_data = []

            def audit_panel(private, methods, panel_data, prior_panel):
                panel, counts = aligned_panel(
                    private / "predictions.parquet", anchors, y, delta, group, specialist, plan, methods
                )
                panel_data.append(panel)
                if prior_panel is not None:
                    previous = prior_panel.loc[prior_panel.method.isin(shared.ARCHIVED_METHODS)]
                    current = panel.loc[panel.method.isin(shared.ARCHIVED_METHODS), previous.columns]
                    pd.testing.assert_frame_equal(
                        previous.reset_index(drop=True), current.reset_index(drop=True), check_exact=True
                    )
                return counts

            record(f"{tag}_exact_panel_alignment", "exact keys, labels, delta, specialist probabilities and bounds",
                   audit_panel, private, methods, panel_data, b03_panel)
            panel = panel_data[0]
            if tag == "B03":
                b03_panel = panel
            metrics = read_json(report / "metrics.json")
            record(f"{tag}_inner_selection", "exact selected and fitted settings; pooled scores ≤1e-15",
                   audit_frozen_selection, report / "hyperparameter_selection.csv", tag, plan,
                   metrics["fits"])
            record(f"{tag}_checkpoint_inference", "advantage ≤1e-12; weights ≤1e-10; probability ≤1e-12; flags exact",
                   replay_checkpoints, tag, private, metrics, panel, anchors, x, views,
                   group, delta, squared, plan)
            record(f"{tag}_published_metrics", "per fold/horizon, pooled and macro absolute error ≤1e-14",
                   metric_audit, panel, metrics)

        scaler_records = [r for tag in ("B03", "B04")
                          for r in evidence[f"{tag}_checkpoint_inference"] if r["scaler_errors"]]
        record("saved_outer_train_scaling", "exact sample/feature counts; moments and scale ≤1e-12",
               lambda: {"checked_horizon_rows": len(scaler_records),
                        "distinct_scalers": len({r["checkpoint"] for r in scaler_records}),
                        "max_errors": {k: max(r["scaler_errors"][k] for r in scaler_records)
                                       for k in ("mean", "variance", "scale")}})
        outcome["scientific_limitations"] = scientific_limitations(args.repo_root, args.b03_report, args.b04_report)
    except (ValueError, OSError, AssertionError, KeyError) as error:
        if not any(v["status"] == "FAIL" for v in matrix.values()):
            matrix["verification_execution"] = {"status": "FAIL", "detail": str(error)}
        outcome["status"] = "FAIL"
    else:
        outcome["status"] = "PASS"
    return outcome


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("b02-root", "b02-manifest", "a04-oof", "a04-manifest", "b03-root", "b03-report",
                 "b04-root", "b04-report", "output"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    parser.add_argument("--repo-root", type=Path, default=Path.cwd())
    args = parser.parse_args()
    outcome = verify(args)
    outcome["implementation_sha256"] = sha256(Path(__file__))
    outcome["versions"] = {name: importlib.metadata.version(name)
                           for name in ("numpy", "scipy", "scikit-learn", "pandas", "pyarrow", "joblib")}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(outcome, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"B05 {outcome['status']}: {args.output}")
    return int(outcome["status"] != "PASS")


if __name__ == "__main__":
    raise SystemExit(main())
