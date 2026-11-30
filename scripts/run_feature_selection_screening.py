"""Run the frozen Task E1 internal feature-selection screen.

This CLI reads only the hash-pinned F0/F1 snapshots, truncates both to Jan-Apr
before constructing any folds, and never creates external/OOF predictions.
Use a dedicated server output directory for fitted selectors and aggregates.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from ensemble_learning.baselines import make_classical_model  # noqa: E402
from ensemble_learning.contracts import HORIZONS, validate_sequence_frame  # noqa: E402
from ensemble_learning.feature_contract import (  # noqa: E402
    explicit_feature_matrix,
    load_authorized_snapshot,
)  # noqa: E402
from ensemble_learning.feature_screening import (  # noqa: E402
    average_normalized_rankings,
    build_internal_folds,
    jaccard,
    sample_key_digest,
)  # noqa: E402
from ensemble_learning.feature_selection import Selector  # noqa: E402
from ensemble_learning.sequences import build_causal_windows  # noqa: E402
from ensemble_learning.tracking import classification_metrics  # noqa: E402

SEED = 42
TOP_K = (10, 21, 30)
CLASSIFIERS = ("logreg", "xgboost")
F0_PATH = ROOT / "data/processed/win_2026_single_contract_sequence_jan_may_v1.csv"
F1_PATH = ROOT / "data/processed/win_2026_single_contract_sequence_jan_may_f1_v2.csv"
F1_MANIFEST = ROOT / "reports/win_f1_v2/manifest.json"
DEFAULT_OUTPUT = ROOT / "reports/feature-selection-screening-v1"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_development_snapshots():
    """Hash-verify and parse authorized snapshots, then discard May immediately."""
    f0, c0 = load_authorized_snapshot(F0_PATH, through_session="2026-04-30")
    f1, c1 = load_authorized_snapshot(
        F1_PATH, manifest=F1_MANIFEST, through_session="2026-04-30"
    )
    f0, f1 = validate_sequence_frame(f0), validate_sequence_frame(f1)
    f0 = f0.loc[f0.session_date.astype(str).between("2026-01-01", "2026-04-30")].copy()
    f1 = f1.loc[f1.session_date.astype(str).between("2026-01-01", "2026-04-30")].copy()
    f0.reset_index(drop=True, inplace=True)
    f1.reset_index(drop=True, inplace=True)
    keys = ["instrument", "session_date", "decision_time"]
    identity = keys + [*(f"y_{h}m" for h in HORIZONS),
                       *(f"label_known_at_{h}m" for h in HORIZONS),
                       *(f"label_info_end_{h}m" for h in HORIZONS)]
    left = f0[identity].sort_values(keys).reset_index(drop=True)
    right = f1[identity].sort_values(keys).reset_index(drop=True)
    pd.testing.assert_frame_equal(left, right, check_dtype=False)
    pd.testing.assert_frame_equal(
        f0[keys].reset_index(drop=True), f1[keys].reset_index(drop=True), check_dtype=False
    )
    x0 = explicit_feature_matrix(f0, c0)
    x1 = explicit_feature_matrix(f1, c1)
    return f0, f1, x0, x1, c0, c1


def metric_record(y, probability):
    result = classification_metrics(np.asarray(y, dtype=int), probability)
    return {
        "mcc": result["mcc"], "accuracy": result["accuracy"],
        "macro_f1": result["macro_f1"], "brier": result["brier"],
        "log_loss": result["log_loss"], "n": result["n"],
    }


def fit_candidate(
    *, fold, horizon, representation, method, config, classifier_name,
    selected_features, selector_fit_seconds, selector, x_train, y_train,
    x_validation, y_validation, train_keys, validation_keys,
    fitted_dir: Path, metrics_rows: list[dict], selections: list[dict], runtime_rows: list[dict],
    ranking: tuple[str, ...] | None = None,
):
    """Fit one fixed LR/XGBoost classifier and record train/internal-val metrics."""
    base = make_classical_model(classifier_name, SEED)
    model = clone(base[-1]) if representation == "F5_PCA" else base
    fit_start = time.perf_counter()
    model.fit(x_train, y_train)
    classifier_seconds = time.perf_counter() - fit_start
    probability_train = model.predict_proba(x_train)[:, 1]
    probability_val = model.predict_proba(x_validation)[:, 1]
    train_metrics = metric_record(y_train, probability_train)
    val_metrics = metric_record(y_validation, probability_val)
    config_id = json.dumps(config, sort_keys=True, separators=(",", ":"))
    selector_converged = getattr(selector, "converged_", None)
    selector_blocker = (
        "selector_not_converged_within_budget; only confirmed support was scored; tentative features excluded"
        if selector_converged is False else None
    )
    metrics_rows.append({
        "fold": fold, "horizon_minutes": horizon, "representation": representation,
        "method": method, "configuration": config_id, "classifier": classifier_name,
        "n_train": len(y_train), "n_validation": len(y_validation),
        "train_key_sha256": train_keys, "validation_key_sha256": validation_keys,
        "n_features_or_components": x_train.shape[1], "selector_fit_seconds": selector_fit_seconds,
        "classifier_fit_seconds": classifier_seconds,
        "train_mcc": train_metrics["mcc"], "validation_mcc": val_metrics["mcc"],
        "generalization_gap_mcc": train_metrics["mcc"] - val_metrics["mcc"],
        "train_accuracy": train_metrics["accuracy"], "validation_accuracy": val_metrics["accuracy"],
        "train_macro_f1": train_metrics["macro_f1"], "validation_macro_f1": val_metrics["macro_f1"],
        "train_brier": train_metrics["brier"], "validation_brier": val_metrics["brier"],
        "train_log_loss": train_metrics["log_loss"], "validation_log_loss": val_metrics["log_loss"],
        "selector_converged": selector_converged, "selector_blocker": selector_blocker,
        "classifier_converged": bool(np.all(estimator.n_iter_ < 1000))
        if hasattr((estimator := model[-1] if hasattr(model, "steps") else model), "n_iter_") else None,
        "status": "ok",
    })
    selections.append({
        "fold": fold, "horizon_minutes": horizon, "representation": representation,
        "method": method, "configuration": config_id,
        "selected_features": json.dumps(list(selected_features)),
        "ranking": json.dumps(list(ranking or selector_ranking(selector))),
        "support_cardinality": len(selected_features),
    })
    runtime_rows.append({
        "fold": fold, "horizon_minutes": horizon, "method": method,
        "configuration": config_id, "classifier": classifier_name,
        "selector_fit_seconds": selector_fit_seconds, "classifier_fit_seconds": classifier_seconds,
    })
    if selector is not None:
        artifact_id = hashlib.sha256(
            f"{fold}|{horizon}|{method}|{config_id}".encode()
        ).hexdigest()[:20]
        path = fitted_dir / f"{artifact_id}.joblib"
        if not path.exists():
            joblib.dump(selector, path, compress=3)
        sidecar = path.with_suffix(".json")
        if not sidecar.exists():
            sidecar.write_text(json.dumps({
                "fold": fold, "horizon_minutes": horizon, "method": method,
                "configuration": config, "reused_for_classifiers": list(CLASSIFIERS),
                "features_in": list(getattr(selector, "features_in", ())),
                "features_out": list(getattr(selector, "features_out_", ())),
                "selector_parameters": getattr(selector, "parameters_", {}),
            }, indent=2), encoding="utf-8")
    save_checkpoints(fitted_dir.parent, metrics_rows, selections, runtime_rows)


def selector_ranking(selector):
    if selector is None:
        return ()
    if selector.method in {"mutual_information", "mrmr"}:
        return tuple(selector.ranking_)
    if selector.method == "rfe":
        return tuple(selector.features_in[i] for i in np.argsort(selector.ranking_, kind="stable"))
    if selector.method == "l1":
        order = sorted(selector.features_in, key=lambda n: (-selector.coefficients_[n], selector.features_in.index(n)))
        return tuple(order)
    if selector.method == "boruta":
        return tuple(selector.confirmed_) + tuple(selector.tentative_) + tuple(selector.rejected_)
    if selector.method == "pca":
        return tuple(selector.features_in)
    return ()


def subset_for(splits, h):
    train, validation = splits[h]
    if set(np.unique(train[f"y_{h}m"])) != {0, 1}:
        raise ValueError(f"Training target y_{h}m does not contain both classes")
    return train, validation


def internal_anchor_splits(fold, features, horizons=HORIZONS):
    context = fold.allowed_context
    keys = ["instrument", "session_date", "decision_time"]
    result = {}
    for h in horizons:
        target = f"y_{h}m"
        windows = build_causal_windows(
            context, feature_columns=list(features.columns), target_columns=[target],
            window_minutes=60, min_observed=48,
        )
        anchors = windows.anchors.copy()
        fit_keys = set(map(tuple, fold.fit_context.loc[fold.fit_context[target].notna(), keys]
                            .astype(str).to_numpy()))
        val_keys = set(map(tuple, fold.validation_context.loc[
            fold.validation_context[target].notna(), keys
        ].astype(str).to_numpy()))
        anchor_keys = list(map(tuple, anchors[keys].astype(str).to_numpy()))
        train = anchors.loc[[key in fit_keys for key in anchor_keys]].copy()
        validation = anchors.loc[[key in val_keys for key in anchor_keys]].copy()
        result[h] = (train, validation)
    return result


def save_checkpoints(output, metrics, selections, runtimes):
    pd.DataFrame(metrics).to_csv(output / "metrics_by_candidate.csv", index=False)
    pd.DataFrame(selections).to_csv(output / "selected_features_by_fold.csv", index=False)
    pd.DataFrame(runtimes).to_csv(output / "runtime.csv", index=False)


def run(output: Path):
    output.mkdir(parents=True, exist_ok=True)
    fitted_dir = output / "fitted"
    fitted_dir.mkdir(exist_ok=True)
    _f0, f1, x0, x1, c0, c1 = load_development_snapshots()
    if len(c0.features) != 21 or len(c1.features) != 51:
        raise ValueError("Authorized F0/F1 feature counts differ from the frozen protocol")
    folds = build_internal_folds(f1)
    metrics, selections, runtimes, pca_rows = [], [], [], []
    split_digests = []

    for fold in folds:
        f0_splits = internal_anchor_splits(fold, x0)
        f1_splits = internal_anchor_splits(fold, x1)
        splits = {}
        for h in HORIZONS:
            a, b = subset_for(f0_splits, h)
            c, d = subset_for(f1_splits, h)
            for left, right, label in ((a, c, "train"), (b, d, "validation")):
                if sample_key_digest(left) != sample_key_digest(right):
                    raise ValueError(f"F0/F1 {label} anchor keys differ in {fold.fold}, horizon {h}")
            splits[h] = (a, b, c, d)
            split_digests.append({
                "fold": fold.fold, "horizon_minutes": h,
                "n_train": len(a), "n_validation": len(b),
                "train_key_sha256": sample_key_digest(a),
                "validation_key_sha256": sample_key_digest(b),
                "f0_f1_keys_equal": True,
            })

        # Fit the common, target-free PCA once using only shared training anchors.
        joint_train_keys = set(splits[5][2][["instrument", "session_date", "decision_time"]]
                              .astype(str).agg("|".join, axis=1))
        for h in HORIZONS[1:]:
            joint_train_keys &= set(splits[h][2][["instrument", "session_date", "decision_time"]]
                                    .astype(str).agg("|".join, axis=1))
        joint_train = splits[5][2].loc[
            splits[5][2][["instrument", "session_date", "decision_time"]]
            .astype(str).agg("|".join, axis=1).isin(joint_train_keys)
        ]
        pca_start = time.perf_counter()
        pca = Selector("pca", seed=SEED, n_components=30, contract=c1).fit(x1.loc[joint_train.index])
        pca_seconds = time.perf_counter() - pca_start
        joblib.dump(pca, fitted_dir / f"{fold.fold}-f5-pca.joblib", compress=3)
        (fitted_dir / f"{fold.fold}-f5-pca.json").write_text(json.dumps({
            "fold": fold.fold, "method": "F5_PCA", "n_components_fit": 30,
            "training_anchor_count": len(joint_train),
            "training_anchor_sha256": sample_key_digest(joint_train),
            "features_in": list(c1.features), "fit_seconds": pca_seconds,
            "selector_parameters": pca.parameters_,
        }, indent=2), encoding="utf-8")
        variance_path = output / "pca_explained_variance.csv"
        pca_rows.extend({
            "fold": fold.fold, "component": i + 1,
            "explained_variance_ratio": float(value),
            "cumulative_explained_variance": float(pca.cumulative_explained_variance_[i]),
            "loadings_json": json.dumps(dict(zip(c1.features, pca.loadings_[i].tolist(), strict=True))),
        } for i, value in enumerate(pca.explained_variance_ratio_))

        # Raw F0/F1 and shared PCA baselines.
        for h in HORIZONS:
            tr0, va0, tr1, va1 = splits[h]
            y_train, y_val = tr1[f"y_{h}m"].to_numpy(int), va1[f"y_{h}m"].to_numpy(int)
            train_digest, val_digest = sample_key_digest(tr1), sample_key_digest(va1)
            for rep, matrix_train, matrix_val in (
                ("F0", x0.loc[tr0.index], x0.loc[va0.index]),
                ("F1", x1.loc[tr1.index], x1.loc[va1.index]),
            ):
                for clf in CLASSIFIERS:
                    fit_candidate(
                        fold=fold.fold, horizon=h, representation=rep, method="none", config={},
                        classifier_name=clf, selected_features=tuple(matrix_train.columns),
                        selector_fit_seconds=0.0, selector=None, x_train=matrix_train, y_train=y_train,
                        x_validation=matrix_val, y_validation=y_val, train_keys=train_digest,
                        validation_keys=val_digest, fitted_dir=fitted_dir, metrics_rows=metrics,
                        selections=selections, runtime_rows=runtimes,
                    )
            pca_tr, pca_va = pca.transform(x1.loc[tr1.index]), pca.transform(x1.loc[va1.index])
            for k in TOP_K:
                cols = [f"pc_{i + 1:02d}" for i in range(k)]
                for clf in CLASSIFIERS:
                    fit_candidate(
                        fold=fold.fold, horizon=h, representation="F5_PCA", method="pca",
                        config={"n_components": k}, classifier_name=clf, selected_features=cols,
                        selector_fit_seconds=pca_seconds, selector=pca,
                        x_train=pca_tr[cols], y_train=y_train, x_validation=pca_va[cols],
                        y_validation=y_val, train_keys=train_digest, validation_keys=val_digest,
                        fitted_dir=fitted_dir, metrics_rows=metrics, selections=selections,
                        runtime_rows=runtimes,
                    )

        # F2 shared MI ranking on the 10m target, then F3 target-specific ranks.
        target_rankings, selector_cache = {}, {}
        for selector_target in HORIZONS:
            tr, _, tr1, _ = splits[selector_target]
            y = tr1[f"y_{selector_target}m"].to_numpy(int)
            for method in ("mutual_information", "mrmr"):
                started = time.perf_counter()
                fitted = Selector(method, seed=SEED, top_k=len(c1.features), contract=c1).fit(
                    x1.loc[tr1.index], pd.Series(y, index=tr1.index)
                )
                seconds = time.perf_counter() - started
                selector_cache[(selector_target, method)] = (fitted, seconds)
                target_rankings[(selector_target, method)] = fitted.ranking_
                for k in TOP_K:
                    chosen = fitted.ranking_[:k]
                    for score_h in HORIZONS:
                        representations = []
                        if method == "mutual_information" and selector_target == 10:
                            representations.append("F2_MI_shared10")
                        if score_h == selector_target:
                            representations.append("F3_MI" if method == "mutual_information" else "F3_mRMR")
                        if not representations:
                            continue
                        _, _, train1h, val1h = splits[score_h]
                        tr_x = fitted.transform(x1.loc[train1h.index]).loc[:, list(chosen)]
                        va_x = fitted.transform(x1.loc[val1h.index]).loc[:, list(chosen)]
                        for rep in representations:
                            for clf in CLASSIFIERS:
                                fit_candidate(
                                fold=fold.fold, horizon=score_h, representation=rep, method=method,
                                config={"k": k, "selector_target_minutes": selector_target},
                                classifier_name=clf, selected_features=chosen, selector_fit_seconds=seconds,
                                selector=fitted, x_train=tr_x, y_train=train1h[f"y_{score_h}m"].to_numpy(int),
                                x_validation=va_x, y_validation=val1h[f"y_{score_h}m"].to_numpy(int),
                                train_keys=sample_key_digest(train1h), validation_keys=sample_key_digest(val1h),
                                fitted_dir=fitted_dir, metrics_rows=metrics, selections=selections,
                                runtime_rows=runtimes,
                                )

        # Remaining target-specific F3 methods. A failed/empty selector is
        # recorded explicitly as a blocked candidate, never patched with features.
        for h in HORIZONS:
            _, _, tr, va = splits[h]
            target = f"y_{h}m"
            ytr, yva = tr[target].to_numpy(int), va[target].to_numpy(int)
            configs = (
                *(("l1", {"C": c, "max_iter": 1000, "tol": 1e-8}) for c in (0.01, 0.1, 1.0)),
                *(("rfe", {"k": k, "C": 1.0}) for k in TOP_K),
                ("boruta", {"max_iter": 30, "n_estimators": 100}),
            )
            for method, config in configs:
                started = time.perf_counter()
                try:
                    selector = Selector(
                        method, seed=SEED, top_k=config.get("k"), C=config.get("C", 1.0),
                        max_iter=config.get("max_iter", 100), tol=config.get("tol", 1e-8),
                        contract=c1,
                    ).fit(x1.loc[tr.index], pd.Series(ytr, index=tr.index))
                    selector_seconds = time.perf_counter() - started
                    selected = selector.features_out_
                    transformed_train = selector.transform(x1.loc[tr.index])
                    transformed_val = selector.transform(x1.loc[va.index])
                    if not selected:
                        raise ValueError("Selector returned an empty confirmed support")
                except ValueError as error:
                    selector_seconds = time.perf_counter() - started
                    metrics.append({
                        "fold": fold.fold, "horizon_minutes": h, "representation": "F3_" + method,
                        "method": method, "configuration": json.dumps(config, sort_keys=True),
                        "classifier": None, "n_train": len(tr), "n_validation": len(va),
                        "train_key_sha256": sample_key_digest(tr),
                        "validation_key_sha256": sample_key_digest(va),
                        "n_features_or_components": 0, "selector_fit_seconds": selector_seconds,
                        "classifier_fit_seconds": 0.0, "status": "blocked", "blocker": str(error),
                    })
                    selections.append({
                        "fold": fold.fold, "horizon_minutes": h, "representation": "F3_" + method,
                        "method": method, "configuration": json.dumps(config, sort_keys=True),
                        "selected_features": "[]", "ranking": "[]",
                        "support_cardinality": 0, "status": "blocked",
                    })
                    runtimes.append({
                        "fold": fold.fold, "horizon_minutes": h, "method": method,
                        "configuration": json.dumps(config, sort_keys=True), "classifier": None,
                        "selector_fit_seconds": selector_seconds, "classifier_fit_seconds": 0.0,
                        "status": "blocked", "blocker": str(error),
                    })
                    save_checkpoints(output, metrics, selections, runtimes)
                    continue
                for clf in CLASSIFIERS:
                    fit_candidate(
                        fold=fold.fold, horizon=h, representation="F3_" + method, method=method,
                        config=config, classifier_name=clf, selected_features=selected,
                        selector_fit_seconds=selector_seconds, selector=selector,
                        x_train=transformed_train, y_train=ytr,
                        x_validation=transformed_val, y_validation=yva,
                        train_keys=sample_key_digest(tr), validation_keys=sample_key_digest(va),
                        fitted_dir=fitted_dir, metrics_rows=metrics, selections=selections,
                        runtime_rows=runtimes,
                    )

        # F4 is shared average of the three separately fitted MI rankings.
        f4_order, _ = average_normalized_rankings(
            {h: target_rankings[(h, "mutual_information")] for h in HORIZONS}, c1.features
        )
        for h in HORIZONS:
            tr, va, tr1, va1 = splits[h]
            ytr, yva = tr1[f"y_{h}m"].to_numpy(int), va1[f"y_{h}m"].to_numpy(int)
            for k in TOP_K:
                chosen = f4_order[:k]
                for clf in CLASSIFIERS:
                    fit_candidate(
                        fold=fold.fold, horizon=h, representation="F4_MI_average_rank", method="mutual_information",
                        config={"k": k, "shared": True}, classifier_name=clf,
                        selected_features=chosen, selector_fit_seconds=0.0, selector=None,
                        x_train=x1.loc[tr1.index, list(chosen)], y_train=ytr,
                        x_validation=x1.loc[va1.index, list(chosen)], y_validation=yva,
                        train_keys=sample_key_digest(tr1), validation_keys=sample_key_digest(va1),
                        fitted_dir=fitted_dir, metrics_rows=metrics, selections=selections,
                        runtime_rows=runtimes, ranking=f4_order,
                    )

        save_checkpoints(output, metrics, selections, runtimes)
        pd.DataFrame(pca_rows).to_csv(variance_path, index=False)
        (output / "split_digests.json").write_text(json.dumps(split_digests, indent=2), encoding="utf-8")

    build_summaries(output)
    fitted_artifacts = [
        {"path": p.name, "sha256": sha256(p)} for p in sorted(fitted_dir.glob("*.joblib"))
    ]
    fitted_manifest = {
        "protocol": "docs/feature-selection-screening-v1.md",
        "artifact_directory": str(fitted_dir.resolve()),
        "artifacts": fitted_artifacts,
        "metadata_sidecars": [
            {"path": p.name, "sha256": sha256(p)} for p in sorted(fitted_dir.glob("*.json"))
        ],
    }
    fitted_manifest_path = fitted_dir / "fitted_manifest.json"
    fitted_manifest_path.write_text(json.dumps(fitted_manifest, indent=2), encoding="utf-8")
    import importlib.metadata
    manifest = {
        "protocol": "docs/feature-selection-screening-v1.md",
        "f0_sha256": sha256(F0_PATH), "f1_sha256": sha256(F1_PATH),
        "f1_manifest_sha256": sha256(F1_MANIFEST), "seed": SEED,
        "python": sys.version, "platform": platform.platform(),
        "packages": {name: importlib.metadata.version(name) for name in (
            "numpy", "pandas", "scikit-learn", "xgboost", "scipy", "joblib"
        )},
        "n_metric_rows": len(metrics), "n_selection_rows": len(selections),
        "data_scope": "Jan-Apr internal train/validation only; no external OOF, May or June",
        "historical_b0_availability": "NOT_EVALUATED",
        "fitted_artifact_directory": str(fitted_dir.resolve()),
        "fitted_manifest_path": str(fitted_manifest_path.resolve()),
        "fitted_manifest_sha256": sha256(fitted_manifest_path),
        "fitted_artifacts": fitted_artifacts,
        "aggregate_artifacts": {},
    }
    for relative in (
        "REPORT.md", "metrics_by_candidate.csv", "selected_features_by_fold.csv",
        "selection_stability.csv", "selection_stability_pairwise.csv", "pca_explained_variance.csv",
        "candidate_choices_by_fold.json", "runtime.csv", "split_digests.json",
        "horizon_subset_comparison.csv", "figures/mcc_by_candidate.png",
        "figures/selection_frequency.png", "figures/pca_explained_variance.png",
        "figures/horizon_subset_comparison.png",
    ):
        artifact = output / relative
        if artifact.exists():
            manifest["aggregate_artifacts"][relative] = sha256(artifact)
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")


def build_summaries(output: Path):
    metrics = pd.read_csv(output / "metrics_by_candidate.csv")
    selections = pd.read_csv(output / "selected_features_by_fold.csv")
    selections["features_list"] = selections.selected_features.map(json.loads)
    selection_keys = ["fold", "horizon_minutes", "representation", "method", "configuration"]
    selections = selections.drop_duplicates(selection_keys).copy()
    stability = []
    pairwise_stability = []
    for (horizon, representation, method, config), group in selections.groupby(
        ["horizon_minutes", "representation", "method", "configuration"], sort=True
    ):
        supports = {row.fold: set(row.features_list) for _, row in group.iterrows()}
        folds = sorted(supports)
        pairwise = [jaccard(supports[a], supports[b]) for i, a in enumerate(folds) for b in folds[i + 1:]]
        for i, left in enumerate(folds):
            for right in folds[i + 1:]:
                pairwise_stability.append({
                    "horizon_minutes": horizon, "representation": representation,
                    "method": method, "configuration": config,
                    "fold_left": left, "fold_right": right,
                    "left_support": len(supports[left]), "right_support": len(supports[right]),
                    "intersection": len(supports[left] & supports[right]),
                    "union": len(supports[left] | supports[right]),
                    "jaccard": jaccard(supports[left], supports[right]),
                })
        union_features = sorted(set().union(*supports.values())) if supports else []
        defined_pairwise = [value for value in pairwise if value is not None]
        for feature in union_features:
            count = sum(feature in support for support in supports.values())
            stability.append({
                "horizon_minutes": horizon, "representation": representation,
                "method": method, "configuration": config, "feature": feature,
                "selected_fold_count": count,
                "selection_frequency": count / len(supports) if supports else 0.0,
                "cross_fold_mean_jaccard": float(np.mean(defined_pairwise)) if defined_pairwise else None,
                "n_folds": len(supports),
            })
    pd.DataFrame(stability).to_csv(output / "selection_stability.csv", index=False)
    pd.DataFrame(pairwise_stability).to_csv(output / "selection_stability_pairwise.csv", index=False)
    choices = []
    eligible = metrics.loc[(metrics.status == "ok") & metrics.validation_mcc.notna()].copy()
    if "selector_blocker" in eligible:
        eligible = eligible.loc[eligible.selector_blocker.isna()]
    eligible["candidate_id"] = (
        eligible.representation.astype(str) + "|" + eligible.method.astype(str)
        + "|" + eligible.configuration.astype(str)
    )
    for keys, group in eligible.groupby(["fold", "horizon_minutes", "classifier"]):
        best = group.sort_values(
            ["validation_mcc", "n_features_or_components", "candidate_id"],
            ascending=[False, True, True],
        ).iloc[0]
        choices.append({
            "fold": keys[0], "horizon_minutes": int(keys[1]), "representation": best.representation,
            "method": best.method, "classifier": keys[2],
            "configuration": best.configuration, "validation_mcc": float(best.validation_mcc),
        })
    (output / "candidate_choices_by_fold.json").write_text(json.dumps(choices, indent=2), encoding="utf-8")
    write_report(output, metrics, choices)
    plot_outputs(output, metrics, selections)


def write_report(output, metrics, choices):
    completed = metrics.loc[metrics.status == "ok"]
    blocked = metrics.loc[metrics.status == "blocked"]
    selector_blocked = metrics.loc[
        metrics.get("selector_blocker", pd.Series(index=metrics.index, dtype=object)).notna()
    ]
    unresolved_groups = selector_blocked.drop_duplicates(
        ["fold", "horizon_minutes", "representation", "configuration"]
    )
    folds = sorted(metrics.fold.dropna().unique())
    lines = [
        "# Task E1 — triagem interna de seleção de atributos", "",
        (f"Triagem exploratória de desenvolvimento com {len(folds)} blocos expansivos "
         f"({', '.join(folds)}) de janeiro a abril e validação interna cronológica."),
        "Não foram usados blocos OOF externos, maio, junho, bancos de origem, treinamento neural ou avaliação de PnL.",
        "A disponibilidade histórica dos rótulos B0 permanece `NOT_EVALUATED`. Os resultados não são confirmatórios.", "",
        (f"Resultados de classificadores: {len(completed)}; registros de candidatos bloqueados: {len(blocked)}; "
         f"seletores com bloqueio de convergência: {len(unresolved_groups)} "
         f"({len(selector_blocked)} linhas de classificador); "
         f"escolhas por fold: {len(choices)}."), "",
        "## Escolhas de candidatos por fold", "",
        "Ordenação por MCC de validação interna; empates favorecem menor dimensão e depois o identificador do candidato.", "",
        "| Fold | Horizonte (min) | Classificador | Representação | Método | Configuração | MCC de validação |",
        "| --- | ---: | --- | --- | --- | --- | ---: |",
    ]
    for item in choices:
        config = item["configuration"].replace("|", "\\|")
        lines.append(
            f"| {item['fold']} | {item['horizon_minutes']} | {item['classifier']} | "
            f"{item['representation']} | {item['method']} | `{config}` | {item['validation_mcc']:.4f} |"
        )
    if not blocked.empty:
        lines.extend(["", "## Candidatos bloqueados", ""])
        for _, row in blocked.iterrows():
            lines.append(
                f"- {row['fold']}, {int(row['horizon_minutes'])}m, {row['method']}, "
                f"`{row['configuration']}`: {row.get('blocker', 'unspecified')}"
            )
    if not unresolved_groups.empty:
        lines.extend([
            "", "## Seletores com decisão incompleta", "",
            "Boruta atingiu o limite fixo de 30 iterações com atributos ainda tentativos. "
            "As métricas abaixo foram calculadas usando somente os atributos confirmados; "
            "os tentativos não foram promovidos nem incluídos. Estes candidatos não participam "
            "das escolhas por MCC.",
        ])
        boruta_path = output / "boruta_features_by_fold.csv"
        boruta = pd.read_csv(boruta_path) if boruta_path.is_file() else pd.DataFrame()
        for _, row in unresolved_groups.iterrows():
            group = boruta.loc[(boruta.fold == row.fold)
                               & (boruta.horizon_minutes == row.horizon_minutes)] if not boruta.empty else pd.DataFrame()
            confirmed = int((group.status == "confirmed").sum()) if not group.empty else None
            tentative = int((group.status == "tentative").sum()) if not group.empty else None
            counts = f"{confirmed} confirmados, {tentative} tentativos" if confirmed is not None else "contagens em boruta_features_by_fold.csv"
            lines.append(f"- {row['fold']}, {int(row['horizon_minutes'])}m: {counts}.")
    lines.extend([
        "", "## Contagem e rastreabilidade", "",
        "Contagens e hashes das chaves por candidato estão em `metrics_by_candidate.csv` e `split_digests.json`.",
        "O manifesto registra os hashes das fontes F0/F1 e a proveniência dos folds.", "",
        "## Limites de interpretação", "",
        "A escolha é exploratória e não estabelece generalização ou rentabilidade em operações.",
        ("F2 compartilha o ranking MI do alvo de 10 minutos; F3 é específico por alvo; "
        "F4 usa a média dos rankings normalizados; F5 usa PCA sem alvo."),
        ("Os tempos de seletores compartilhados aparecem em cada candidato que os reutiliza e não devem ser somados. "
        "Em F4, o tempo zero não inclui os três ajustes MI reutilizados, cujos tempos constam em F3; "
        "o tempo da média dos rankings não foi medido separadamente."),
        ("O estado de convergência registrado para RFE cobre seu estimador final; "
        "as iterações intermediárias não foram registradas individualmente."),
        "Em F5, os classificadores recebem componentes já padronizados pelo PCA, sem segundo StandardScaler.",
        "Quando disponível, `boruta_features_by_fold.csv` registra atributos confirmados, rejeitados e tentativos.",
        "Os hashes das fontes e dos objetos ajustados estão em `manifest.json`.", "",
    ])
    (output / "REPORT.md").write_text("\n".join(lines), encoding="utf-8")
    write_executive_summary(output, metrics, choices, unresolved_groups)


def write_executive_summary(output, metrics, choices, unresolved_groups):
    baseline = metrics.loc[metrics.representation.isin(["F0", "F1"])].groupby(
        ["representation", "classifier"]
    ).validation_mcc.mean()
    choice_counts = pd.Series([item["representation"] for item in choices]).value_counts()
    lines = [
        "# Task E1 — resumo para apresentação", "",
        "## O protótipo", "",
        (f"Triagem interna de seleção de atributos e PCA, com 4 folds expansivos de janeiro a abril, "
         f"576 registros de classificação e {len(choices)} escolhas locais por fold/horizonte/modelo. "
         "Dois classificadores fixos foram usados: regressão logística e XGBoost."),
        "", "## O que os resultados mostram", "",
        "As escolhas locais variaram entre os folds. Nenhum seletor dominou toda a grade:", "",
        "| Representação escolhida | Escolhas (de 24) |",
        "| --- | ---: |",
    ]
    for representation, count in choice_counts.items():
        lines.append(f"| {representation} | {int(count)} |")
    lines.extend([
        "", "MCC médio de validação interna dos baselines (descrição agregada; sem teste inferencial):", "",
        "| Baseline | Regressão logística | XGBoost |",
        "| --- | ---: | ---: |",
        (f"| F0 (21 atributos) | {baseline.get(('F0', 'logreg'), float('nan')):.3f} | "
         f"{baseline.get(('F0', 'xgboost'), float('nan')):.3f} |"),
        (f"| F1 (51 atributos) | {baseline.get(('F1', 'logreg'), float('nan')):.3f} | "
         f"{baseline.get(('F1', 'xgboost'), float('nan')):.3f} |"),
        "",
        "## Limite importante observado", "",
        (f"Os {len(unresolved_groups)} ajustes Boruta terminaram o orçamento de 30 iterações com atributos "
         "tentativos. As métricas estão preservadas somente para o suporte confirmado; atributos tentativos "
         "não foram incluídos, e Boruta foi removido das escolhas locais."),
        "", "## Como apresentar", "",
        "Este é um protótipo de triagem em validação interna, não evidência confirmatória nem promessa de ganho. "
        "A disponibilidade histórica dos rótulos B0 permanece `NOT_EVALUATED`; não houve avaliação OOF externa, "
        "teste em maio/junho, PnL, treinamento neural ou implementação DAME.",
        "", "Para configurações, intervalos por fold, estabilidade, PCA, tempos e rastreabilidade, consulte `REPORT.md`.", "",
    ])
    (output / "RESUMO.md").write_text("\n".join(lines), encoding="utf-8")


def plot_outputs(output, metrics, selections):
    try:
        import matplotlib.pyplot as plt
    except ImportError as exc:
        raise RuntimeError("matplotlib is required to create the frozen E1 figures") from exc
    figures = output / "figures"
    figures.mkdir(exist_ok=True)
    valid = metrics.loc[metrics.status == "ok"].copy()
    def candidate_label(row):
        config = json.loads(row.configuration)
        representation = row.representation.replace("_MI_shared10", " MI 10m")
        representation = representation.replace("_MI_average_rank", " MI média")
        representation = representation.replace("_", " ")
        if "k" in config:
            representation += f" k={config['k']}"
        if "C" in config and row.method == "l1":
            representation += f" C={config['C']}"
        if "n_components" in config:
            representation += f" n={config['n_components']}"
        if "selector_target_minutes" in config and row.representation.startswith("F3"):
            representation += f" alvo={config['selector_target_minutes']}m"
        return representation

    valid["candidate"] = valid.apply(candidate_label, axis=1)
    fig, ax = plt.subplots(figsize=(12, max(7, valid.candidate.nunique() * 0.32)))
    valid.boxplot(column="validation_mcc", by="candidate", vert=False, ax=ax)
    fig.suptitle("")
    ax.set_title("MCC de validação interna por configuração\nDistribuição entre folds, horizontes e classificadores")
    ax.set_xlabel("MCC")
    ax.set_ylabel("")
    fig.tight_layout()
    fig.savefig(figures / "mcc_by_candidate.png", dpi=160)
    plt.close(fig)
    stability = pd.read_csv(output / "selection_stability.csv")
    selected_stability = stability.loc[
        stability.feature.str.startswith("x_") & ~stability.representation.isin(["F0", "F1", "F5_PCA"])
    ]
    selected_stability.groupby("feature").selection_frequency.mean().sort_values(
        ascending=False
    ).head(25).plot.bar(
        figsize=(11, 5)
    )
    plt.ylabel("Frequência média entre folds")
    plt.title("Frequência de seleção nos candidatos F2–F4")
    plt.tight_layout()
    plt.savefig(figures / "selection_frequency.png", dpi=160)
    plt.close()
    variance = pd.read_csv(output / "pca_explained_variance.csv")
    fig, ax = plt.subplots(figsize=(8, 5))
    for fold, group in variance.groupby("fold"):
        ax.plot(group.component, group.cumulative_explained_variance, label=fold)
    ax.set(xlabel="PCA components", ylabel="Cumulative explained variance", ylim=(0, 1.02))
    ax.legend()
    fig.tight_layout()
    fig.savefig(figures / "pca_explained_variance.png", dpi=160)
    plt.close(fig)
    overlap = selections.loc[selections.method.isin(
        ["mutual_information", "mrmr", "l1", "rfe", "boruta"]
    )].copy()
    overlap["comparison_config"] = overlap.configuration.map(
        lambda value: json.dumps(
            {k: v for k, v in json.loads(value).items() if k != "selector_target_minutes"},
            sort_keys=True,
        )
    )
    rows = []
    group_columns = ["fold", "representation", "method", "comparison_config"]
    for keys, group in overlap.groupby(group_columns):
        by_h = {int(r.horizon_minutes): set(r.features_list) for _, r in group.iterrows()}
        if set(by_h) == set(HORIZONS):
            rows.append({
                "fold": keys[0], "representation": keys[1], "method": keys[2],
                "configuration": keys[3], "5m_10m": jaccard(by_h[5], by_h[10]),
                "5m_15m": jaccard(by_h[5], by_h[15]),
                "10m_15m": jaccard(by_h[10], by_h[15]),
            })
    pd.DataFrame(rows).to_csv(output / "horizon_subset_comparison.csv", index=False)
    if rows:
        table = pd.DataFrame(rows)
        table = table.loc[table.representation.str.startswith("F3")]
        pairs = ["5m_10m", "5m_15m", "10m_15m"]
        averaged = table.groupby(["representation", "method", "configuration"], sort=True)[pairs].mean()
        labels = [candidate_label(pd.Series({"representation": rep, "method": method, "configuration": cfg}))
                  for rep, method, cfg in averaged.index]
        values = averaged.to_numpy(float)
        fig, ax = plt.subplots(figsize=(8, max(4, len(labels) * 0.38)))
        plot = ax.imshow(values, vmin=0, vmax=1, cmap="Blues", aspect="auto")
        ax.set_xticks(range(3), ["5m × 10m", "5m × 15m", "10m × 15m"])
        ax.set_yticks(range(len(labels)), labels)
        ax.set_title("Similaridade Jaccard entre horizontes — F3\nMédia dos folds disponíveis")
        for y in range(len(labels)):
            for x in range(3):
                value = values[y, x]
                ax.text(x, y, f"{value:.2f}" if np.isfinite(value) else "—", ha="center", va="center",
                        color="white" if np.isfinite(value) and value > 0.6 else "black")
        fig.colorbar(plot, ax=ax, label="Jaccard", fraction=0.046, pad=0.04)
        fig.tight_layout()
        fig.savefig(figures / "horizon_subset_comparison.png", dpi=160)
        plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    run(args.output.resolve())


if __name__ == "__main__":
    main()
