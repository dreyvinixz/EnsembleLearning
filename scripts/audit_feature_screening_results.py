"""Check numeric metrics, selection supports and PCA records in E1 aggregates."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


def audit_metrics(metrics: pd.DataFrame) -> list[str]:
    errors = []
    ok = metrics.loc[metrics.status == "ok"]
    if ok.empty:
        return ["No successful classifier results"]
    fields = [f"{split}_{metric}" for split in ("train", "validation")
              for metric in ("mcc", "accuracy", "macro_f1", "brier", "log_loss")]
    for field in fields:
        if field not in ok or not np.isfinite(pd.to_numeric(ok[field], errors="coerce")).all():
            errors.append(f"Missing or non-finite metric: {field}")
            continue
        lower, upper = (-1.0, 1.0) if field.endswith("_mcc") else (0.0, None if field.endswith("_log_loss") else 1.0)
        if (ok[field] < lower - 1e-10).any() or (upper is not None and (ok[field] > upper + 1e-10).any()):
            errors.append(f"Metric outside valid range: {field}")
    if "generalization_gap_mcc" not in ok or not np.allclose(
        ok.generalization_gap_mcc, ok.train_mcc - ok.validation_mcc, atol=1e-10, rtol=0
    ):
        errors.append("MCC generalization gap disagrees with train minus validation")
    for field in ("n_train", "n_validation", "n_features_or_components"):
        if field not in ok or (pd.to_numeric(ok[field], errors="coerce") <= 0).any() or ok[field].isna().any():
            errors.append(f"Invalid count: {field}")
    for field in ("selector_fit_seconds", "classifier_fit_seconds"):
        if field not in ok or not np.isfinite(pd.to_numeric(ok[field], errors="coerce")).all() or (ok[field] < 0).any():
            errors.append(f"Invalid duration: {field}")
    return errors


def audit_details(output: Path, folds=("fold01", "fold02", "fold03", "fold04")) -> dict:
    metrics = pd.read_csv(output / "metrics_by_candidate.csv")
    selections = pd.read_csv(output / "selected_features_by_fold.csv")
    pca = pd.read_csv(output / "pca_explained_variance.csv")
    metrics = metrics.loc[metrics.fold.isin(folds)]
    selections = selections.loc[selections.fold.isin(folds)]
    pca = pca.loc[pca.fold.isin(folds)]
    errors = audit_metrics(metrics)
    keys = ["fold", "horizon_minutes", "representation", "method", "configuration"]
    supports = {}
    for _, row in selections.iterrows():
        key = tuple(row[column] for column in keys)
        try:
            features = tuple(json.loads(row.selected_features))
            if len(features) != len(set(features)) or len(features) != int(row.support_cardinality):
                errors.append(f"Invalid selected support: {key}")
            if key in supports and supports[key] != features:
                errors.append(f"Inconsistent repeated support: {key}")
            supports[key] = features
        except (TypeError, ValueError, json.JSONDecodeError):
            errors.append(f"Malformed selected support: {key}")
    for _, row in metrics.loc[metrics.status == "ok"].iterrows():
        key = tuple(row[column] for column in keys)
        if key not in supports or len(supports[key]) != row.n_features_or_components:
            errors.append(f"Support and metric cardinality differ: {key}")
    for representation in ("F2_MI_shared10", "F4_MI_average_rank"):
        shared = selections.loc[selections.representation == representation]
        for key, group in shared.groupby(["fold", "configuration"]):
            if group.horizon_minutes.nunique() != 3 or group.selected_features.nunique() != 1:
                errors.append(f"Shared support differs across horizons: {representation}/{key}")
    for fold in folds:
        group = pca.loc[pca.fold == fold].sort_values("component")
        if group.component.tolist() != list(range(1, 31)):
            errors.append(f"Missing PCA components: {fold}")
            continue
        ratios = group.explained_variance_ratio.to_numpy(float)
        cumulative = group.cumulative_explained_variance.to_numpy(float)
        if not np.isfinite(ratios).all() or (ratios < 0).any() or not np.allclose(np.cumsum(ratios), cumulative):
            errors.append(f"Invalid PCA explained variance: {fold}")
        try:
            if any(len(json.loads(value)) != 51 for value in group.loadings_json):
                errors.append(f"Invalid PCA loadings: {fold}")
        except (TypeError, ValueError, json.JSONDecodeError):
            errors.append(f"Malformed PCA loadings: {fold}")
    return {"status": "PASS" if not errors else "FAIL", "failures": errors}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    result = audit_details(args.output)
    print(json.dumps(result, indent=2))
    if result["status"] != "PASS":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
