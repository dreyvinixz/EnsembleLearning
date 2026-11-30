"""Read-only completeness checks for the Task E1 screening aggregates."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import pandas as pd

EXPECTED = {
    "F0": ("none", 1), "F1": ("none", 1),
    "F2_MI_shared10": ("mutual_information", 3), "F3_MI": ("mutual_information", 3),
    "F3_mRMR": ("mrmr", 3), "F3_l1": ("l1", 3), "F3_rfe": ("rfe", 3),
    "F3_boruta": ("boruta", 1), "F4_MI_average_rank": ("mutual_information", 3),
    "F5_PCA": ("pca", 3),
}
REQUIRED = (
    "REPORT.md", "RESUMO.md", "manifest.json", "metrics_by_candidate.csv", "selected_features_by_fold.csv",
    "selection_stability.csv", "pca_explained_variance.csv", "candidate_choices_by_fold.json",
    "runtime.csv", "figures/mcc_by_candidate.png", "figures/selection_frequency.png",
    "figures/pca_explained_variance.png", "figures/horizon_subset_comparison.png",
)


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def expected_configurations(representation: str, horizon: int) -> list[dict]:
    if representation in {"F0", "F1"}:
        return [{}]
    if representation == "F2_MI_shared10":
        return [{"k": k, "selector_target_minutes": 10} for k in (10, 21, 30)]
    if representation in {"F3_MI", "F3_mRMR"}:
        return [{"k": k, "selector_target_minutes": horizon} for k in (10, 21, 30)]
    if representation == "F3_l1":
        return [{"C": c, "max_iter": 1000, "tol": 1e-8} for c in (0.01, 0.1, 1.0)]
    if representation == "F3_rfe":
        return [{"k": k, "C": 1.0} for k in (10, 21, 30)]
    if representation == "F3_boruta":
        return [{"max_iter": 30, "n_estimators": 100}]
    if representation == "F4_MI_average_rank":
        return [{"k": k, "shared": True} for k in (10, 21, 30)]
    if representation == "F5_PCA":
        return [{"n_components": k} for k in (10, 21, 30)]
    raise ValueError(f"Unknown representation: {representation}")


def audit_grid(metrics: pd.DataFrame, folds=("fold01", "fold02", "fold03", "fold04")) -> list[str]:
    failures = []
    for fold in folds:
        for horizon in (5, 10, 15):
            group = metrics.loc[(metrics.fold == fold) & (metrics.horizon_minutes == horizon)]
            for key in ("n_train", "n_validation", "train_key_sha256", "validation_key_sha256"):
                if group.empty or group[key].nunique(dropna=False) != 1:
                    failures.append(f"{fold}/{horizon}: inconsistent {key}")
            for representation, (method, configs) in EXPECTED.items():
                rows = group.loc[(group.representation == representation) & (group.method == method)]
                if rows.configuration.nunique() != configs:
                    failures.append(f"{fold}/{horizon}/{representation}: expected {configs} configurations")
                try:
                    actual = {json.dumps(json.loads(config), sort_keys=True) for config in rows.configuration}
                    expected = {json.dumps(config, sort_keys=True)
                                for config in expected_configurations(representation, horizon)}
                    if actual != expected:
                        failures.append(f"{fold}/{horizon}/{representation}: configuration values differ")
                except (TypeError, ValueError, json.JSONDecodeError):
                    failures.append(f"{fold}/{horizon}/{representation}: malformed configuration")
                for config, candidate in rows.groupby("configuration"):
                    if set(candidate.status) == {"blocked"}:
                        if len(candidate) != 1:
                            failures.append(f"{fold}/{horizon}/{representation}/{config}: duplicate blockers")
                        if "blocker" not in candidate or candidate.blocker.isna().any():
                            failures.append(f"{fold}/{horizon}/{representation}/{config}: missing blocker")
                    elif (len(candidate) != 2 or set(candidate.classifier) != {"logreg", "xgboost"}
                          or set(candidate.status) != {"ok"}):
                        failures.append(f"{fold}/{horizon}/{representation}/{config}: incomplete classifiers")
    return failures


def audit(output: Path) -> dict:
    missing = [name for name in REQUIRED if not (output / name).is_file()]
    if missing:
        return {"status": "INCOMPLETE", "missing_files": missing, "failures": []}
    metrics = pd.read_csv(output / "metrics_by_candidate.csv")
    failures = audit_grid(metrics)
    if "selector_converged" in metrics:
        unresolved = metrics.selector_converged.eq(False)
        if unresolved.any():
            if "selector_blocker" not in metrics or metrics.loc[unresolved, "selector_blocker"].isna().any():
                failures.append("non-converged selector rows lack an explicit candidate blocker")
    manifest = json.loads((output / "manifest.json").read_text(encoding="utf-8"))
    hashes = {**manifest.get("aggregate_artifacts", {}), **manifest.get("audit_artifacts", {})}
    for relative, expected in hashes.items():
        path = output / relative
        if not path.is_file() or sha256(path) != expected:
            failures.append(f"aggregate hash mismatch: {relative}")
    for item in manifest.get("source_snapshot_copies", []):
        path = output / item["path"]
        if not path.is_file() or sha256(path) != item["sha256"]:
            failures.append(f"source snapshot copy missing or hash mismatch: {item['path']}")
    fitted_manifest = Path(manifest.get("fitted_manifest_path", ""))
    if not fitted_manifest.is_file() or sha256(fitted_manifest) != manifest.get("fitted_manifest_sha256"):
        failures.append("fitted manifest missing or hash mismatch on this host")
    else:
        fitted = json.loads(fitted_manifest.read_text(encoding="utf-8"))
        for item in fitted.get("artifacts", []) + fitted.get("metadata_sidecars", []):
            path = fitted_manifest.parent / item["path"]
            if not path.is_file() or sha256(path) != item["sha256"]:
                failures.append(f"fitted artifact hash mismatch: {item['path']}")
    return {"status": "PASS" if not failures else "FAIL", "rows": len(metrics),
            "failures": failures, "missing_files": []}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    result = audit(args.output)
    print(json.dumps(result, indent=2))
    if result["status"] != "PASS":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
