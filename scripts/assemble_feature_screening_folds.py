"""Assemble E1 fold outputs into a new audited server directory without refitting."""
from __future__ import annotations

import argparse
import importlib.metadata
import json
import shutil
import subprocess
from pathlib import Path

import audit_feature_screening_results
import audit_feature_selection_screening
import joblib
import pandas as pd
import run_feature_selection_screening
from audit_feature_screening_results import audit_details
from audit_feature_selection_screening import audit, audit_grid, sha256
from run_feature_selection_screening import build_summaries, make_classical_model

CSV_FILES = ("metrics_by_candidate.csv", "selected_features_by_fold.csv", "runtime.csv",
             "pca_explained_variance.csv")
PINNED = {
    "f0_sha256": "f9910726925950433c87ec8599f63ca5fa8726620aa28d2580b9dc7ade4069ff",
    "f1_sha256": "ad690c5829ca412ef3468454847be5306576b80225dde968d90206dcd05b8294",
    "f1_manifest_sha256": "c8131f733f3b7201ff4a2421f155127ad606ab755338d19e4eb9b598cbc29cbf",
}
SINGLE_FOLD_WRAPPER_SHA256 = "4302b26b032d7888a9e599e34d5aac0a7aa9c78d53e22b05c92a709a121f8564"


def export_boruta_status(fitted_dir: Path, metrics: pd.DataFrame, output: Path) -> None:
    """Expose confirmed/rejected/tentative labels from the persisted fitted selectors."""
    rows, found = [], set()
    for sidecar in fitted_dir.glob("*.json"):
        if sidecar.name == "fitted_manifest.json":
            continue
        metadata = json.loads(sidecar.read_text(encoding="utf-8"))
        if metadata.get("method") != "boruta":
            continue
        fold, horizon = metadata["fold"], int(metadata["horizon_minutes"])
        key = (fold, horizon)
        if key in found:
            raise ValueError(f"Duplicate Boruta selector: {key}")
        found.add(key)
        selector = joblib.load(sidecar.with_suffix(".joblib"))
        groups = {"confirmed": set(selector.confirmed_), "rejected": set(selector.rejected_),
                  "tentative": set(selector.tentative_)}
        if (sum(len(group) for group in groups.values()) != len(selector.features_in)
                or set.union(*groups.values()) != set(selector.features_in)):
            raise ValueError(f"Invalid Boruta feature partition: {key}")
        for feature in selector.features_in:
            status = next(name for name, group in groups.items() if feature in group)
            rows.append({"fold": fold, "horizon_minutes": horizon, "feature": feature,
                         "status": status, "selector_object": sidecar.with_suffix(".joblib").name})
    candidates = metrics.loc[metrics.method == "boruta"]
    for (fold, horizon), group in candidates.groupby(["fold", "horizon_minutes"]):
        if (fold, int(horizon)) not in found:
            if set(group.status) != {"blocked"}:
                raise ValueError(f"Missing serialized Boruta selector: {fold}/{horizon}")
            rows.append({"fold": fold, "horizon_minutes": int(horizon), "feature": None,
                         "status": "blocked_no_serialized_selector", "selector_object": None})
    pd.DataFrame(rows, columns=["fold", "horizon_minutes", "feature", "status", "selector_object"]).to_csv(
        output / "boruta_features_by_fold.csv", index=False
    )


def assemble(original: Path, fold03: Path, fold04: Path, destination: Path, inputs: Path) -> None:
    sources = {"fold01": original.resolve(), "fold02": original.resolve(),
               "fold03": fold03.resolve(), "fold04": fold04.resolve()}
    destination, inputs = destination.resolve(), inputs.resolve()
    if len(set(sources.values())) != 3:
        raise ValueError("Original, fold03 and fold04 must be distinct sources")
    if destination.exists() or any(source == destination or source in destination.parents
                                   for source in sources.values()):
        raise ValueError("Destination must be new and outside source directories")
    commit = subprocess.check_output(["git", "-C", str(inputs), "rev-parse", "HEAD"], text=True).strip()
    if commit != "5d2654a1491d2e360755fb1586f24f4c8600c956":
        raise ValueError("Unexpected runner checkout commit")
    if subprocess.run(["git", "-C", str(inputs), "diff", "--quiet", "HEAD", "--",
                       "scripts/run_feature_selection_screening.py", "src/ensemble_learning"],
                      check=False).returncode != 0:
        raise ValueError("Runner or package source differs from the execution commit")
    wrapper_sha256 = sha256(inputs / "scripts/run_screening_single_fold.py")
    if wrapper_sha256 != SINGLE_FOLD_WRAPPER_SHA256:
        raise ValueError("Unexpected single-fold execution wrapper")
    for name, relative in (
        ("f0_sha256", "data/processed/win_2026_single_contract_sequence_jan_may_v1.csv"),
        ("f1_sha256", "data/processed/win_2026_single_contract_sequence_jan_may_f1_v2.csv"),
        ("f1_manifest_sha256", "reports/win_f1_v2/manifest.json"),
    ):
        if sha256(inputs / relative) != PINNED[name]:
            raise ValueError(f"Unauthorized source identity: {name}")
    snapshots = {}
    provenance = {}
    source_labels = {original.resolve(): "original", fold03.resolve(): "fold03", fold04.resolve(): "fold04"}
    for source in source_labels:
        snapshots[source] = {}
        provenance[str(source)] = {}
        source_names = (*CSV_FILES, "split_digests.json")
        if source != original.resolve():
            source_names = (*source_names, "manifest.json")
        for name in source_names:
            raw = (source / name).read_bytes()
            snapshots[source][name] = raw
            import hashlib
            provenance[str(source)][name] = hashlib.sha256(raw).hexdigest()
        if source != original.resolve():
            manifest_path = source / "manifest.json"
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            if any(manifest.get(key) != value for key, value in PINNED.items()):
                raise ValueError(f"Input hash mismatch in {source}")
            if manifest.get("seed") != 42 or manifest.get("protocol") != "docs/feature-selection-screening-v1.md":
                raise ValueError(f"Protocol or seed mismatch in {source}")
            versions = {name: importlib.metadata.version(name) for name in
                        ("numpy", "pandas", "scikit-learn", "xgboost", "scipy", "joblib")}
            if manifest.get("packages") != versions:
                raise ValueError(f"Package versions differ from running environment: {source}")
            for name, expected in manifest.get("aggregate_artifacts", {}).items():
                if sha256(source / name) != expected:
                    raise ValueError(f"Source aggregate hash mismatch: {source / name}")
            fitted_manifest = Path(manifest["fitted_manifest_path"])
            if sha256(fitted_manifest) != manifest["fitted_manifest_sha256"]:
                raise ValueError(f"Fitted manifest hash mismatch: {source}")
            for item in json.loads(fitted_manifest.read_text(encoding="utf-8"))["artifacts"]:
                if sha256(fitted_manifest.parent / item["path"]) != item["sha256"]:
                    raise ValueError(f"Fitted artifact hash mismatch: {item['path']}")
            provenance[str(source)]["manifest.json"] = sha256(manifest_path)

    import io
    frames = {}
    for name in CSV_FILES:
        parts = []
        for fold, source in sources.items():
            frame = pd.read_csv(io.BytesIO(snapshots[source][name]))
            part = frame.loc[frame.fold == fold].copy()
            if part.empty:
                raise ValueError(f"Missing {fold} in {source / name}")
            parts.append(part)
        frames[name] = pd.concat(parts, ignore_index=True)
    if "selector_blocker" not in frames["metrics_by_candidate.csv"]:
        frames["metrics_by_candidate.csv"]["selector_blocker"] = None
    metrics_frame = frames["metrics_by_candidate.csv"]
    if "selector_converged" in metrics_frame:
        unresolved = metrics_frame.selector_converged.eq(False) & metrics_frame.selector_blocker.isna()
        metrics_frame.loc[unresolved, "selector_blocker"] = (
            "selector_not_converged_within_budget; only confirmed support was scored; tentative features excluded"
        )
    failures = audit_grid(frames["metrics_by_candidate.csv"])
    if failures:
        raise ValueError("Incomplete candidate grid: " + "; ".join(failures[:10]))
    split_records = []
    for fold, source in sources.items():
        records = json.loads(snapshots[source]["split_digests.json"])
        selected = [record for record in records if record["fold"] == fold]
        if len(selected) != 3 or not all(record["f0_f1_keys_equal"] for record in selected):
            raise ValueError(f"Missing or mismatched split evidence for {fold}")
        for record in selected:
            group = frames["metrics_by_candidate.csv"].loc[
                (frames["metrics_by_candidate.csv"].fold == fold)
                & (frames["metrics_by_candidate.csv"].horizon_minutes == record["horizon_minutes"])
            ]
            for field in ("n_train", "n_validation", "train_key_sha256", "validation_key_sha256"):
                if group.empty or set(group[field]) != {record[field]}:
                    raise ValueError(f"Split evidence disagrees with metrics: {fold}/{field}")
        split_records.extend(selected)

    destination.mkdir(parents=True, exist_ok=False)
    snapshot_copies = []
    for source, files in snapshots.items():
        for name, raw in files.items():
            relative = Path("evidence") / "source_snapshots" / source_labels[source] / name
            snapshot_path = destination / relative
            snapshot_path.parent.mkdir(parents=True, exist_ok=True)
            snapshot_path.write_bytes(raw)
            snapshot_copies.append({"source": str(source), "path": relative.as_posix(),
                                    "sha256": provenance[str(source)][name]})
    fitted_dir = destination / "fitted"
    fitted_dir.mkdir()
    for fold, source in sources.items():
        for sidecar in (source / "fitted").glob("*.json"):
            if sidecar.name == "fitted_manifest.json":
                continue
            metadata = json.loads(sidecar.read_text(encoding="utf-8"))
            if metadata.get("fold") != fold:
                continue
            artifact = sidecar.with_suffix(".joblib")
            if not artifact.is_file():
                raise ValueError(f"Missing fitted object for {sidecar}")
            for path in (sidecar, artifact):
                target = fitted_dir / path.name
                if target.exists() and sha256(target) != sha256(path):
                    raise ValueError(f"Conflicting fitted object: {path.name}")
                shutil.copy2(path, target)
        if not any(json.loads(path.read_text(encoding="utf-8")).get("fold") == fold
                   for path in fitted_dir.glob("*.json")):
            raise ValueError(f"No fitted objects for {fold}")
    for name, frame in frames.items():
        frame.to_csv(destination / name, index=False)
    (destination / "split_digests.json").write_text(json.dumps(split_records, indent=2), encoding="utf-8")
    fitted_manifest = fitted_dir / "fitted_manifest.json"
    fitted_manifest.write_text(json.dumps({
        "artifact_directory": str(fitted_dir),
        "artifacts": [{"path": p.name, "sha256": sha256(p)} for p in sorted(fitted_dir.glob("*.joblib"))],
        "metadata_sidecars": [{"path": p.name, "sha256": sha256(p)} for p in sorted(fitted_dir.glob("*.json"))],
    }, indent=2), encoding="utf-8")
    export_boruta_status(fitted_dir, frames["metrics_by_candidate.csv"], destination)
    build_summaries(destination)
    manifest = {
        **PINNED, "protocol": "docs/feature-selection-screening-v1.md", "seed": 42,
        "execution_commit": commit,
        "single_fold_wrapper_sha256": wrapper_sha256,
        "consolidation_tool_sha256": {
            "assembly": sha256(Path(__file__)),
            "grid_audit": sha256(Path(audit_feature_selection_screening.__file__)),
            "detail_audit": sha256(Path(audit_feature_screening_results.__file__)),
            "summary_builder": sha256(Path(run_feature_selection_screening.__file__)),
            "execution_runner": sha256(inputs / "scripts/run_feature_selection_screening.py"),
        },
        "packages": {name: importlib.metadata.version(name) for name in
                     ("numpy", "pandas", "scikit-learn", "xgboost", "scipy", "joblib")},
        "classifier_parameters": {
            name: json.loads(json.dumps(make_classical_model(name, 42).get_params(deep=True), default=str))
            for name in ("logreg", "xgboost")
        },
        "pca_classifier_parameters": {
            name: json.loads(json.dumps(make_classical_model(name, 42)[-1].get_params(deep=True), default=str))
            for name in ("logreg", "xgboost")
        },
        "fold_sources": {fold: str(path) for fold, path in sources.items()},
        "server_output_directory": str(destination),
        "source_snapshot_hashes": provenance, "source_snapshot_copies": snapshot_copies,
        "candidate_blockers": (
            frames["metrics_by_candidate.csv"].loc[
                frames["metrics_by_candidate.csv"].get(
                    "selector_blocker", pd.Series(index=frames["metrics_by_candidate.csv"].index, dtype=object)
                ).notna(),
                ["fold", "horizon_minutes", "representation", "method", "configuration",
                 "selector_blocker"],
            ].drop_duplicates().to_dict("records")
        ),
        "fitted_manifest_path": str(fitted_manifest),
        "fitted_manifest_sha256": sha256(fitted_manifest),
        "historical_b0_availability": "NOT_EVALUATED",
        "aggregate_artifacts": {
            path.relative_to(destination).as_posix(): sha256(path)
            for path in sorted(destination.rglob("*"))
            if path.is_file() and fitted_dir not in path.parents
            and destination / "evidence" not in path.parents
            and path.name not in {"manifest.json", "audit.json"}
        },
    }
    (destination / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    result = audit(destination)
    (destination / "audit.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    if result["status"] != "PASS":
        raise ValueError(f"Assembled results failed audit: {result['failures']}")
    detail = audit_details(destination)
    (destination / "audit_details.json").write_text(json.dumps(detail, indent=2), encoding="utf-8")
    if detail["status"] != "PASS":
        raise ValueError(f"Assembled results failed detailed audit: {detail['failures']}")
    manifest["audit_artifacts"] = {
        name: sha256(destination / name) for name in ("audit.json", "audit_details.json")
    }
    (destination / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("original", type=Path)
    parser.add_argument("fold03", type=Path)
    parser.add_argument("fold04", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument("inputs", type=Path)
    args = parser.parse_args()
    assemble(args.original, args.fold03, args.fold04, args.destination, args.inputs)


if __name__ == "__main__":
    main()
