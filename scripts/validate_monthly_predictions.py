"""Reject incomplete, mismatched, or non-development monthly predictions."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import pandas as pd

from ensemble_learning.contracts import feature_columns, validate_sequence_frame
from ensemble_learning.pairing import KEYS, paired_metrics
from ensemble_learning.sequences import build_causal_windows
from ensemble_learning.tracking import walk_forward_folds

SHA256 = "f9910726925950433c87ec8599f63ca5fa8726620aa28d2580b9dc7ade4069ff"
TARGETS = ["y_5m", "y_10m", "y_15m"]
CLASSICAL_MODELS = {"majority", "logreg", "random_forest", "hist_gradient_boosting", "xgboost"}
ARCHITECTURES = {"mlp", "cnn1d", "lstm", "gru"}
STRATEGIES = {"independent", "mtl"}
SEEDS = {42, 43}


def expected_predictions(snapshot: Path) -> pd.DataFrame:
    if hashlib.sha256(snapshot.read_bytes()).hexdigest() != SHA256:
        raise ValueError("Snapshot SHA-256 mismatch")
    frame = validate_sequence_frame(pd.read_csv(snapshot))
    if not frame.session_date.between("2026-01-01", "2026-05-31").all():
        raise ValueError("Snapshot contains dates outside January–May")
    result = []
    for fold in walk_forward_folds(frame):
        anchors = build_causal_windows(
            fold["oof"], feature_columns=feature_columns(frame), target_columns=TARGETS
        ).anchors
        for target in TARGETS:
            part = anchors[["instrument", "session_date", "decision_time", target]].copy()
            part = part.rename(columns={target: "y_true"})
            part["scale"] = target[2:]
            part["fold"] = fold["fold"]
            part["p_up"] = 0.5
            result.append(part)
    return pd.concat(result, ignore_index=True)


def validate_experiment(path: Path, expected: pd.DataFrame) -> dict:
    manifest = json.loads((path / "manifest.json").read_text(encoding="utf-8"))
    if manifest["data_sha256"] != SHA256 or manifest["test_june_accessed"] is not False:
        raise ValueError(f"Invalid data or test policy: {path}")
    predictions = pd.read_parquet(path / "predictions.parquet")
    if not predictions.session_date.astype(str).between("2026-02-01", "2026-05-31").all():
        raise ValueError(f"Invalid evaluation dates: {path}")
    paired, _ = paired_metrics(expected, predictions)
    return {
        "experiment": str(path),
        "rows": len(paired),
        "git_commit": manifest["git_commit"],
        "model": manifest.get("model"),
        "predictions_sha256": hashlib.sha256(
            (path / "predictions.parquet").read_bytes()
        ).hexdigest(),
    }


def validate_recovered_experiment(
    original_path: Path,
    corrected_path: Path,
    expected: pd.DataFrame,
) -> dict:
    original_manifest = json.loads((original_path / "manifest.json").read_text(encoding="utf-8"))
    corrected_manifest = json.loads((corrected_path / "manifest.json").read_text(encoding="utf-8"))
    if (
        original_manifest.get("data_sha256") != SHA256
        or original_manifest.get("test_june_accessed") is not False
    ):
        raise ValueError(f"Invalid original source manifest: {original_path}")
    if (
        corrected_manifest.get("snapshot_sha256") != SHA256
        or corrected_manifest.get("test_june_accessed") is not False
    ):
        raise ValueError(f"Invalid corrected source manifest: {corrected_path}")
    if corrected_manifest.get("trained") is not False:
        raise ValueError(f"Recovery must be inference-only: {corrected_path}")

    original = pd.read_parquet(original_path / "predictions.parquet")
    recovered = pd.read_parquet(corrected_path / "recovered.parquet")
    if len(recovered) != 105297 or corrected_manifest.get("prediction_rows") != 105297:
        raise ValueError(f"Unexpected recovered row count: {corrected_path}")
    if not {"y_true_original", "y_true_recovered", "p_old_reproduced", "p_corrected"}.issubset(
        recovered
    ):
        raise ValueError(f"Incomplete recovered prediction schema: {corrected_path}")
    if not recovered.y_true_original.equals(recovered.y_true_recovered):
        raise ValueError(f"Original and recovered labels differ: {corrected_path}")

    original_for_pairing = original[KEYS + ["y_true", "p_up"]]
    old_reproduced = recovered[KEYS + ["y_true_recovered", "p_old_reproduced"]].rename(
        columns={"y_true_recovered": "y_true", "p_old_reproduced": "p_up"}
    )
    old_pair, _ = paired_metrics(original_for_pairing, old_reproduced)
    if len(old_pair) != 105297:
        raise ValueError(f"Original reproduction is incomplete: {corrected_path}")
    old_error = old_pair.p_up_left.to_numpy() - old_pair.p_up_right.to_numpy()
    max_abs_error = float(abs(old_error).max())
    tolerance = float(corrected_manifest.get("tolerance", 1e-5))
    if max_abs_error > tolerance:
        raise ValueError(f"Recovered original probabilities exceed tolerance: {corrected_path}")

    corrected_for_pairing = recovered[KEYS + ["y_true_recovered", "p_corrected"]].rename(
        columns={"y_true_recovered": "y_true", "p_corrected": "p_up"}
    )
    paired, _ = paired_metrics(expected, corrected_for_pairing)
    if len(paired) != 105297:
        raise ValueError(
            f"Corrected predictions do not match the approved population: {corrected_path}"
        )
    return {
        "experiment": original_path.name,
        "architecture": original_manifest.get("architecture"),
        "strategy": original_manifest.get("strategy"),
        "seed": original_manifest.get("seed"),
        "rows": len(paired),
        "original_probability_reproduction_max_abs_error": max_abs_error,
        "tolerance": tolerance,
        "recovered_predictions_sha256": hashlib.sha256(
            (corrected_path / "recovered.parquet").read_bytes()
        ).hexdigest(),
        "corrected_manifest_sha256": hashlib.sha256(
            (corrected_path / "manifest.json").read_bytes()
        ).hexdigest(),
    }


def validate_full_matrix(
    snapshot: Path,
    classical_root: Path,
    original_neural_root: Path,
    corrected_neural_root: Path,
) -> dict:
    expected = expected_predictions(snapshot)
    if len(expected) != 105297 or expected.duplicated(KEYS).any():
        raise ValueError("Unexpected number of evaluation keys")

    classical_paths = {}
    for path in sorted(classical_root.iterdir()):
        manifest_path = path / "manifest.json"
        if not manifest_path.is_file():
            continue
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        model = manifest.get("model")
        if model in CLASSICAL_MODELS:
            if model in classical_paths:
                raise ValueError(f"Duplicate classical model: {model}")
            classical_paths[model] = path
    if set(classical_paths) != CLASSICAL_MODELS:
        raise ValueError(
            f"Classical matrix mismatch: expected {sorted(CLASSICAL_MODELS)}, got {sorted(classical_paths)}"
        )
    results = []
    for model in sorted(CLASSICAL_MODELS):
        results.append(validate_experiment(classical_paths[model], expected))

    originals = {}
    for manifest_path in sorted(original_neural_root.glob("EXP_*/manifest.json")):
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        identity = (manifest.get("architecture"), manifest.get("strategy"), manifest.get("seed"))
        if identity[0] in ARCHITECTURES and identity[1] in STRATEGIES and identity[2] in SEEDS:
            if identity in originals:
                raise ValueError(f"Duplicate original neural run: {identity}")
            originals[identity] = manifest_path.parent
    expected_neural = {
        (architecture, strategy, seed)
        for architecture in ARCHITECTURES
        for strategy in STRATEGIES
        for seed in SEEDS
    }
    if set(originals) != expected_neural:
        raise ValueError(
            f"Original neural matrix mismatch: missing={sorted(expected_neural - set(originals))}, "
            f"extra={sorted(set(originals) - expected_neural)}"
        )

    corrected = {}
    for manifest_path in sorted(corrected_neural_root.glob("EXP_*/manifest.json")):
        name = manifest_path.parent.name
        if name not in {path.name for path in originals.values()}:
            raise ValueError(f"Unexpected corrected run: {name}")
        original_manifest = json.loads(
            (original_neural_root / name / "manifest.json").read_text(encoding="utf-8")
        )
        identity = (
            original_manifest.get("architecture"),
            original_manifest.get("strategy"),
            original_manifest.get("seed"),
        )
        if identity in corrected:
            raise ValueError(f"Duplicate corrected neural run: {identity}")
        corrected[identity] = manifest_path.parent
    if set(corrected) != expected_neural:
        raise ValueError(
            f"Corrected neural matrix mismatch: missing={sorted(expected_neural - set(corrected))}, "
            f"extra={sorted(set(corrected) - expected_neural)}"
        )
    for identity in sorted(expected_neural):
        results.append(
            validate_recovered_experiment(originals[identity], corrected[identity], expected)
        )
    return {
        "snapshot_sha256": SHA256,
        "expected_predictions_per_experiment": len(expected),
        "classical_experiments": len(classical_paths),
        "corrected_neural_experiments": len(corrected),
        "experiment_count": len(results),
        "june_accessed": False,
        "experiments": results,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--snapshot", type=Path, required=True)
    parser.add_argument("--classical-root", type=Path)
    parser.add_argument("--original-neural-root", type=Path)
    parser.add_argument("--corrected-neural-root", type=Path)
    parser.add_argument("--output-json", type=Path)
    parser.add_argument("experiments", type=Path, nargs="*")
    args = parser.parse_args()
    if any((args.classical_root, args.original_neural_root, args.corrected_neural_root)):
        if not all((args.classical_root, args.original_neural_root, args.corrected_neural_root)):
            parser.error("All three matrix roots are required together")
        report = validate_full_matrix(
            args.snapshot,
            args.classical_root,
            args.original_neural_root,
            args.corrected_neural_root,
        )
        serialized = json.dumps(report, indent=2)
        if args.output_json:
            if args.output_json.exists():
                raise FileExistsError(args.output_json)
            args.output_json.parent.mkdir(parents=True, exist_ok=True)
            args.output_json.write_text(serialized + "\n", encoding="utf-8")
        print(serialized)
        return
    if not args.experiments:
        parser.error("Pass experiments or the three roots for full-matrix validation")
    expected = expected_predictions(args.snapshot)
    if len(expected) != 105297 or expected.duplicated(KEYS).any():
        raise ValueError("Unexpected number of evaluation keys")
    results = [validate_experiment(path, expected) for path in args.experiments]
    print(
        json.dumps(
            {
                "snapshot_sha256": SHA256,
                "expected_predictions": len(expected),
                "experiments": results,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
