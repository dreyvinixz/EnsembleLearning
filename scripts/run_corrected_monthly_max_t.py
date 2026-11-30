"""Run paired session max-T on the corrected 21-method monthly-v1 matrix."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import pandas as pd

from ensemble_learning.contracts import validate_sequence_frame

SNAPSHOT_SHA256 = "f9910726925950433c87ec8599f63ca5fa8726620aa28d2580b9dc7ade4069ff"
CLASSICAL = {
    "Majority": "majority",
    "LogisticRegression": "LR_42",
    "RandomForest": "random_forest",
    "HistGradientBoosting": "hist_gradient_boosting",
    "XGBoost": "xgboost",
}
ARCHITECTURES = ("mlp", "cnn1d", "lstm", "gru")
STRATEGIES = ("independent", "mtl")
SEEDS = (42, 43)
KEYS = ["instrument", "session_date", "decision_time", "scale", "fold"]
REQUIRED = [*KEYS, "y_true", "p_up"]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_snapshot(path: Path) -> str:
    observed = sha256(path)
    if observed != SNAPSHOT_SHA256:
        raise ValueError(f"Monthly snapshot SHA-256 mismatch: {observed}")
    frame = validate_sequence_frame(pd.read_csv(path))
    dates = frame.session_date.astype(str)
    if dates.min() < "2026-01-01" or dates.max() > "2026-05-31":
        raise ValueError("Snapshot must be Jan-May 2026 only; June is forbidden")
    return observed


def run(
    results_root: Path,
    corrected_root: Path,
    snapshot: Path,
    output: Path,
    *,
    iterations: int = 5000,
    seed: int = 42,
) -> Path:
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite {output}")
    if iterations < 1000:
        raise ValueError("At least 1,000 paired session-bootstrap iterations are required")
    snapshot_sha = load_snapshot(snapshot)
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from paired_session_max_t import align_methods, max_t_comparisons

    sources: dict[str, pd.DataFrame] = {}
    descriptors: dict[str, dict] = {}
    for method, run_name in CLASSICAL.items():
        run_dir = results_root / run_name
        manifest_path = run_dir / "manifest.json"
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest.get("data_sha256") != snapshot_sha:
            raise ValueError(f"{method}: classic baseline uses a different snapshot")
        if manifest.get("test_june_accessed", manifest.get("june_accessed")) is not False:
            raise ValueError(f"{method}: June exclusion is not verified")
        prediction_path = run_dir / "predictions.parquet"
        sources[method] = pd.read_parquet(prediction_path, columns=REQUIRED)
        descriptors[method] = {
            "state": "unchanged_classical_baseline",
            "run": run_name,
            "predictions_sha256": sha256(prediction_path),
            "manifest_sha256": sha256(manifest_path),
        }

    for architecture in ARCHITECTURES:
        for strategy in STRATEGIES:
            for neural_seed in SEEDS:
                run_name = None
                for original_manifest_path in sorted(results_root.glob("EXP_*/manifest.json")):
                    original_manifest = json.loads(
                        original_manifest_path.read_text(encoding="utf-8")
                    )
                    if (
                        original_manifest.get("architecture") == architecture
                        and original_manifest.get("strategy") == strategy
                        and original_manifest.get("seed") == neural_seed
                        and original_manifest.get(
                            "data_sha256", original_manifest.get("snapshot_sha256")
                        )
                        == snapshot_sha
                    ):
                        run_name = original_manifest_path.parent.name
                        break
                if run_name is None:
                    raise FileNotFoundError(
                        f"Missing original source run: {architecture}/{strategy}/{neural_seed}"
                    )
                original_manifest_path = results_root / run_name / "manifest.json"
                original_manifest = json.loads(original_manifest_path.read_text(encoding="utf-8"))
                if original_manifest.get("test_june_accessed") is not False:
                    raise ValueError(f"{run_name}: June exclusion is not verified")
                corrected_manifest_path = corrected_root / run_name / "manifest.json"
                corrected_manifest = json.loads(corrected_manifest_path.read_text(encoding="utf-8"))
                if corrected_manifest.get("snapshot_sha256") != snapshot_sha:
                    raise ValueError(f"{run_name}: recovered output uses a different snapshot")
                if corrected_manifest.get("test_june_accessed") is not False:
                    raise ValueError(f"{run_name}: recovered manifest does not exclude June")
                if corrected_manifest.get("trained") is not False:
                    raise ValueError(f"{run_name}: recovery output unexpectedly records training")
                prediction_path = corrected_root / run_name / "recovered.parquet"
                recovered = pd.read_parquet(prediction_path)
                required_recovered = set(
                    KEYS
                    + [
                        "y_true_original",
                        "y_true_recovered",
                        "p_old_reproduced",
                        "p_corrected",
                    ]
                )
                if required_recovered - set(recovered.columns):
                    raise ValueError(f"{run_name}: corrected predictions have an unexpected schema")
                if not recovered.y_true_original.equals(recovered.y_true_recovered):
                    raise ValueError(f"{run_name}: y_true changed during recovery")
                recovered = recovered[KEYS + ["y_true_recovered", "p_corrected"]].rename(
                    columns={"y_true_recovered": "y_true", "p_corrected": "p_up"}
                )
                method = f"{architecture.upper()}_{strategy.upper()}_seed{neural_seed}"
                sources[method] = recovered
                descriptors[method] = {
                    "state": "normalizer_corrected_recovered_checkpoint",
                    "run": run_name,
                    "recovered_predictions_sha256": sha256(prediction_path),
                    "recovery_manifest_sha256": sha256(corrected_manifest_path),
                    "original_manifest_sha256": sha256(original_manifest_path),
                }

    expected = len(CLASSICAL) + len(ARCHITECTURES) * len(STRATEGIES) * len(SEEDS)
    if len(sources) != expected or len(sources) != len(set(sources)):
        raise AssertionError(f"Expected {expected} unique methods; got {len(sources)}")
    aligned = align_methods(sources)
    result = max_t_comparisons(aligned, iterations=iterations, seed=seed)
    output.mkdir(parents=True, exist_ok=False)
    result_path = output / "paired_max_t_21_methods.csv"
    result.to_csv(result_path, index=False)
    manifest = {
        "status": "completed",
        "snapshot_sha256": snapshot_sha,
        "snapshot_path": str(snapshot.resolve()),
        "snapshot_date_range": ["2026-01-01", "2026-05-31"],
        "june_accessed": False,
        "source_results_root": str(results_root),
        "corrected_results_root": str(corrected_root),
        "method_count": len(aligned),
        "methods": descriptors,
        "periods": ["oof_feb_apr", "oof_mar_apr", "validation_may"],
        "iterations": iterations,
        "seed": seed,
        "metrics": ["MCC", "accuracy"],
        "threshold": 0.5,
        "unit": "session_date; all instruments on a sampled date remain together",
        "multiplicity": "95% max-absolute studentized paired-bootstrap deviation across pairwise method contrasts and metrics within each period/horizon family",
        "result_rows": len(result),
        "result_sha256": sha256(result_path),
        "contains_individual_predictions": False,
        "interpretation": "Exploratory method comparison; it does not test the causal effect of changing the monthly contract population.",
    }
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-root", type=Path, required=True)
    parser.add_argument("--corrected-root", type=Path, required=True)
    parser.add_argument("--snapshot", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--iterations", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    print(
        run(
            args.results_root,
            args.corrected_root,
            args.snapshot,
            args.output,
            iterations=args.iterations,
            seed=args.seed,
        )
    )


if __name__ == "__main__":
    main()
