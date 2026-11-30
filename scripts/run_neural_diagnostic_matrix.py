"""Run the frozen WIN monthly matrix to record per-epoch diagnostics.

This is a new diagnostic training run. It is separate from checkpoint recovery
and refuses to overwrite an output directory.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import pandas as pd

from ensemble_learning.contracts import validate_sequence_frame
from ensemble_learning.neural_training import run_neural_experiment

SNAPSHOT_SHA256 = "f9910726925950433c87ec8599f63ca5fa8726620aa28d2580b9dc7ade4069ff"
ARCHITECTURES = ("mlp", "cnn1d", "lstm", "gru")
STRATEGIES = ("independent", "mtl")
SEEDS = (42, 43)
FROZEN = {
    "precision": "fp32",
    "batch_size": 256,
    "epochs": 5,
    "patience": 2,
    "hidden_size": 32,
    "learning_rate": 0.001,
    "weight_decay": 0.0001,
    "window_minutes": 60,
    "min_observed": 48,
    "allow_tf32": False,
    "num_workers": 0,
    "compile_model": False,
    "refit_after_early_stopping": True,
}


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def run_matrix(snapshot: Path, output_root: Path, *, device: str = "cuda") -> Path:
    if output_root.exists():
        raise FileExistsError(f"Refusing to overwrite diagnostic results: {output_root}")
    observed_sha = file_sha256(snapshot)
    if observed_sha != SNAPSHOT_SHA256:
        raise ValueError(f"Snapshot SHA-256 mismatch: {observed_sha}")
    frame = validate_sequence_frame(pd.read_csv(snapshot))
    dates = frame.session_date.astype(str)
    if dates.min() < "2026-01-01" or dates.max() > "2026-05-31":
        raise ValueError("Diagnostic input must contain Jan-May only; June is forbidden")

    output_root.mkdir(parents=True, exist_ok=False)
    manifest_path = output_root / "matrix_manifest.json"
    manifest = {
        "purpose": "separate diagnostic training run; not checkpoint recovery",
        "snapshot_sha256": observed_sha,
        "snapshot_path": str(snapshot.resolve()),
        "date_min": dates.min(),
        "date_max": dates.max(),
        "june_accessed": False,
        "training_performed": True,
        "device": device,
        "architectures": list(ARCHITECTURES),
        "strategies": list(STRATEGIES),
        "seeds": list(SEEDS),
        "frozen_parameters": {**FROZEN, "device_name": device},
        "expected_runs": len(ARCHITECTURES) * len(STRATEGIES) * len(SEEDS),
        "completed_runs": [],
        "failed_run": None,
        "status": "running",
    }
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    for architecture in ARCHITECTURES:
        for strategy in STRATEGIES:
            for seed in SEEDS:
                experiment_id = f"DIAG_{architecture.upper()}_{strategy.upper()}_{seed}"
                try:
                    run_dir = run_neural_experiment(
                        frame,
                        architecture=architecture,
                        strategy=strategy,
                        data_path=snapshot,
                        results_root=output_root,
                        seed=seed,
                        experiment_id=experiment_id,
                        device_name=device,
                        hidden_size=FROZEN["hidden_size"],
                        epochs=FROZEN["epochs"],
                        patience=FROZEN["patience"],
                        batch_size=FROZEN["batch_size"],
                        learning_rate=FROZEN["learning_rate"],
                        weight_decay=FROZEN["weight_decay"],
                        precision=FROZEN["precision"],
                        num_workers=FROZEN["num_workers"],
                        compile_model=FROZEN["compile_model"],
                        allow_tf32=FROZEN["allow_tf32"],
                        window_minutes=FROZEN["window_minutes"],
                        min_observed=FROZEN["min_observed"],
                        refit_after_early_stopping=FROZEN["refit_after_early_stopping"],
                    )
                    manifest["completed_runs"].append(
                        {
                            "experiment_id": experiment_id,
                            "run_dir": run_dir.name,
                            "training_history_sha256": file_sha256(
                                run_dir / "training_history.csv"
                            ),
                            "training_summary_sha256": file_sha256(
                                run_dir / "training_summary.json"
                            ),
                            "manifest_sha256": file_sha256(run_dir / "manifest.json"),
                            "prediction_rows": int(
                                pd.read_parquet(
                                    run_dir / "predictions.parquet", columns=["y_true"]
                                ).shape[0]
                            ),
                        }
                    )
                except Exception as exc:
                    manifest["failed_run"] = {"experiment_id": experiment_id, "error": repr(exc)}
                    manifest["status"] = "failed"
                    manifest_path.write_text(
                        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
                    )
                    raise
                manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    manifest["status"] = "completed"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return output_root


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshot", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    print(run_matrix(args.snapshot, args.output_root, device=args.device))


if __name__ == "__main__":
    main()
