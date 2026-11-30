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
    return {"experiment": str(path), "rows": len(paired),
            "git_commit": manifest["git_commit"], "model": manifest.get("model"),
            "predictions_sha256": hashlib.sha256((path / "predictions.parquet").read_bytes()).hexdigest()}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--snapshot", type=Path, required=True)
    parser.add_argument("experiments", type=Path, nargs="+")
    args = parser.parse_args()
    expected = expected_predictions(args.snapshot)
    if len(expected) != 105297 or expected.duplicated(KEYS).any():
        raise ValueError("Unexpected number of evaluation keys")
    results = [validate_experiment(path, expected) for path in args.experiments]
    print(json.dumps({"snapshot_sha256": SHA256, "expected_predictions": len(expected),
                      "experiments": results}, indent=2))


if __name__ == "__main__":
    main()
