"""Frozen T01 B5 pilot: four arms, one seed per immutable local run."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import pandas as pd

from ensemble_learning.contracts import validate_sequence_frame
from ensemble_learning.feature_contract import F0_SHA256
from ensemble_learning.pairing import paired_metrics
from ensemble_learning.tracking import classification_metrics

ARMS = (
    ("IL_B5", "independent", ()),
    ("MTL_B5_B10", "mtl", (10,)),
    ("MTL_B5_B15", "mtl", (15,)),
    ("MTL_B5_B10_B15", "mtl", (10, 15)),
)
EXPECTED = {"fold01": 7858, "fold02": 10091, "fold03": 9029, "fold04": 8121}
METRICS = ("brier", "mcc", "log_loss", "macro_f1")


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def target_predictions(path, seed):
    manifest = json.loads((path / "manifest.json").read_text())
    if (
        manifest["data_sha256"] != F0_SHA256 or manifest["target_horizon"] != 5
        or manifest["seed"] != seed or manifest["test_june_accessed"] is not False
    ):
        raise ValueError("Run manifest does not match the frozen target protocol")
    frame = pd.read_parquet(path / "predictions.parquet")
    frame = frame.loc[frame.scale == "5m"].copy()
    if frame.groupby("fold").size().to_dict() != EXPECTED:
        raise ValueError("B5 prediction population differs from the A04 anchor counts")
    return frame


def summarize(reference, arm, name, seed):
    paired, _ = paired_metrics(reference, arm)
    records = []
    for period, selected in (
        ("development_oof_feb_apr", paired.fold != "fold04"),
        ("may_validation", paired.fold == "fold04"),
    ):
        group = paired.loc[selected]
        left = classification_metrics(group.y_true_left, group.p_up_left)
        right = classification_metrics(group.y_true_left, group.p_up_right)
        row = {"seed": seed, "arm": name, "period": period, "n": len(group)}
        for metric in METRICS:
            row[metric] = right[metric]
            row["delta_" + metric + "_vs_il"] = right[metric] - left[metric]
        records.append(row)
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshot", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, choices=(42, 43), required=True)
    args = parser.parse_args()
    from ensemble_learning.neural_training import run_neural_experiment

    if digest(args.snapshot) != F0_SHA256:
        parser.error("Snapshot differs from the authorized A04/F0 hash")
    frame = pd.read_csv(args.snapshot)
    dates = pd.to_datetime(frame.session_date, errors="raise")
    if set(dates.dt.year) != {2026} or set(dates.dt.month) != {1, 2, 3, 4, 5}:
        parser.error("Expected January-May 2026 only; June must remain reserved")
    frame = validate_sequence_frame(frame)
    args.output.mkdir(parents=True, exist_ok=False)
    outputs = {}
    records = []
    reference = None
    for name, strategy, auxiliary in ARMS:
        print(f"Starting {name}, seed {args.seed}", flush=True)
        path = run_neural_experiment(
            frame, architecture="gru", strategy=strategy, data_path=args.snapshot,
            results_root=args.output, experiment_id=name, seed=args.seed, device_name="cuda",
            epochs=5, patience=2, batch_size=256, hidden_size=32,
            learning_rate=0.001, weight_decay=0.0001, precision="fp32",
            target_horizon=5, auxiliary_horizons=auxiliary, refit_after_early_stopping=True,
            label_availability_policy="snapshot",  # frozen historical pilot replay
        )
        pred = target_predictions(path, args.seed)
        if reference is None:
            reference = pred
        records.extend(summarize(reference, pred, name, args.seed))
        outputs[name] = {"manifest_sha256": digest(path / "manifest.json"),
                         "predictions_sha256": digest(path / "predictions.parquet")}
        print(f"Completed {name}, seed {args.seed}", flush=True)
    pd.DataFrame(records).to_csv(args.output / "paired_summary.csv", index=False)
    (args.output / "pilot_manifest.json").write_text(json.dumps({
        "seed": args.seed, "snapshot_sha256": F0_SHA256, "target": 5,
        "test_june_accessed": False, "may_role": "separate development validation",
        "comparisons": "descriptive only", "runs": outputs,
    }, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
