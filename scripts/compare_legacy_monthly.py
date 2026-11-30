"""Compare legacy and monthly Logistic Regression on common Jan-May keys."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from ensemble_learning.pairing import KEYS
from ensemble_learning.tracking import classification_metrics

REQUIRED = [*KEYS, "y_true", "p_up"]
SNAPSHOT_SHA256 = "f9910726925950433c87ec8599f63ca5fa8726620aa28d2580b9dc7ade4069ff"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_predictions(path: Path, name: str) -> pd.DataFrame:
    frame = pd.read_parquet(path)
    missing = sorted(set(REQUIRED) - set(frame.columns))
    if missing:
        raise ValueError(f"{name}: missing prediction columns {missing}")
    frame = frame[REQUIRED].copy()
    frame["session_date"] = pd.to_datetime(frame.session_date, errors="raise").dt.strftime(
        "%Y-%m-%d"
    )
    if not frame.session_date.between("2026-01-01", "2026-05-31").all():
        raise ValueError(f"{name}: dates must be limited to Jan-May 2026; June is forbidden")
    frame["decision_time"] = pd.to_datetime(frame.decision_time, utc=True, errors="raise")
    if frame.duplicated(KEYS).any():
        raise ValueError(f"{name}: duplicate keys")
    if not frame.y_true.isin([0, 1]).all():
        raise ValueError(f"{name}: labels must be binary 0/1")
    probabilities = pd.to_numeric(frame.p_up, errors="raise").to_numpy(dtype=float)
    if not np.isfinite(probabilities).all() or ((probabilities < 0) | (probabilities > 1)).any():
        raise ValueError(f"{name}: probabilities must be finite and lie in [0,1]")
    frame["p_up"] = probabilities
    if not frame.fold.isin(["fold01", "fold02", "fold03", "fold04"]).all():
        raise ValueError(f"{name}: unexpected fold labels")
    return frame


def confusion_counts(truth: np.ndarray, prediction: np.ndarray) -> np.ndarray:
    return np.array(
        [
            np.count_nonzero((truth == 1) & (prediction == 1)),
            np.count_nonzero((truth == 0) & (prediction == 0)),
            np.count_nonzero((truth == 0) & (prediction == 1)),
            np.count_nonzero((truth == 1) & (prediction == 0)),
            len(truth),
        ],
        dtype=np.int64,
    )


def paired_session_bootstrap(
    paired: pd.DataFrame,
    *,
    iterations: int = 5000,
    seed: int = 42,
) -> list[dict]:
    """Bootstrap common-key monthly-minus-legacy MCC and accuracy by session."""
    rng = np.random.default_rng(seed)
    output = []
    paired = paired.copy()
    paired["period"] = np.where(paired.fold.eq("fold04"), "validation_may", "oof_feb_apr")
    grouping_specs = (
        ("period", ["period", "scale"]),
        ("fold", ["fold", "scale"]),
    )
    for level, group_columns in grouping_specs:
        for group_keys, group in paired.groupby(group_columns, sort=True):
            if level == "period":
                period, scale = group_keys
                fold = None
            else:
                fold, scale = group_keys
                period = "validation_may" if fold == "fold04" else "oof_feb_apr"
            sessions = np.array(sorted(group.session_date.unique()))
            if len(sessions) < 2:
                raise ValueError(f"Need at least two paired sessions for {level}/{group_keys}")
            by_session = []
            for session in sessions:
                rows = group.loc[group.session_date.eq(session)]
                truth = rows.y_true.to_numpy(dtype=int)
                pred_legacy = (rows.p_up_legacy.to_numpy(dtype=float) >= 0.5).astype(int)
                pred_monthly = (rows.p_up_monthly.to_numpy(dtype=float) >= 0.5).astype(int)
                by_session.append(
                    [
                        confusion_counts(truth, pred_legacy),
                        confusion_counts(truth, pred_monthly),
                    ]
                )
            values = np.asarray(by_session, dtype=np.int64)
            draws = rng.integers(0, len(sessions), size=(iterations, len(sessions)))
            sampled = values[draws].sum(axis=1)

            def scores(confusion):
                tp, tn, fp, fn, total = np.moveaxis(confusion, -1, 0)
                denom = np.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
                mcc = np.divide(
                    tp * tn - fp * fn, denom, out=np.zeros_like(denom, dtype=float), where=denom > 0
                )
                accuracy = np.divide(
                    tp + tn, total, out=np.zeros_like(total, dtype=float), where=total > 0
                )
                return mcc, accuracy

            legacy_counts = values[:, 0].sum(axis=0)
            monthly_counts = values[:, 1].sum(axis=0)
            legacy_mcc, legacy_accuracy = scores(legacy_counts)
            monthly_mcc, monthly_accuracy = scores(monthly_counts)
            boot_legacy_mcc, boot_legacy_accuracy = scores(sampled[:, 0])
            boot_monthly_mcc, boot_monthly_accuracy = scores(sampled[:, 1])
            for metric, old, new, boot_old, boot_new in (
                ("mcc", legacy_mcc, monthly_mcc, boot_legacy_mcc, boot_monthly_mcc),
                (
                    "accuracy",
                    legacy_accuracy,
                    monthly_accuracy,
                    boot_legacy_accuracy,
                    boot_monthly_accuracy,
                ),
            ):
                delta_draws = boot_new - boot_old
                output.append(
                    {
                        "summary_level": level,
                        "period": period,
                        "fold": fold,
                        "scale": scale,
                        "metric": metric,
                        "legacy_score": float(old),
                        "monthly_score": float(new),
                        "difference_monthly_minus_legacy": float(new - old),
                        "ci95_percentile_low": float(np.quantile(delta_draws, 0.025)),
                        "ci95_percentile_high": float(np.quantile(delta_draws, 0.975)),
                        "bootstrap_iterations": iterations,
                        "bootstrap_seed": seed,
                        "session_block_unit": "session_date; all instruments within a date resampled together",
                        "n": len(group),
                        "n_sessions": len(sessions),
                    }
                )
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--legacy", type=Path, required=True)
    parser.add_argument("--monthly", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--iterations", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.iterations < 1000:
        parser.error("At least 1000 paired session-bootstrap iterations are required")
    if args.output.exists():
        raise FileExistsError(args.output)
    old = load_predictions(args.legacy, "legacy")
    new = load_predictions(args.monthly, "monthly")
    merged = old.merge(
        new, on=KEYS, how="inner", suffixes=("_legacy", "_monthly"), validate="one_to_one"
    )
    if merged.empty:
        raise ValueError("No common keys")
    if not merged.y_true_legacy.eq(merged.y_true_monthly).all():
        raise ValueError("y_true disagrees on common keys; abort comparison")

    records = []
    populations = (
        ("legacy_full", "legacy", old, "y_true", "p_up"),
        ("monthly_full", "monthly", new, "y_true", "p_up"),
        ("common_keys", "legacy", merged, "y_true_legacy", "p_up_legacy"),
        ("common_keys", "monthly", merged, "y_true_monthly", "p_up_monthly"),
    )
    for population, model_name, frame, truth_column, probability_column in populations:
        for (fold, scale), group in frame.groupby(["fold", "scale"], sort=True):
            metrics = classification_metrics(group[truth_column], group[probability_column])
            records.append(
                {
                    "population": population,
                    "model": model_name,
                    "fold": fold,
                    "period": "validation_may" if fold == "fold04" else "oof_feb_apr",
                    "scale": scale,
                    "n": len(group),
                    "n_sessions": group.session_date.nunique(),
                    **metrics,
                }
            )
    bootstrap_rows = paired_session_bootstrap(
        merged.rename(
            columns={
                "y_true_legacy": "y_true",
                "p_up_legacy": "p_up_legacy",
                "p_up_monthly": "p_up_monthly",
            }
        ),
        iterations=args.iterations,
        seed=args.seed,
    )

    args.output.mkdir(parents=True)
    pd.DataFrame(records).to_csv(args.output / "legacy_monthly_metrics.csv", index=False)
    pd.DataFrame(bootstrap_rows).to_csv(args.output / "paired_session_bootstrap.csv", index=False)
    summary = {
        "legacy_rows": len(old),
        "monthly_rows": len(new),
        "common_rows": len(merged),
        "common_fraction_legacy": len(merged) / len(old),
        "common_fraction_monthly": len(merged) / len(new),
        "keys": KEYS,
        "y_true_equal_on_common_keys": True,
        "June_accessed": False,
        "date_bounds": {
            "legacy": [old.session_date.min(), old.session_date.max()],
            "monthly": [new.session_date.min(), new.session_date.max()],
            "common": [merged.session_date.min(), merged.session_date.max()],
        },
        "legacy_predictions_sha256": sha256(args.legacy),
        "monthly_predictions_sha256": sha256(args.monthly),
        "bootstrap": {
            "unit": "session_date",
            "iterations": args.iterations,
            "seed": args.seed,
            "interval": "paired percentile 95%; monthly minus legacy",
        },
        "populations": ["legacy_full", "monthly_full", "common_keys"],
        "interpretation": "Full-population metrics describe distinct supports. Common-key differences are observational and are not a causal protocol effect.",
    }
    (args.output / "manifest.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
