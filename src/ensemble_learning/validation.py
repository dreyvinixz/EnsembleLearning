"""Reusable fail-closed checks for preprocessing, splits, predictions, and MPGA."""
from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np
import pandas as pd

from ensemble_learning.contracts import latest_label_confirmation

REQUIRED_QUALITY_CHECKS = (
    "snapshot_correct", "june_absent", "temporal_partitions", "preprocessing_compatible",
    "checkpoint_compatible", "prediction_keys_complete_unique", "labels_match",
    "probabilities_finite", "feature_causality", "manifest_complete", "no_leakage_violation",
)


def validate_feature_allowlist(features: Sequence[str], authorized: Sequence[str]) -> None:
    """Require the exact ordered feature list recorded in the snapshot manifest."""
    if list(features) != list(authorized):
        raise ValueError("Feature list/order differs from the authorized snapshot manifest")
    forbidden_tokens = (
        "y_5m", "y_10m", "y_15m", "trend_mean", "label", "target", "b0_",
        "pivot", "future", "lead",
    )
    if any(any(token in name.lower() for token in forbidden_tokens) for name in features):
        raise ValueError("Target or retrospective feature is present in the model input list")


def validate_prediction_frame(
    frame: pd.DataFrame,
    *,
    key_columns: Sequence[str],
    probability_columns: Sequence[str],
    expected_rows: int | None = None,
) -> None:
    missing = (set(key_columns) | set(probability_columns)) - set(frame.columns)
    if missing:
        raise ValueError(f"Prediction artifact is missing columns: {sorted(missing)}")
    if frame[list(key_columns)].isna().any().any() or frame.duplicated(list(key_columns)).any():
        raise ValueError("Prediction keys must be populated and unique")
    if expected_rows is not None and len(frame) != expected_rows:
        raise ValueError(f"Prediction row count {len(frame)} differs from {expected_rows}")
    dates = pd.to_datetime(frame.session_date, errors="raise")
    if dates.max() > pd.Timestamp("2026-05-31"):
        raise ValueError("Reserved June or later observations are present")
    for column in probability_columns:
        values = frame[column].to_numpy(dtype=float)
        if not np.isfinite(values).all() or ((values < 0) | (values > 1)).any():
            raise ValueError(f"Invalid probabilities in {column}")


LABEL_AVAILABILITY_POLICIES = ("snapshot", "prior_session")


def unavailable_label_mask(training: pd.DataFrame, evaluation_cutoff, *, policy="snapshot"):
    """Select ineligible B0 rows without changing their historical metadata.

    prior_session is an explicitly simulated release policy, not observed
    publication. Use only for the audited retrospective session-local B0.
    """
    cutoff = pd.to_datetime(evaluation_cutoff, utc=True)
    if policy == "snapshot":
        return latest_label_confirmation(training).ge(cutoff)
    if policy != "prior_session":
        raise ValueError(f"Unknown label availability policy: {policy}")
    cutoff_date = cutoff.tz_convert("America/Sao_Paulo").date().isoformat()
    sessions = training.session_date.astype(str)
    if not sessions.str.fullmatch(r"\d{4}-\d{2}-\d{2}").all():
        raise ValueError("Expected exchange-local session dates")
    unavailable = sessions.ge(cutoff_date)
    for horizon in (5, 10, 15):
        labeled = training[f"y_{horizon}m"].notna()
        end = pd.to_datetime(training[f"label_info_end_{horizon}m"], utc=True, errors="raise")
        unavailable |= labeled & (end.isna() | end.ge(cutoff))
    return unavailable


def validate_label_availability(
    training: pd.DataFrame, evaluation_cutoff, *, horizons: Sequence[int] = (5, 10, 15),
    policy="snapshot",
) -> None:
    cutoff = pd.to_datetime(evaluation_cutoff, utc=True)
    if policy == "prior_session":
        if (training[[f"y_{h}m" for h in horizons]].notna().any(axis=1)
                & unavailable_label_mask(training, cutoff, policy=policy)).any():
            raise ValueError("Training contains labels outside eligible prior sessions")
        return
    if policy != "snapshot":
        raise ValueError(f"Unknown label availability policy: {policy}")
    for horizon in horizons:
        target = f"y_{horizon}m"
        known = f"label_known_at_{horizon}m"
        info_end = f"label_info_end_{horizon}m"
        if target not in training or known not in training or info_end not in training:
            raise ValueError(f"Missing label availability columns for {horizon}m")
        labeled = training[target].notna()
        known_at = pd.to_datetime(training.loc[labeled, known], utc=True, errors="raise")
        if not known_at.lt(cutoff).all():
            raise ValueError(f"Training contains {horizon}m labels unavailable at evaluation cutoff")
        information_end = pd.to_datetime(
            training.loc[labeled, info_end], utc=True, errors="raise"
        )
        if not information_end.lt(cutoff).all():
            raise ValueError(f"Training contains {horizon}m information overlapping evaluation cutoff")


def validate_oof_isolation(
    training: pd.DataFrame, evaluation: pd.DataFrame, *, cutoff_column: str = "decision_time"
) -> None:
    train_sessions = set(training.session_date.astype(str))
    eval_sessions = set(evaluation.session_date.astype(str))
    if train_sessions & eval_sessions:
        raise ValueError("An evaluation session appears in model training")
    cutoff = pd.to_datetime(evaluation[cutoff_column], utc=True).min()
    validate_label_availability(training, cutoff)
    available = pd.to_datetime(training.features_available_at, utc=True)
    if available.max() > cutoff:
        raise ValueError("Training contains a feature unavailable at the evaluation cutoff")


def quality_gate_records(
    model_id: str,
    evidence: Mapping[str, bool | None],
    *,
    artifact_reference: str,
    fold: str | None = None,
    horizon: str | None = None,
    seed: int | None = None,
) -> list[dict]:
    """Build explicit MPGA records; unknown evidence remains NOT_EVALUATED."""
    records = []
    for check_id in REQUIRED_QUALITY_CHECKS:
        value = evidence.get(check_id)
        if isinstance(value, np.bool_):
            value = bool(value)
        if value is True:
            status, reason = "PASS", "Evidence supports this required check."
        elif value is False:
            status, reason = "FAIL", "Evidence contradicts this required check."
        else:
            status, reason = "NOT_EVALUATED", "Required evidence is absent or insufficient."
        records.append({
            "check_id": check_id, "model_id": model_id, "fold": fold,
            "horizon": horizon, "seed": seed, "status": status,
            "evidence": value, "metric_value": None, "criterion": "Required evidence must be verified",
            "reason": reason, "artifact_reference": artifact_reference,
        })
    return records


def validate_quality_gate_records(records: Sequence[Mapping]) -> None:
    allowed = {"PASS", "WARNING", "FAIL", "NOT_EVALUATED"}
    required_fields = {
        "check_id", "model_id", "fold", "horizon", "seed", "status",
        "evidence", "metric_value", "criterion", "reason", "artifact_reference",
    }
    for record in records:
        if not required_fields.issubset(record) or record.get("status") not in allowed:
            raise ValueError("Malformed MPGA record")
        if record["status"] == "PASS" and record.get("evidence") is None:
            raise ValueError("Missing evidence cannot pass a quality gate")
