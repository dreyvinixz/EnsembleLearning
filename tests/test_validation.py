from datetime import UTC, datetime

import pandas as pd
import pytest

from ensemble_learning.validation import (
    quality_gate_records,
    validate_feature_allowlist,
    validate_label_availability,
    validate_oof_isolation,
    validate_prediction_frame,
    validate_quality_gate_records,
)


def test_feature_manifest_is_exact_ordered_allowlist():
    validate_feature_allowlist(["x_a", "x_b"], ["x_a", "x_b"])
    with pytest.raises(ValueError, match="Feature list/order"):
        validate_feature_allowlist(["x_b", "x_a"], ["x_a", "x_b"])
    with pytest.raises(ValueError, match="Target or retrospective"):
        validate_feature_allowlist(["x_a", "x_future_close"], ["x_a", "x_future_close"])


def test_prediction_validation_rejects_june_duplicates_and_invalid_probabilities():
    frame = pd.DataFrame({
        "instrument": ["WIN", "WIN"], "session_date": ["2026-05-29"] * 2,
        "decision_time": ["2026-05-29T13:00:00Z", "2026-05-29T13:01:00Z"],
        "p_up": [0.2, 0.8],
    })
    validate_prediction_frame(
        frame, key_columns=["instrument", "decision_time"], probability_columns=["p_up"],
    )
    june = frame.copy()
    june["session_date"] = "2026-06-01"
    with pytest.raises(ValueError, match="June"):
        validate_prediction_frame(june, key_columns=["instrument", "decision_time"], probability_columns=["p_up"])
    duplicate = pd.concat([frame, frame.iloc[[0]]], ignore_index=True)
    with pytest.raises(ValueError, match="unique"):
        validate_prediction_frame(duplicate, key_columns=["instrument", "decision_time"], probability_columns=["p_up"])


def test_label_availability_uses_strict_pre_cutoff_and_oof_session_isolation():
    timestamp = datetime(2026, 2, 1, 18, 2, tzinfo=UTC)
    training = pd.DataFrame({
        "session_date": ["2026-01-30"],
        "features_available_at": [pd.Timestamp("2026-01-30T18:00:00Z")],
    })
    for horizon in (5, 10, 15):
        training[f"y_{horizon}m"] = [1]
        training[f"label_known_at_{horizon}m"] = [timestamp]
        training[f"label_info_end_{horizon}m"] = [pd.Timestamp("2026-01-30T18:01:00Z")]
    validate_label_availability(training, pd.Timestamp("2026-02-02T09:00:00Z"))
    evaluation = pd.DataFrame({
        "session_date": ["2026-02-02"],
        "decision_time": [pd.Timestamp("2026-02-02T09:00:00Z")],
    })
    validate_oof_isolation(training, evaluation)
    training.loc[0, "label_known_at_5m"] = pd.Timestamp("2026-02-02T09:00:00Z")
    with pytest.raises(ValueError, match="unavailable"):
        validate_oof_isolation(training, evaluation)


def test_quality_gates_preserve_unknown_as_not_evaluated():
    records = quality_gate_records(
        "mlp-independent-seed42", {
            "snapshot_correct": True, "probabilities_finite": pd.Series([True]).all(),
            "feature_causality": None,
        },
        artifact_reference="manifest.json",
    )
    validate_quality_gate_records(records)
    statuses = {row["check_id"]: row["status"] for row in records}
    assert statuses["snapshot_correct"] == "PASS"
    assert statuses["probabilities_finite"] == "PASS"
    assert statuses["feature_causality"] == "NOT_EVALUATED"
    assert "FAIL" not in statuses.values()


def test_prior_session_policy_ignores_simulated_release_but_preserves_information_cutoff():
    from ensemble_learning.validation import unavailable_label_mask

    cutoff = pd.Timestamp("2026-02-02T13:00:00Z")
    frame = pd.DataFrame({
        "session_date": ["2026-01-30", "2026-02-02", "2026-01-30", "2026-01-30"],
    })
    for horizon in (5, 10, 15):
        frame[f"y_{horizon}m"] = 1
        frame[f"label_info_end_{horizon}m"] = pd.to_datetime([
            "2026-01-30T21:01:00Z", "2026-02-02T21:01:00Z",
            "2026-02-02T13:00:00Z", None,
        ], utc=True)
        # Deliberately late simulated release to distinguish the new policy.
        frame[f"label_known_at_{horizon}m"] = cutoff + pd.Timedelta(days=1)
    original = frame.copy(deep=True)
    mask = unavailable_label_mask(frame, cutoff, policy="prior_session")
    assert mask.tolist() == [False, True, True, True]
    assert unavailable_label_mask(frame, cutoff, policy="snapshot").all()
    validate_label_availability(frame.loc[~mask], cutoff, policy="prior_session")
    with pytest.raises(ValueError, match="prior sessions"):
        validate_label_availability(frame, cutoff, policy="prior_session")
    pd.testing.assert_frame_equal(frame, original)


def test_prior_session_uses_exchange_local_date_not_utc_date():
    from ensemble_learning.validation import unavailable_label_mask

    # 00:30 UTC is still 21:30 on February 1 in São Paulo.
    cutoff = pd.Timestamp("2026-02-02T00:30:00Z")
    frame = pd.DataFrame({"session_date": ["2026-02-01", "2026-01-30"]})
    for horizon in (5, 10, 15):
        frame[f"y_{horizon}m"] = 1
        frame[f"label_info_end_{horizon}m"] = pd.to_datetime(
            ["2026-02-01T21:01:00Z", "2026-01-30T21:01:00Z"]
        )
    assert unavailable_label_mask(frame, cutoff, policy="prior_session").tolist() == [True, False]
