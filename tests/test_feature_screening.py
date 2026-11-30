from datetime import date, timedelta

import pandas as pd
import pytest

from ensemble_learning.feature_screening import (
    average_normalized_rankings,
    build_internal_folds,
    jaccard,
    sample_key_digest,
)


def development_context():
    rows = []
    current = date(2026, 1, 2)
    while current <= date(2026, 4, 30):
        if current.weekday() < 5:
            session = current.isoformat()
            decision = f"{session}T13:00:00+00:00"
            known = f"{session}T21:02:00+00:00"
            row = {
                "instrument": "SYNTH", "session_date": session,
                "decision_time": decision, "features_available_at": decision,
            }
            for horizon in (5, 10, 15):
                row[f"y_{horizon}m"] = current.day % 2
                row[f"label_info_start_{horizon}m"] = f"{session}T13:00:00+00:00"
                row[f"label_info_end_{horizon}m"] = f"{session}T21:01:00+00:00"
                row[f"label_known_at_{horizon}m"] = known
            rows.append(row)
        current += timedelta(days=1)
    return pd.DataFrame(rows)


def test_internal_folds_are_expanding_and_stop_at_april():
    folds = build_internal_folds(development_context())
    assert [fold.fold for fold in folds] == ["fold01", "fold02", "fold03", "fold04"]
    expected_last_months = [1, 2, 3, 4]
    for fold, month in zip(folds, expected_last_months, strict=True):
        assert pd.to_datetime(fold.allowed_context.session_date).dt.month.max() == month
        assert pd.to_datetime(fold.validation_context.session_date).dt.month.max() == month
        assert fold.validation_sessions[-1] <= "2026-04-30"
        assert fold.fit_context.session_date.max() < fold.validation_context.session_date.min()
        known = pd.to_datetime(
            fold.allowed_context[["label_known_at_5m", "label_known_at_10m",
                                  "label_known_at_15m"]].max(axis=1), utc=True
        )
        assert known.max() < fold.outer_cutoff


def test_may_is_rejected_from_internal_split_builder():
    data = development_context()
    row = data.iloc[[-1]].copy()
    row["session_date"] = "2026-05-04"
    with pytest.raises(ValueError, match="January-April"):
        build_internal_folds(pd.concat([data, row], ignore_index=True))


def test_f4_rank_average_and_ties_follow_canonical_order():
    canonical = ("x_a", "x_b", "x_c")
    rankings = {5: ("x_a", "x_b", "x_c"), 10: ("x_b", "x_a", "x_c"),
                15: ("x_b", "x_a", "x_c")}
    order, _scores = average_normalized_rankings(rankings, canonical)
    assert order == ("x_b", "x_a", "x_c")
    tied_order, tied = average_normalized_rankings(
        {5: ("x_a", "x_b", "x_c"), 10: ("x_b", "x_c", "x_a"),
         15: ("x_c", "x_a", "x_b")}, canonical
    )
    assert len(set(tied.values())) == 1
    assert tied_order == canonical


def test_sample_key_hash_ignores_row_order_and_jaccard_handles_empty_supports():
    data = pd.DataFrame({"instrument": ["B", "A"], "session_date": ["2026-01-02"] * 2,
                         "decision_time": ["2026-01-02T13:01:00Z", "2026-01-02T13:00:00Z"]})
    assert sample_key_digest(data) == sample_key_digest(data.iloc[::-1].reset_index(drop=True))
    assert jaccard(set(), set()) is None
    assert jaccard({"x_a"}, {"x_a", "x_b"}) == 0.5
