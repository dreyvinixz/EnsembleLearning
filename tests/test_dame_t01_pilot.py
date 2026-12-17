import pandas as pd
import pytest

from scripts.run_dame_t01_b5 import summarize


def test_pilot_reports_periods_separately_and_paired_brier():
    reference = pd.DataFrame({
        "instrument": ["WIN", "WIN"],
        "session_date": ["2026-02-02", "2026-05-04"],
        "decision_time": ["2026-02-02T13:00:00+00:00", "2026-05-04T13:00:00+00:00"],
        "scale": ["5m", "5m"],
        "fold": ["fold01", "fold04"],
        "y_true": [1, 0],
        "p_up": [0.5, 0.5],
    })
    arm = reference.assign(p_up=[0.8, 0.2])
    result = summarize(reference, arm, "MTL", 42)
    assert [row["period"] for row in result] == ["development_oof_feb_apr", "may_validation"]
    assert all(row["delta_brier_vs_il"] == pytest.approx(-0.21) for row in result)
    with pytest.raises(ValueError, match="populations differ"):
        summarize(reference, arm.iloc[:1], "MTL", 42)
