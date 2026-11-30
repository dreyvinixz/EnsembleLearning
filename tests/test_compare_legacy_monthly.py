import importlib.util
from pathlib import Path

import pandas as pd
import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "compare_legacy_monthly.py"
SPEC = importlib.util.spec_from_file_location("compare_legacy_monthly", SCRIPT)
assert SPEC and SPEC.loader
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


def test_paired_bootstrap_resamples_sessions_and_returns_mcc_accuracy():
    rows = []
    for fold, sessions in (
        ("fold01", ("2026-02-02", "2026-02-03")),
        ("fold04", ("2026-05-04", "2026-05-05")),
    ):
        for day in sessions:
            for scale in ("5m", "10m", "15m"):
                for index, truth in enumerate((0, 1)):
                    rows.append(
                        {
                            "instrument": "WINJ26",
                            "session_date": day,
                            "decision_time": pd.Timestamp(f"{day}T10:{index:02d}:00Z"),
                            "scale": scale,
                            "fold": fold,
                            "y_true": truth,
                            "p_up_legacy": 0.2 if truth == 0 else 0.8,
                            "p_up_monthly": 0.3 if truth == 0 else 0.7,
                        }
                    )
    result = MODULE.paired_session_bootstrap(pd.DataFrame(rows), iterations=1000, seed=42)
    assert len(result) == 24
    assert {row["metric"] for row in result} == {"mcc", "accuracy"}
    assert {row["period"] for row in result} == {"oof_feb_apr", "validation_may"}
    assert all(row["n_sessions"] == 2 for row in result)
    assert all(row["ci95_percentile_low"] <= row["ci95_percentile_high"] for row in result)


def test_load_predictions_rejects_june(tmp_path):
    frame = pd.DataFrame(
        [
            {
                "instrument": "WINQ26",
                "session_date": "2026-06-01",
                "decision_time": "2026-06-01T10:00:00-03:00",
                "scale": "5m",
                "fold": "fold04",
                "y_true": 1,
                "p_up": 0.6,
            }
        ]
    )
    path = tmp_path / "june.parquet"
    try:
        frame.to_parquet(path, index=False)
    except ImportError:
        pytest.skip("Parquet engine is unavailable")
    with pytest.raises(ValueError, match="June is forbidden"):
        MODULE.load_predictions(path, "synthetic")
