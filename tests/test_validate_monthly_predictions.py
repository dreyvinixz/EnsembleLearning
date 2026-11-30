import json

import pandas as pd
import pytest

from scripts.validate_monthly_predictions import SHA256, validate_experiment


def test_prediction_gate_rejects_label_disagreement(tmp_path):
    expected = pd.DataFrame({
        "instrument": ["WING26"], "session_date": ["2026-02-02"],
        "decision_time": ["2026-02-02T13:00:00Z"], "scale": ["5m"],
        "fold": ["fold01"], "y_true": [0], "p_up": [0.5],
    })
    predictions = expected.copy()
    predictions["y_true"] = 1
    predictions.to_parquet(tmp_path / "predictions.parquet")
    (tmp_path / "manifest.json").write_text(json.dumps({
        "data_sha256": SHA256, "test_june_accessed": False, "git_commit": "test",
    }))
    with pytest.raises(ValueError, match="Conflicting y_true"):
        validate_experiment(tmp_path, expected)
