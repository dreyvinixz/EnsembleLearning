import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from audit_f1_coverage import stats, warmup_length


def test_weighted_slot_counts_and_warmup_are_distinct():
    frame = pd.DataFrame({"instrument": ["A"] * 4, "session_date": ["2026-01-02"] * 4,
                          "x_ema_distance_5": [np.nan, np.nan, 2.0, 3.0]})
    result = stats(frame, np.array([2, 3, 1, 0]), ["x_ema_distance_5"], {})[0]
    assert result["observed_positions"] == 6
    assert result["missing_feature"] == 5
    assert result["missing_minimum_warmup"] == 5
    assert result["missing_after_minimum_warmup"] == 0
    assert result["finite"] == 1
    assert result["zero_variance"]
    assert warmup_length("x_macd_signal") == 34
    assert warmup_length("x_return_1bar") is None
