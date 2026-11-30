import importlib.util
from pathlib import Path

import numpy as np


def _load_audit():
    path = Path(__file__).resolve().parents[1] / "scripts" / "audit_normalizer_impact.py"
    spec = importlib.util.spec_from_file_location("audit_normalizer_impact", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_session_bootstrap_is_paired_and_reports_corrected_minus_original():
    audit = _load_audit()
    y = np.tile([0, 1], 12)
    old = 1.0 - y
    corrected = y.astype(float)
    sessions = np.repeat([f"2026-02-{day:02d}" for day in range(1, 7)], 4)
    low, high, p = audit._session_bootstrap(y, old, corrected, sessions)
    assert low > 0
    assert low <= high
    assert 0 <= p <= 1


def test_holm_adjustment_is_monotone_in_sorted_raw_p_values():
    audit = _load_audit()
    adjusted = audit._holm([0.01, 0.04, 0.03])
    assert adjusted == [0.03, 0.06, 0.06]
