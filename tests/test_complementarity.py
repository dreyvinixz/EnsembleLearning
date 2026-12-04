"""Synthetic B01 numerical and alignment checks."""

import numpy as np
import pandas as pd
import pytest

from ensemble_learning.complementarity import (
    advantage,
    analyze,
    oracle,
    pair_metrics,
    validate_arrays,
)


def example():
    dates = ["2026-02-02", "2026-02-03", "2026-03-02", "2026-04-01"]
    a = pd.DataFrame({
        "anchor_index": range(4), "global_anchor_index": range(4), "instrument": "WIN",
        "session_date": dates, "decision_time": pd.to_datetime(
            [f"{date}T14:00:00Z" for date in dates], utc=True),
        "fold": ["fold01", "fold01", "fold02", "fold03"],
    })
    rng = np.random.default_rng(42)
    p = rng.random((4, 4, 2, 3, 2))
    avg = p.mean(axis=4)
    y = np.array([[0, 1, 1], [1, 0, 0], [0, 1, 0], [1, 0, 1]], dtype=np.uint8)
    return a, {"P": p, "P_avg": avg, "P_group": avg.mean(axis=1), "y_true": y}


def test_advantage_and_correctness():
    y = np.array([1, 0, 1, 0], dtype=float)
    il = np.array([.9, .2, .1, .8])
    mtl = np.array([.8, .7, .8, .6])
    d, delta = advantage(y, il, mtl)
    np.testing.assert_allclose(delta, 2 * d * (y - (il + mtl) / 2))
    result = pair_metrics(y, il, mtl)
    assert result["delta_mean"] == pytest.approx(result["mtl_brier"] - result["il_brier"])
    assert result["both_correct"] == .25
    assert result["il_only_correct"] == .25
    assert result["mtl_only_correct"] == .25
    assert result["double_fault"] == .25
    assert result["classification_disagreement"] == .5


def test_oracle_bounds():
    y = np.array([1, 0, 1, 0])
    il, mtl = np.array([.9, .1, .1, .9]), np.array([.1, .9, .9, .1])
    rows = {r["method"]: r for r in oracle(y, il, mtl, np.array(["a", "a", "b", "b"]))}
    assert rows["session_oracle"]["brier"] == pytest.approx(.01)
    assert rows["observation_oracle"]["brier"] <= rows["session_oracle"]["brier"]
    assert rows["session_oracle"]["brier"] <= rows["best_fixed"]["brier"]
    assert rows["session_oracle"]["gain_over_uniform"] == pytest.approx(.24)


def test_analysis_keeps_seeds_separate():
    anchors, arrays = example()
    validate_arrays(anchors, arrays, 4)
    comp, sessions, months, cross, oracles = analyze(anchors, arrays)
    assert len(comp) == 45
    assert set(comp.seed) == {"seed_average", "42", "43"}
    assert comp.n.eq(4).all()
    assert len(sessions) == 45 * 4
    assert len(months) == 45 * 3
    assert len(cross) == 45
    assert len(oracles) == 3 * 3 * 6


@pytest.mark.parametrize("damage", ["duplicate", "index", "may", "probability", "mean", "label"])
def test_alignment_rejects_damage(damage):
    a, arrays = example()
    if damage == "duplicate":
        a.loc[1, ["instrument", "session_date", "decision_time", "fold"]] = a.loc[
            0, ["instrument", "session_date", "decision_time", "fold"]]
    elif damage == "index":
        a.loc[1, "anchor_index"] = 3
    elif damage == "may":
        a.loc[3, "session_date"] = "2026-05-01"
    elif damage == "probability":
        arrays["P"][0, 0, 0, 0, 0] = np.nan
    elif damage == "mean":
        arrays["P_avg"][0, 0, 0, 0] = .99
    else:
        arrays["y_true"][0, 0] = 2
    with pytest.raises(ValueError):
        validate_arrays(a, arrays, 4)
