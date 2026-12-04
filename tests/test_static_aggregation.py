import json

import numpy as np
import pandas as pd
import pytest

from ensemble_learning import static_aggregation as sa
from ensemble_learning.predictive_tensor import sha256
from ensemble_learning.static_aggregation_report import (
    KEYS,
    construct_new,
    expected_panel,
    load_archive,
    metric_summary,
)


def test_hard_vote_retains_tie_score_and_scores_majority_class():
    p = np.array([[0.5, 0.5, 0.6, 0.9, 0.1, 0.4, 0.3, 0.1],
                  [0.5, 0.5, 0.6, 0.9, 0.6, 0.4, 0.3, 0.1]])
    score, classes = sa.hard_vote(p)
    np.testing.assert_array_equal(score, [0.5, 0.625])
    np.testing.assert_array_equal(classes, [0, 1])
    rows = pd.concat([pd.DataFrame({"fold": "fold02", "method": "hard_vote", "horizon": h,
                                    "y_true": [0, 1], "p_up": score, "y_pred": classes})
                      for h in ("5m", "10m", "15m")], ignore_index=True)
    result = next(r for r in metric_summary(rows) if r["horizon"] == "macro")
    assert result["accuracy"] == result["macro_f1"] == result["mcc"] == 1
    assert result["brier"] == pytest.approx((0.5**2 + (1 - 0.625)**2) / 2)


def test_uniform_soft_matches_two_group_convention_and_selection_ties():
    cube = np.random.default_rng(14).uniform(0, 1, (25, 4, 2))
    np.testing.assert_allclose(sa.soft_vote(cube.reshape(-1, 8)), cube.mean(axis=1).mean(axis=1),
                               atol=2e-15, rtol=0)
    tied = np.full((3, 8), 0.25)
    assert sa.best_expert(tied, [1, 0, 1])[0] == 0


def test_static_simplex_optimizes_known_brier_solution_deterministically():
    p = np.tile([0.1, 0.9] * 4, (10, 1))
    y = np.arange(10) < 7
    fitted = sa.fit_static(p, y)
    repeated = sa.fit_static(p, y)
    np.testing.assert_array_equal(fitted.weights, repeated.weights)
    np.testing.assert_allclose(sa.static_predict(p, fitted.weights), 0.7, atol=1e-10, rtol=0)
    assert fitted.brier == pytest.approx(0.21)
    assert fitted.status == 0 and fitted.sum_error <= sa.SUM_TOL
    assert fitted.optimality_gap <= sa.GAP_TOL and fitted.objective_error <= sa.LOSS_TOL
    with pytest.raises(ValueError, match="outside the simplex"):
        sa.static_predict(p, np.full(8, 0.1))


def test_projection_oracles_are_nested_and_use_realized_labels():
    p = np.array([[0.0, 0.1, 0.2, 0.2, 0.9, 1.0, 0.7, 0.6],
                  [0.2, 0.3, 0.5, 0.6, 0.8, 0.7, 0.5, 0.9]])
    groups = p.reshape(-1, 4, 2).mean(axis=1)
    y = np.array([1, 0])
    group, expert = sa.retrospective_projection(p, groups, y)
    np.testing.assert_array_equal(expert, [1.0, 0.2])
    np.testing.assert_array_equal(group, [groups[0].max(), groups[1].min()])
    assert ((expert-y)**2 < (group-y)**2).all()
    grid = np.linspace(0, 1, 1001)
    np.testing.assert_allclose((expert-y)**2, np.min(
        (p.min(axis=1)[:, None] * grid + p.max(axis=1)[:, None] * (1-grid) - y[:, None])**2,
        axis=1), atol=1e-14, rtol=0)


@pytest.fixture
def sample():
    days = ["2026-02-02", "2026-02-03", "2026-03-02", "2026-04-01"]
    days = np.repeat(days, 4)
    anchors = pd.DataFrame({
        "anchor_index": np.arange(len(days)), "instrument": ["WINJ26"] * len(days),
        "session_date": days, "fold": np.repeat(["fold01", "fold02", "fold03"], [8, 4, 4]),
        "decision_time": pd.to_datetime([d + "T13:00Z" for d in days]) +
        pd.to_timedelta(np.tile(range(4), 4), unit="min"),
    })
    p = np.random.default_rng(123).uniform(size=(len(anchors), 4, 2, 3))
    y = np.random.default_rng(11).integers(0, 2, size=(len(anchors), 3), dtype="uint8")
    schedule = [
        {"fold": "fold02", "train_sessions": ["2026-02-02", "2026-02-03"],
         "evaluation_sessions": ["2026-03-02"], "n_evaluation": 4},
        {"fold": "fold03", "train_sessions": ["2026-02-02", "2026-02-03", "2026-03-02"],
         "evaluation_sessions": ["2026-04-01"], "n_evaluation": 4},
    ]
    return anchors, {"P_avg": p, "P_group": p.mean(axis=1), "y_true": y}, schedule


@pytest.mark.parametrize("changed_fold", ("fold02", "fold03"))
def test_label_perturbation_does_not_change_same_fold_aggregators(sample, changed_fold):
    anchors, arrays, schedule = sample
    original_panel = expected_panel(anchors, arrays["y_true"], schedule)
    a, weights_a, _, _, _, _ = construct_new(anchors, arrays, schedule, original_panel)
    changed = arrays["y_true"].copy()
    changed[anchors.fold.eq(changed_fold)] ^= 1
    updated_panel = expected_panel(anchors, changed, schedule)
    b, weights_b, _, _, _, _ = construct_new(anchors, arrays | {"y_true": changed}, schedule, updated_panel)
    for old, new in zip(a, b, strict=True):
        if old.fold.eq(changed_fold).all():
            pd.testing.assert_frame_equal(old.drop(columns="y_true"), new.drop(columns="y_true"),
                                          check_exact=True)
            assert old.y_true.ne(new.y_true).all()
    assert [r for r in weights_a if r["period"] == changed_fold] == [
        r for r in weights_b if r["period"] == changed_fold
    ]


def test_archive_requires_same_keys_and_labels_even_when_rehashed(sample, tmp_path):
    anchors, arrays, schedule = sample
    expected = expected_panel(anchors, arrays["y_true"], schedule)
    meta = tmp_path / "metrics.json"
    meta.write_text(json.dumps({"results": []}))
    raw = expected.assign(method="dame_s_full_raw_structured", p_up=0.5)
    file = tmp_path / "predictions.parquet"
    raw.to_parquet(file, index=False)
    manifest = {"private_output_sha256": {file.name: sha256(file)},
                "output_sha256": {meta.name: sha256(meta)}}
    rows, _ = load_archive(tmp_path, tmp_path, "B04", manifest, expected, arrays["P_group"])
    pd.testing.assert_frame_equal(rows[0][KEYS], expected)
    raw.loc[0, "y_true"] ^= 1
    raw.to_parquet(file, index=False)
    with pytest.raises(ValueError, match="SHA-256"):
        load_archive(tmp_path, tmp_path, "B04", manifest, expected, arrays["P_group"])
    manifest["private_output_sha256"][file.name] = sha256(file)
    with pytest.raises(AssertionError, match="y_true"):
        load_archive(tmp_path, tmp_path, "B04", manifest, expected, arrays["P_group"])
