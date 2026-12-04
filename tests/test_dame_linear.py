import numpy as np
import pandas as pd
import pytest

from ensemble_learning import dame_linear as dl
from ensemble_learning.dame_linear_report import METHODS, strategy_arrays


def test_brier_identity_and_weight_bounds():
    il = np.array([0.8, 0.2, 0.3, 0.8, 0.1, 0.5, 0.5])
    mtl = np.array([0.4, 0.6, 0.7, 0.2, 0.7, 0.5, 0.5])
    y = np.array([1, 1, 0, 0, 0, 0, 1])
    estimate = (y - mtl)**2 - (y - il)**2
    d2 = (il - mtl)**2
    p, w, clipped = dl.aggregate(estimate, il, mtl, d2, 0.0)
    np.testing.assert_allclose(p, np.clip(y, np.minimum(il, mtl), np.maximum(il, mtl)))
    assert np.array_equal(w[-2:], [0.5, 0.5])
    assert (w[:2] == [1, 0]).all() and clipped[:2].all() and not clipped[-2:].any()
    w0 = 0.65
    objective_change = (y - (w0 * il + (1 - w0) * mtl))**2 - (y - (il + mtl) / 2)**2
    np.testing.assert_allclose(objective_change, d2 * (w0 - 0.5)**2 - estimate * (w0 - 0.5))
    _, regularized, _ = dl.aggregate(estimate, il, mtl, d2, 0.1)
    np.testing.assert_allclose(regularized, np.clip(0.5 + estimate / (2 * (d2 + 0.1)), 0, 1))
    assert np.all(np.abs(regularized - 0.5) <= np.abs(w - 0.5))


def test_exact_zero_always_neutral():
    p = np.array([0.0, 0.2345, 1.0])
    output, w, clipped = dl.aggregate(np.array([1e300, -1e300, 1.0]), p, p, p*0, 0.0)
    np.testing.assert_array_equal(w, np.full(3, 0.5))
    np.testing.assert_array_equal(output, p)
    assert not clipped.any()
    assert dl.static_weight([0, 1, 1], p, p) == 0.5


def test_advantage_scores_tie_policy_and_reference():
    result = dl.advantage_scores(np.array([0, -1., 1., 0]), np.array([0, 0, 2, -1.]),
                                 np.zeros(4))
    assert result == {"delta_mse": 0.75, "delta_mae": 0.75,
                      "delta_r2_vs_historical_mean": -0.5, "delta_sign_accuracy": 0.5}


@pytest.fixture
def anchors():
    dates = [f"2026-{m:02d}-{d:02d}" for m in (2, 3, 4) for d in range(2, 10)]
    dates = np.repeat(dates, 3)
    return pd.DataFrame({
        "anchor_index": np.arange(len(dates)), "instrument": "WINJ26",
        "session_date": dates, "fold": np.repeat(["fold01", "fold02", "fold03"], 24),
        "decision_time": pd.to_datetime([f"{day}T13:00Z" for day in dates], utc=True)
        + pd.to_timedelta(np.tile([0, 1, 2], 24), unit="min"),
    })


def test_split_integrity_and_simulated_availability(anchors):
    for fold, outer, inner in dl.temporal_splits(anchors):
        assert set(anchors.fold.iloc[outer.evaluate]) == {fold}
        assert not set(outer.evaluate) & set(outer.train)
        prior = None
        for split in inner:
            groups = anchors.iloc[split.train].session_date
            valid = anchors.iloc[split.evaluate].session_date
            assert groups.max() < valid.min()
            assert groups.value_counts().eq(3).all() and valid.value_counts().eq(3).all()
            assert set(split.train) | set(split.evaluate) <= set(outer.train)
            assert prior is None or prior <= set(split.train)
            prior = set(split.train) | set(split.evaluate)
    feb = anchors.iloc[:3].session_date.iloc[0]
    mar = anchors.iloc[24:27].session_date.iloc[0]
    broken = anchors.copy()
    broken.loc[24:26, "decision_time"] = pd.Timestamp(f"{feb}T20:00Z")
    with pytest.raises(ValueError, match="not eligible"):
        dl.make_split(broken, [feb], [mar])


def test_refit_scaler_is_history_only_and_trial_budget(anchors, monkeypatch):
    rng = np.random.default_rng(42)
    x = rng.normal(size=(len(anchors), 4))
    il, mtl = rng.uniform(size=(2, len(anchors)))
    y = rng.integers(0, 2, size=len(anchors))
    delta = (y - mtl)**2 - (y - il)**2
    _, outer, inner = next(dl.temporal_splits(anchors))
    original = dl._ridge
    seen = []

    def record(train_x, train_y, alpha):
        model = original(train_x, train_y, alpha)
        np.testing.assert_allclose(model.named_steps["standardscaler"].mean_, train_x.mean(axis=0))
        seen.append(train_x.copy())
        return model

    monkeypatch.setattr(dl, "_ridge", record)
    tr = outer.train
    result = dl.fit_history(x[tr], delta[tr], y[tr], il[tr], mtl[tr], (il[tr] - mtl[tr])**2,
                            [(s.train, s.evaluate) for s in inner])
    for alpha_index in range(len(dl.ALPHAS)):
        for j, split in enumerate(inner):
            np.testing.assert_array_equal(seen[alpha_index*len(inner)+j], x[split.train])
    np.testing.assert_array_equal(seen[-1], x[tr])
    assert result.rank == 4 and 1 < result.effective_df < 5
    rows = [r for r in result.selection if r["inner_block"] == "pooled"]
    assert len(rows) == len(dl.ALPHAS) + len(dl.LAMBDAS)
    assert sum(r["selected"] for r in rows) == 2


@pytest.mark.parametrize("changed_fold", ("fold02", "fold03"))
def test_outer_outcomes_cannot_change_predictions_or_selection(
    anchors, tmp_path, monkeypatch, changed_fold
):
    # Smaller grids keep the full orchestration regression test cheap.
    monkeypatch.setattr(dl, "ALPHAS", (0.1, 10.0))
    monkeypatch.setattr(dl, "LAMBDAS", (0.0, 0.01))
    rng = np.random.default_rng(73)
    n = len(anchors)
    x = {name: rng.normal(size=(n, 6)) for name in dl.RIDGE_VIEWS}
    views = {h: {name: name for name in dl.RIDGE_VIEWS} for h in dl.SCALES}
    group = rng.uniform(size=(n, 2, 3))
    y = rng.integers(0, 2, size=(n, 3))
    il, mtl = group.transpose(1, 0, 2)
    d2 = (il - mtl)**2
    specialist = {name: rng.uniform(size=(n, 3)) for name in dl.SPECIALISTS}
    results = []
    for k in range(2):
        run_y = y.copy()
        if k:
            run_y[anchors.fold.eq(changed_fold)] ^= 1
        delta = (run_y - mtl)**2 - (run_y - il)**2
        path = tmp_path / str(k)
        path.mkdir()
        results.append(strategy_arrays(anchors, x, views, group, run_y, delta, d2, specialist, path))
    left, right = results
    assert left[3] == right[3]
    assert [r for r in left[2] if r["fold"] == changed_fold] == [
        r for r in right[2] if r["fold"] == changed_fold
    ]
    keys = ["anchor_index", "fold", "horizon", "method"]
    columns = [*keys, "p_up", "il_weight", "estimated_advantage"]
    retained = left[0].fold.eq(changed_fold)
    pd.testing.assert_frame_equal(left[0].loc[retained, columns], right[0].loc[retained, columns])
    assert len(left[0]) == 48 * 3 * len(METHODS)
    assert not left[0].duplicated(keys).any()
    for method in METHODS:
        pair = left[0].loc[left[0].method.eq(method) & left[0].horizon.eq("5m")]
        np.testing.assert_array_equal(pair.anchor_index, anchors.anchor_index.iloc[24:])
        np.testing.assert_array_equal(pair.y_true, y[24:, 0])
