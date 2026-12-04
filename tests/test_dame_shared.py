import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import Ridge

from ensemble_learning import dame_linear as dl
from ensemble_learning import dame_shared as ds
from ensemble_learning.dame_shared_report import fixed_schedule, new_predictions


@pytest.fixture
def problem():
    rng = np.random.default_rng(42)
    x = rng.normal(size=(23, 4))
    x[:, 3] = x[:, 0] + x[:, 1]  # deliberately redundant
    delta = x @ rng.normal(size=(4, 3)) + rng.normal(size=(23, 3))
    return x, delta


def test_decomposition_minimizes_penalized_objective(problem):
    x, delta = problem
    shared_penalty, specific_penalty = 2.5, 4.5
    design = ds.SharedDesign.from_training(x, delta)
    fit = design.solve(shared_penalty, specific_penalty)
    z = design.scaler.transform(x)
    n, p = z.shape
    repeated = np.repeat(z, 3, axis=0)
    horizon = np.tile(np.eye(3), (n, 1))
    individual = (horizon[:, :, None] * repeated[:, None, :]).reshape(n * 3, 3 * p)
    full = np.column_stack([horizon, repeated, individual])
    penalty = np.diag(np.r_[np.zeros(3), np.full(p, shared_penalty), np.full(3*p, specific_penalty)])
    augmented = np.vstack([full, np.sqrt(penalty)])
    optimal = np.linalg.lstsq(augmented, np.r_[delta.ravel(), np.zeros(len(penalty))], rcond=None)[0]
    observed = np.r_[fit.intercepts, fit.shared, fit.specific.ravel()]
    np.testing.assert_allclose(observed, optimal, atol=1e-12, rtol=0)
    trace = np.trace(np.linalg.solve(full.T @ full + penalty, full.T @ full))
    assert fit.effective_df == pytest.approx(trace) and fit.rank == 3


def test_independent_and_completely_shared_limits(problem):
    x, delta = problem
    design = ds.SharedDesign.from_training(x, delta)
    z = design.scaler.transform(x)
    independent = design.solve(np.inf, 7.0)
    independent_ridge = Ridge(alpha=7.0, solver="svd").fit(z, delta)
    np.testing.assert_allclose(independent.predict(x), independent_ridge.predict(z), atol=1e-12, rtol=0)
    assert not independent.shared.any()
    shared = design.solve(9.0, np.inf)
    pooled = Ridge(alpha=3.0, fit_intercept=False, solver="svd").fit(
        z - z.mean(axis=0), (delta - delta.mean(axis=0)).mean(axis=1)
    )
    np.testing.assert_allclose(shared.predict(x),
                               pooled.predict(z - z.mean(axis=0))[:, None] + delta.mean(axis=0),
                               atol=1e-12, rtol=0)
    assert not shared.specific.any()


def test_horizon_order_reverses_outputs_and_preserves_shared(problem):
    x, delta = problem
    canonical = ds.SharedDesign.from_training(x, delta).solve(10, 100)
    order = [2, 0, 1]
    shuffled = ds.SharedDesign.from_training(x, delta[:, order]).solve(10, 100)
    np.testing.assert_allclose(shuffled.predict(x), canonical.predict(x)[:, order], atol=1e-12, rtol=0)
    np.testing.assert_allclose(shuffled.shared, canonical.shared, atol=1e-12, rtol=0)
    with pytest.raises(ValueError, match="ordered horizon targets"):
        ds.SharedDesign.from_training(x, delta[:, :2])


def test_feasible_endpoints_and_convex_bounds():
    il, mtl = np.array([0.8, 0.1, 0.7]), np.array([0.4, 0.5, 0.7])
    lower, upper = ds.feasible_interval(il, mtl)
    for y in (0, 1):
        delta = (y - mtl)**2 - (y - il)**2
        assert ((delta >= lower) & (delta <= upper)).all()
    p, w, _ = dl.aggregate(upper + 1, il, mtl, (il-mtl)**2, 0)
    assert ((p >= np.minimum(il, mtl)) & (p <= np.maximum(il, mtl))).all()
    np.testing.assert_array_equal(w, [1, 1, 0.5])


def test_train_only_scaling_and_reference_schedule(problem, monkeypatch):
    x, delta = problem
    tr1, ev1, tr2, ev2 = np.arange(7), np.arange(7, 11), np.arange(11), np.arange(11, 17)
    inner = [(tr1, ev1), (tr2, ev2)]
    given = ds.SharedDesign.from_training
    seen = []

    def record(data, labels):
        design = given(data, labels)
        np.testing.assert_allclose(design.scaler.mean_, data.mean(axis=0))
        seen.append(data.copy())
        return design

    monkeypatch.setattr(ds.SharedDesign, "from_training", record)
    group = np.random.default_rng(88).uniform(size=(len(x), 2, 3))
    y = (delta >= 0).astype(int)
    d2 = np.square(group[:, 0] - group[:, 1])
    _, _, _, trials, _ = ds.choose_penalties(x, delta, y, group, d2, inner)
    assert len(seen) == 3
    for actual, expected in zip(seen, [x[tr1], x[tr2], x], strict=True):
        np.testing.assert_array_equal(actual, expected)
    pooled = [r for r in trials if r["inner_block"] == "pooled"]
    assert len(pooled) == 9 + 3 * len(dl.LAMBDAS)
    assert sum(r["selected"] for r in pooled) == 4


@pytest.mark.parametrize("changed_fold", ("fold02", "fold03"))
def test_outer_labels_do_not_change_selected_settings_or_aligned_predictions(
    tmp_path, monkeypatch, changed_fold
):
    monkeypatch.setattr(ds, "SHARED_ALPHAS", (10.0, 100.0))
    monkeypatch.setattr(ds, "SPECIFIC_ALPHAS", (100.0,))
    dates = [f"2026-{month:02d}-{d:02d}" for month in (2, 3, 4) for d in range(2, 10)]
    anchors = pd.DataFrame({
        "anchor_index": np.arange(24), "instrument": "WINM26", "session_date": dates,
        "decision_time": pd.to_datetime([d + "T13:00Z" for d in dates]),
        "fold": np.repeat(["fold01", "fold02", "fold03"], 8),
    })
    generated = list(dl.temporal_splits(anchors))
    declarations = [
        {"fold": fold, **outer.metadata,
         "inner": [s.metadata | {"block": i} for i, s in enumerate(inner, 1)]}
        for fold, outer, inner in generated
    ]
    plans = fixed_schedule(anchors, {"splits": declarations})
    with pytest.raises(ValueError, match="differ"):
        fixed_schedule(anchors, {"splits": declarations[:1]})
    rng = np.random.default_rng(34)
    x = {k: rng.normal(size=(24, 3)) for k in ("FULL_RAW", "FULL_RAW_STRUCTURED")}
    group = rng.uniform(size=(24, 2, 3))
    il, mtl = group.transpose(1, 0, 2)
    labels = rng.integers(0, 2, size=(24, 3))
    results = []
    for i in range(2):
        y = labels.copy()
        y[anchors.fold.eq(changed_fold)] ^= i
        delta = (y - mtl)**2 - (y - il)**2
        checkpoint = tmp_path / str(i)
        checkpoint.mkdir()
        results.append(new_predictions(anchors, x, group, y, delta, (il - mtl)**2, plans, checkpoint))
    a, b = results
    assert [r for r in a[1] if r["fold"] == changed_fold] == [
        r for r in b[1] if r["fold"] == changed_fold
    ]
    columns = ["anchor_index", "fold", "horizon", "method", "il_weight", "p_up", "estimated_advantage"]
    retained = a[0].fold.eq(changed_fold)
    pd.testing.assert_frame_equal(a[0].loc[retained, columns], b[0].loc[retained, columns])
    assert not a[0].duplicated(columns[:4]).any()
    for i, h in enumerate(ds.SCALES):
        section = a[0].query("method == 'dame_s_full_raw_structured' and horizon == @h")
        np.testing.assert_array_equal(section.anchor_index, np.arange(8, 24))
        np.testing.assert_array_equal(section.y_true, labels[8:, i])
