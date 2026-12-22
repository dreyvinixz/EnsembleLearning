from __future__ import annotations

import hashlib

import numpy as np
import pandas as pd
import pytest

torch = pytest.importorskip("torch")

from ensemble_learning.neural_training import _new_model, _paired_initialization, _seed
from scripts.run_dame_t02_checkpoints import (
    SOURCE_COLUMNS,
    assert_equivalent,
    diagnostic_hash,
    frozen_measurements,
    load_checkpoint,
    sample_indices,
)


def test_paired_batches_detect_order_and_label_changes():
    first = sample_indices(32, 4, 8, 11)
    assert len(set(first)) == 32
    assert np.array_equal(first, sample_indices(32, 4, 8, 11))
    assert not np.array_equal(first, sample_indices(32, 4, 8, 12))
    with pytest.raises(ValueError, match="Insufficient"):
        sample_indices(31, 4, 8, 11)
    anchors = pd.DataFrame({field: [0, 1] for field in SOURCE_COLUMNS})
    windows = np.array([[0, 1], [1, 2]])
    digest = diagnostic_hash(anchors, windows)
    assert digest != diagnostic_hash(anchors.iloc[::-1], windows)
    assert digest != diagnostic_hash(anchors, windows[::-1])
    anchors.loc[0, "y_5m"] = 1
    assert digest != diagnostic_hash(anchors, windows)


@pytest.mark.parametrize("strategy,horizons", [("independent", [5]), ("mtl", [5, 10, 15])])
def test_gradient_diagnostic_preserves_full_state_and_uses_uniform_loss(strategy, horizons, monkeypatch):
    def fail(*args, **kwargs):
        pytest.fail("An optimizer step was invoked")
    monkeypatch.setattr(torch.optim.AdamW, "step", fail)
    _seed(42)
    model = _new_model("gru", strategy, input_size=2, hidden_size=4, window_minutes=3)
    signature = _paired_initialization(model, strategy, 5, 42)
    x = torch.randn((4, 3, 2))
    ys = torch.tensor([[0, 1, 0], [1, 0, 0], [0, 1, 1], [1, 1, 0]])
    weights = {h: torch.tensor([1., 2.]) for h in horizons}
    batches = [("fixed", x, ys)]
    digest, rows = frozen_measurements(model, batches, weights, horizons, 5, strategy)
    _, tasks, pairs, aggregate = rows[0]
    assert all(p.grad is None for p in model.parameters())
    assert digest == frozen_measurements(model, batches, weights, horizons, 5, strategy)[0]
    assert signature == _paired_initialization(model, strategy, 5, 42)
    assert len(tasks) == len(horizons)
    assert len(pairs) == len(horizons)*(len(horizons)-1)//2
    assert 0 <= aggregate["cancellation"] <= 1
    logits = model(x)
    logits = {5: logits} if strategy == "independent" else logits
    losses = [torch.nn.functional.cross_entropy(logits[h], ys[:, i], weight=weights[h])
              for i, h in enumerate(horizons)]
    params = tuple(model.encoder.parameters())
    target_grad = torch.cat([g.flatten() for g in
                             torch.autograd.grad(losses[0], params, retain_graph=True)])
    mean_grad = torch.cat([g.flatten() for g in
                           torch.autograd.grad(torch.stack(losses).mean(), params)])
    assert aggregate["mean_gradient_norm"] == pytest.approx(mean_grad.norm().item(), rel=1e-6)
    # Independent backward passes and the fused mean loss accumulate differently
    # in FP32. Bound the absolute error as well when the projection cancels.
    assert aggregate["mean_projection_relative_to_target"] == pytest.approx(
        (torch.dot(mean_grad, target_grad)/target_grad.square().sum()).item(),
        rel=1e-6, abs=2e-7)
    if strategy == "independent":
        assert aggregate["mean_projection_relative_to_target"] == pytest.approx(1)
        assert aggregate["cancellation"] == pytest.approx(0)


def test_checkpoint_hash_refuses_tampering(tmp_path):
    path = tmp_path / "state.pt"
    torch.save({"model": torch.arange(4)}, path)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    assert load_checkpoint(path, digest)["model"].tolist() == [0, 1, 2, 3]
    path.write_bytes(path.read_bytes() + b"tamper")
    with pytest.raises(ValueError, match="Checkpoint hash mismatch"):
        load_checkpoint(path, digest)


def test_benchmark_comparison_requires_attestations():
    frame = pd.DataFrame({"batch_sha256": ["x"], "norm": [0.25]})
    keys = ("tasks", "pairs", "batches", "states")
    baseline = dict.fromkeys(keys, frame)
    assert_equivalent(baseline, baseline)
    changed = baseline | {"states": frame.assign(batch_sha256="different")}
    with pytest.raises(AssertionError):
        assert_equivalent(baseline, changed)


def test_asymmetry_direction_and_temporal_separation():
    pytest.importorskip("matplotlib")
    from itertools import combinations

    from scripts.report_dame_t02_checkpoints import GEOMETRY, asymmetry_summary

    primary, frozen = [], []
    for period, factor in (("feb_apr_oof", 1), ("may_dev", -1)):
        for a, b in combinations((5, 10, 15), 2):
            for u, v, value in ((a, b, .001), (b, a, -.002)):
                primary.append({"period": period, "seed": 42, "contrast": f"b{u}<-b{v}",
                                "state": "fit_selected", "delta_brier_day": value*factor}
                               | dict.fromkeys(GEOMETRY, value)
                               | {"epoch_delta_vs_il": 1, "updates_delta_vs_il": 256})
            frozen.append({"period": period, "seed": 42, "contrast": f"asym_b{a}_b{b}",
                           "delta_brier_day": .003*factor})
    result = asymmetry_summary(pd.DataFrame(primary), pd.DataFrame(frozen))
    assert len(result) == 6
    assert result.loc[result.period.eq("feb_apr_oof"), "delta_brier_day"].tolist() == [.003]*3
    assert result.loc[result.period.eq("may_dev"), "delta_brier_day"].tolist() == [-.003]*3
    modified = pd.DataFrame(frozen)
    modified.loc[0, "delta_brier_day"] = -.003
    with pytest.raises(ValueError, match="does not reconcile"):
        asymmetry_summary(pd.DataFrame(primary), modified)
