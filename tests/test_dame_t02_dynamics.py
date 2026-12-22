from __future__ import annotations

import io
import json
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

torch = pytest.importorskip("torch")
from torch.nn import functional as F

from ensemble_learning.gradient_dynamics import ANCHOR_KEYS, Observer
from ensemble_learning.neural_training import _new_model, _seed
from scripts.report_dame_t02_dynamics import exact
from scripts.run_dame_t02_checkpoints import sample_indices


def test_observer_preserves_state_and_records_the_real_update():
    _seed(9)
    model = _new_model("gru", "mtl", input_size=2, hidden_size=3, window_minutes=3)
    baseline = _new_model("gru", "mtl", input_size=2, hidden_size=3, window_minutes=3)
    baseline.load_state_dict(model.state_dict())
    opt = torch.optim.AdamW(model.parameters())
    ref = torch.optim.AdamW(baseline.parameters())
    scatter = torch.Generator().manual_seed(42)
    x = torch.randn((8, 3, 2))
    y = torch.tensor([[0, 1], [1, 0]]*4)
    dataset = SimpleNamespace(feature_tensor=x, target_tensor=y)
    dataset = type("Dataset", (SimpleNamespace,), {"__len__": lambda self: len(self.target_tensor)})(
        **vars(dataset)
    )
    anchors = pd.DataFrame({k: np.arange(8) for k in ANCHOR_KEYS})
    windows = SimpleNamespace(anchors=anchors, row_indices=np.arange(24).reshape(8, 3))
    stream = io.StringIO()
    obs = Observer(stream, {"fixed_batches": 2, "pilot_step_stride": 32}, 2027)
    obs.bind("fold01", windows, None)
    weights = {5: torch.ones(2), 10: torch.ones(2)}
    phase = obs.phase("fold01", "fit", model, opt, torch.amp.GradScaler("cpu", enabled=False),
                      scatter, dataset, weights, [5, 10], 5, "mtl", 4)
    chosen = np.concatenate([i for i, _ in phase.batches])
    np.testing.assert_array_equal(chosen, sample_indices(8, 4, 2, 2029))
    before = phase.guard()
    phase.fixed(0)
    assert phase.guard() == before
    for step in range(2):
        sl = slice(step*4, (step+1)*4)
        for net, trainer in [(baseline, ref), (model, opt)]:
            trainer.zero_grad(set_to_none=True)
            logits = net(x[sl])
            losses = [F.cross_entropy(logits[h], y[sl, i], weight=weights[h])
                      for i, h in enumerate(weights)]
            observation = (phase.before_step(1, step*4, x[sl], y[sl], losses)
                           if net is model else None)
            torch.stack(losses).mean().backward()
            trainer.step()
            if observation:
                phase.after_step(observation)
    phase.fixed(1)
    exact(model.state_dict(), baseline.state_dict(), "parameters")
    exact(opt.state_dict(), ref.state_dict(), "optimizer")
    values = [json.loads(line) for line in stream.getvalue().splitlines()]
    actual = [r for r in values if r["kind"] == "actual"]
    assert [r["step"] for r in actual] == [1, 2]
    assert all(r["update_norm"] > 0 for r in actual)
    assert all(-1 <= r["update_cosine_target_negative"] <= 1 for r in actual)


def test_exact_verification_rejects_tiny_tensor_change():
    with pytest.raises(ValueError, match="Tensor changed"):
        exact({"a": torch.tensor([1.])}, {"a": torch.tensor([1.000001])}, "checkpoint")
