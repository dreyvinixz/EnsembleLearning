import numpy as np
import pandas as pd
import pytest

from ensemble_learning.feature_contract import FeatureContract
from ensemble_learning.feature_selection import Selector


@pytest.fixture
def data():
    rng = np.random.default_rng(42)
    signal = rng.normal(size=180)
    frame = pd.DataFrame({f"x_{i:02}": signal + rng.normal(0, 0.2, len(signal)) for i in range(8)})
    frame["x_constant"] = 1.0
    frame.loc[::13, "x_00"] = np.nan
    y = pd.Series((signal > 0).astype(int))
    return frame, y, FeatureContract("a" * 64, tuple(frame.columns), "synthetic")


@pytest.mark.parametrize("method", ["mutual_information", "mrmr", "l1", "rfe"])
def test_selectors_reproducible_and_frozen(method, data):
    frame, y, contract = data
    kwargs = {"top_k": 4} if method in {"mutual_information", "mrmr", "rfe"} else {"C": .1}
    a = Selector(method, seed=7, contract=contract, **kwargs).fit(frame, y)
    b = Selector(method, seed=7, contract=contract, **kwargs).fit(frame, y)
    assert a.features_out_ == b.features_out_
    transformed = a.transform(frame)
    assert tuple(transformed.columns) == a.features_out_
    assert np.isfinite(transformed.to_numpy()).all()
    altered = frame.copy()
    altered[:] = 1000
    a.transform(altered)
    np.testing.assert_array_equal(a.imputer.statistics_, b.imputer.statistics_)
    with pytest.raises(ValueError, match="order"):
        a.transform(frame[frame.columns[::-1]])


def test_boruta_reports_decisions_without_backfill(data):
    frame, y, contract = data
    model = Selector("boruta", seed=11, max_iter=8, contract=contract).fit(frame, y)
    assert set(model.confirmed_) | set(model.rejected_) | set(model.tentative_) == set(frame.columns)
    assert set(model.confirmed_).isdisjoint(model.rejected_)
    assert model.parameters_["seed"] == 11
    assert len(model.features_out_) == len(model.confirmed_)


def test_pca_keeps_time_and_mask(data):
    torch = pytest.importorskip("torch")
    frame, _y, contract = data
    model = Selector("pca", n_components=3, contract=contract).fit(frame)
    tensor = torch.randn(2, 60, frame.shape[1] + 1)
    tensor[:, 4, -1] = 0
    result = model.transform_sequences(tensor)
    assert result.shape == (2, 60, 4)
    torch.testing.assert_close(result[..., -1], tensor[..., -1])
    assert torch.count_nonzero(result[:, 4, :-1]) == 0
    assert model.pca_.whiten is False
    assert len(model.cumulative_explained_variance_) == 3


def test_invalid_cardinality_and_labels_rejected(data):
    frame, y, contract = data
    with pytest.raises(ValueError):
        Selector("mutual_information", top_k=0, contract=contract).fit(frame, y)
    with pytest.raises(ValueError):
        Selector("pca", n_components=100, contract=contract).fit(frame, y)
    with pytest.raises(ValueError):
        Selector("l1", contract=contract).fit(frame, pd.Series(np.zeros(len(y))))
