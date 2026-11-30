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
    repeated = Selector("boruta", seed=11, max_iter=8, contract=contract).fit(frame, y)
    assert set(model.confirmed_) | set(model.rejected_) | set(model.tentative_) == set(frame.columns)
    assert set(model.confirmed_).isdisjoint(model.rejected_)
    assert model.parameters_["seed"] == 11
    assert model.parameters_["iterations_run"] == 8
    assert model.confirmed_ == repeated.confirmed_
    assert model.rejected_ == repeated.rejected_
    assert model.tentative_ == repeated.tentative_
    assert len(model.features_out_) == len(model.confirmed_)


def test_pca_keeps_time_and_mask(data):
    torch = pytest.importorskip("torch")
    frame, _y, contract = data
    model = Selector("pca", n_components=3, contract=contract).fit(frame)
    repeated = Selector("pca", n_components=3, contract=contract).fit(frame)
    tensor = torch.randn(2, 60, frame.shape[1] + 1)
    tensor[:, 4, -1] = 0
    result = model.transform_sequences(tensor)
    assert result.shape == (2, 60, 4)
    torch.testing.assert_close(result[..., -1], tensor[..., -1])
    assert torch.count_nonzero(result[:, 4, :-1]) == 0
    assert model.pca_.whiten is False
    assert len(model.cumulative_explained_variance_) == 3
    np.testing.assert_allclose(model.loadings_, repeated.loadings_)
    torch.testing.assert_close(result, repeated.transform_sequences(tensor))

    raw_row = frame.iloc[[1]]
    tabular = model.transform(raw_row).to_numpy()[0]
    sequence_input = torch.tensor(raw_row.to_numpy(), dtype=tensor.dtype).reshape(1, 1, -1)
    sequence_input = torch.cat([sequence_input, torch.ones((1, 1, 1))], dim=-1)
    sequence_projection = model.transform_sequences(sequence_input)[0, 0, :-1].numpy()
    np.testing.assert_allclose(sequence_projection, tabular, rtol=1e-5, atol=1e-6)


def test_mutual_information_and_mrmr_ties_use_canonical_order():
    frame = pd.DataFrame({"x_a": np.ones(40), "x_z": np.ones(40)})
    y = pd.Series([0, 1] * 20)
    contract = FeatureContract("a" * 64, tuple(frame.columns), "ties")
    for method in ("mutual_information", "mrmr"):
        model = Selector(method, top_k=1, contract=contract).fit(frame, y)
        assert model.features_out_ == ("x_a",)
        if method == "mrmr":
            assert model.normalized_relevance_ == {"x_a": 0.0, "x_z": 0.0}


def test_mrmr_penalizes_a_duplicate_of_the_selected_feature():
    rng = np.random.default_rng(19)
    y = pd.Series([0, 1] * 120)
    signal = 2 * y.to_numpy() - 1
    first = signal + rng.normal(0, 0.7, len(y))
    second = signal + rng.normal(0, 0.7, len(y))
    frame = pd.DataFrame({"x_a": first, "x_b": second, "x_copy": first})
    contract = FeatureContract("a" * 64, tuple(frame.columns), "redundancy")
    model = Selector("mrmr", top_k=2, contract=contract).fit(frame, y)
    assert model.features_out_[0] in {"x_a", "x_copy"}
    assert "x_b" in model.features_out_
    assert not {"x_a", "x_copy"}.issubset(model.features_out_)


def test_invalid_cardinality_and_labels_rejected(data):
    frame, y, contract = data
    with pytest.raises(ValueError):
        Selector("mutual_information", top_k=0, contract=contract).fit(frame, y)
    with pytest.raises(ValueError):
        Selector("pca", n_components=100, contract=contract).fit(frame, y)
    with pytest.raises(ValueError, match="integer"):
        Selector("rfe", top_k=2, step=1.5, contract=contract)
    with pytest.raises(ValueError):
        Selector("l1", contract=contract).fit(frame, pd.Series(np.zeros(len(y))))
