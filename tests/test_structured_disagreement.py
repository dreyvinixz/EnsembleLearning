import numpy as np
import pandas as pd
import pytest

from ensemble_learning import structured_disagreement as b02
from ensemble_learning.predictive_tensor import ARCHITECTURES, SCALES, STRATEGIES, sha256


@pytest.fixture
def predictions():
    return np.random.default_rng(42).uniform(0, 1, size=(8, 4, 2, 3))


def test_mathematical_components_and_antisymmetry(predictions):
    result = b02.extract_features(predictions)
    np.testing.assert_array_equal(result.signed, predictions[:, :, 0, :] - predictions[:, :, 1, :])
    np.testing.assert_array_equal(result.absolute, np.abs(result.signed))
    np.testing.assert_array_equal(result.group_probabilities, predictions.mean(axis=1))
    np.testing.assert_allclose(result.group_signed, result.signed.mean(axis=1), atol=2e-16, rtol=0)
    np.testing.assert_array_equal(result.group_absolute, np.abs(result.group_signed))
    np.testing.assert_array_equal(result.variance, predictions.var(axis=1, ddof=0))
    np.testing.assert_array_equal(result.contrasts, -result.contrasts.swapaxes(-1, -2))
    np.testing.assert_array_equal(result.contrasts[:, :, 0, 2], result.signed[:, :, 0]
                                  - result.signed[:, :, 2])
    np.testing.assert_allclose(result.contrasts[:, :, 0, 2],
                               result.contrasts[:, :, 0, 1] + result.contrasts[:, :, 1, 2])


def test_zero_disagreement_does_not_erase_architecture_variance():
    p = np.broadcast_to(np.linspace(0, 0.75, 4)[None, :, None, None], (2, 4, 2, 3))
    result = b02.extract_features(p)
    for frame in (result.signed, result.absolute, result.group_signed, result.group_absolute,
                  result.contrasts):
        assert not frame.any()
    assert (result.variance == 0.078125).all()
    targets, error = b02.supervised_targets(result.group_probabilities, np.ones((2, 3)))
    assert not targets["delta"].any() and not targets["d_squared"].any() and error == 0


def test_schema_order_and_raw_reconstruction(predictions):
    result = b02.extract_features(predictions)
    def local_columns(scale):
        return tuple(f"p__{a}__{s}__{scale}" for a in ARCHITECTURES for s in STRATEGIES)

    for h, target in enumerate(SCALES):
        names, matrix = result.matrix("LOCAL_RAW", target)
        assert names == local_columns(target)
        np.testing.assert_array_equal(matrix.reshape(-1, 4, 2), predictions[:, :, :, h])
        names, local_structured = result.matrix("LOCAL_STRUCTURED", target)
        assert names == (
            *(f"d__{a}__{target}" for a in ARCHITECTURES),
            *(f"abs_d__{a}__{target}" for a in ARCHITECTURES),
            f"d__group__{target}", f"abs_d__group__{target}",
            *(f"var__{s}__{target}" for s in STRATEGIES),
        )
        assert local_structured.shape == (8, 12)
        names, raw = result.matrix("FULL_RAW", target)
        assert names == sum((local_columns(scale) for scale in SCALES), ())
        np.testing.assert_array_equal(raw.reshape(-1, 3, 4, 2).transpose(0, 2, 3, 1), predictions)
        names, structured = result.matrix("FULL_STRUCTURED", target)
        assert len(names) == 48 and names[36:39] == (
            "j__mlp__5m__minus__10m", "j__mlp__5m__minus__15m", "j__mlp__10m__minus__15m",
        )
        np.testing.assert_array_equal(structured[:, h*12:(h+1)*12], local_structured)
        _, both = result.matrix("FULL_RAW_STRUCTURED", target)
        np.testing.assert_array_equal(both, np.column_stack([raw, structured]))


@pytest.mark.parametrize("bad", (np.nan, np.inf, -0.01, 1.01))
def test_invalid_probabilities_rejected(predictions, bad):
    predictions[0, 0, 0, 0] = bad
    with pytest.raises(ValueError, match="Invalid probabilities"):
        b02.extract_features(predictions)


def test_invalid_axes_and_labels_rejected(predictions):
    with pytest.raises(ValueError, match="Expected nonempty"):
        b02.extract_features(predictions.transpose(0, 2, 1, 3))
    group = b02.extract_features(predictions).group_probabilities
    with pytest.raises(ValueError, match="binary B0"):
        b02.supervised_targets(group, np.full((8, 3), 2))


def test_saved_views_hashes_alignment_and_label_independence(tmp_path, monkeypatch, predictions):
    partition = tmp_path / "oof"
    partition.mkdir()
    anchors = pd.DataFrame({
        "anchor_index": np.arange(8), "instrument": ["WINJ26"] * 8,
        "session_date": ["2026-02-02"] * 8, "fold": ["fold01"] * 8,
        "decision_time": pd.date_range("2026-02-02T13:00Z", periods=8, freq="min"),
    })
    anchor_path = partition / "anchors.parquet"
    anchors.to_parquet(anchor_path, index=False)
    manifest_path = tmp_path / "a04.json"
    manifest_path.write_text("{}")
    seed_cube = np.stack([predictions, 0.75 * predictions], axis=-1)
    labels = np.zeros((8, 3), dtype=np.uint8)
    arrays = {"P": seed_cube, "P_avg": seed_cube.mean(axis=4), "y_true": labels}
    arrays["P_group"] = arrays["P_avg"].mean(axis=1)
    source = {"anchors.parquet": sha256(anchor_path)}
    monkeypatch.setattr(b02, "load_oof", lambda *_: (anchors, arrays, source))
    first, repeated, changed = (tmp_path / name for name in ("first", "repeat", "label-change"))
    m, _, _ = b02.build_artifacts(partition, manifest_path, first)
    repeat, _, _ = b02.build_artifacts(partition, manifest_path, repeated)
    assert m == repeat
    arrays["y_true"] = 1 - labels
    different, _, _ = b02.build_artifacts(partition, manifest_path, changed)
    diffs = {k for k, h in m["private_output_sha256"].items()
             if h != different["private_output_sha256"][k]}
    assert diffs == {"targets/y_true.npy", *(f"targets/{v}/delta.npy" for v in m["variant_seeds"])}
    pd.testing.assert_frame_equal(pd.read_parquet(first / "anchors.parquet"), anchors)
    for path, digest in m["private_output_sha256"].items():
        assert sha256(first / path) == digest
    assert m["feature_views"]["5m"]["FULL_RAW"] == m["feature_views"]["15m"]["FULL_RAW"]
    _, expected = b02.extract_features(predictions).matrix("FULL_RAW_STRUCTURED", "15m")
    stored = np.load(first / m["features"]["seed_42"]["FULL_RAW_STRUCTURED"]["file"])
    np.testing.assert_array_equal(stored, expected)
    with pytest.raises(ValueError, match="already exists"):
        b02.build_artifacts(partition, manifest_path, first)
