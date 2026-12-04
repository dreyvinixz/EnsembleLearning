import json

import numpy as np
import pandas as pd
import pytest

from ensemble_learning import complementarity as b01
from ensemble_learning.predictive_tensor import (
    ANCHOR_KEYS,
    ARCHITECTURES,
    KEYS,
    SCALES,
    SEEDS,
    STRATEGIES,
    sha256,
    summarize_neural,
)


def test_advantage_sign_identity_and_joint_correctness():
    y = np.array([1, 0, 1, 0])
    il = np.array([0.6, 0.4, 0.4, 0.6])
    mtl = np.array([0.4, 0.6, 0.6, 0.6])
    d, delta, err = b01.advantage(y, il, mtl)
    np.testing.assert_allclose(d, [0.2, -0.2, -0.2, 0])
    np.testing.assert_allclose(delta, [0.2, 0.2, -0.2, 0])
    assert err < 1e-15
    pair = b01.paired_statistics(y, il, mtl)
    assert pair["disagreement"] == 0.75
    assert pair["il_only_correct"] == 0.5 and pair["mtl_only_correct"] == 0.25
    assert pair["double_fault"] == 0.25 and pair["both_correct"] == 0
    assert pair["brier_mtl"] - pair["brier_il"] == pytest.approx(delta.mean())
    assert b01.pearson([1, 1], [1, 2]) is None


def test_oracles_use_session_or_anchor_brier_and_respect_weighting():
    y = np.array([1, 0, 1, 0])
    il = np.array([1.0, 0.0, 0.6, 0.8])
    mtl = np.array([0.3, 0.7, 0.8, 0.0])
    sessions = np.array(["A", "A", "A", "B"])
    result = b01.oracle_comparison(y, il, mtl, sessions)
    for weighting, expected in (("observation", "il"), ("equal_session", "mtl")):
        rows = {row["method"]: row for row in result if row["weighting"] == weighting}
        fixed = rows["best_fixed_retrospective"]
        assert fixed["fixed_strategy"] == expected
        session = rows["session_oracle_retrospective"]
        observation = rows["observation_oracle_retrospective"]
        assert observation["brier"] < session["brier"] < fixed["brier"]
        assert session["gain_vs_fixed"] == fixed["brier"] - session["brier"]
        assert observation["brier"] == pytest.approx(0.01 if weighting == "observation" else 1/150)


@pytest.fixture
def oof_files(tmp_path, monkeypatch):
    monkeypatch.setattr(b01, "N", 3)
    monkeypatch.setattr(b01, "FOLD_N", dict.fromkeys(b01.FOLD_MONTH, 1))
    p = np.random.default_rng(42).uniform(size=(3, 4, 2, 3, 2))
    p_avg, p_group = summarize_neural(p)
    arrays = {"P": p, "P_avg": p_avg, "P_group": p_group,
              "y_true": np.array([[1, 0, 1], [0, 1, 0], [1, 1, 0]], dtype="uint8")}
    monkeypatch.setattr(b01, "SHAPES", {k: v.shape for k, v in arrays.items()})
    partition = tmp_path / "oof"
    partition.mkdir()
    dates = ["2026-02-02", "2026-03-02", "2026-04-01"]
    anchors = pd.DataFrame({
        "instrument": ["WINJ26", "WINJ26", "WINM26"], "session_date": dates,
        "decision_time": pd.to_datetime([d + "T13:00Z" for d in dates]),
        "fold": list(b01.FOLD_MONTH), "anchor_index": range(3), "global_anchor_index": range(3),
    })
    anchors.to_parquet(partition / "anchors.parquet", index=False)
    for name, array in arrays.items():
        np.save(partition / f"{name}.npy", array)
    manifest = {
        "schema_version": 1, "snapshot_sha256": b01.F0_SHA256,
        "feature_contract": "F0-historical", "target_contract": "b0_retrospective",
        "target_class_mapping": {"0": "DOWNTREND", "1": "UPTREND"},
        "b0_historical_availability": "NOT_EVALUATED", "test_june_accessed": False,
        "decision_time_timezone": "UTC", "session_timezone": "America/Sao_Paulo",
        "anchor_keys": ANCHOR_KEYS, "prediction_keys": KEYS,
        "joint_eligibility": {"window_minutes": 60, "minimum_observed_candles": 48,
                              "first_decision_local": "10:00", "require_all_horizons": True},
        "partition_anchors": {b01.PARTITION: 3},
        "axis_identities": {"architecture": ARCHITECTURES, "strategy": STRATEGIES,
                            "horizon": SCALES, "seed": SEEDS},
        "array_axes": b01.AXES,
        "dimensions": {b01.PARTITION: {k: {"shape": v.shape, "dtype": str(v.dtype)}
                                      for k, v in arrays.items()}},
        "output_sha256": {f"{b01.PARTITION}/{f.name}": sha256(f) for f in partition.iterdir()},
    }
    return partition, manifest


def test_loader_rejects_an_unpinned_manifest(oof_files, tmp_path):
    partition, manifest = oof_files
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="SHA-256 mismatch.*manifest"):
        b01.load_oof(partition, path)


def test_loader_uses_only_requested_files_and_keeps_seeds_separate(
    oof_files, tmp_path, monkeypatch
):
    partition, manifest = oof_files
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps(manifest))
    monkeypatch.setattr(b01, "A04_MANIFEST_SHA256", sha256(path))
    anchors, arrays, hashes = b01.load_oof(partition, path)
    assert len(hashes) == 5
    scopes = list(b01.scopes(arrays))
    assert len(scopes) == 15 and {(scope, seed) for scope, seed, _ in scopes} == {
        (scope, seed) for scope in (*ARCHITECTURES, "group") for seed in ("mean", "42", "43")
    }
    np.testing.assert_array_equal(scopes[-1][2], arrays["P"][:, :, :, :, 1].mean(axis=1))
    tables, error = b01.analyze(anchors, arrays)
    assert error < 1e-15
    assert len(tables["complementarity"]) == 90


@pytest.mark.parametrize("corruption,pattern", [
    ("hash", "SHA-256"), ("axis", "axis mismatch"), ("anchor", "duplicate anchor"),
    ("aggregation", "uniform means"),
])
def test_loader_rejects_tampered_inputs(oof_files, tmp_path, corruption, pattern, monkeypatch):
    partition, manifest = oof_files
    if corruption == "hash":
        (partition / "P.npy").write_bytes(b"changed")
    elif corruption == "axis":
        manifest["axis_identities"]["seed"] = [43, 42]
    elif corruption == "anchor":
        file = partition / "anchors.parquet"
        anchors = pd.read_parquet(file)
        anchors.loc[1, ANCHOR_KEYS] = anchors.loc[0, ANCHOR_KEYS]
        anchors.to_parquet(file, index=False)
        manifest["output_sha256"][f"{b01.PARTITION}/{file.name}"] = sha256(file)
    else:
        file = partition / "P_group.npy"
        p = np.load(file, allow_pickle=False)
        p[0, 0, 0] = 0
        np.save(file, p, allow_pickle=False)
        manifest["output_sha256"][f"{b01.PARTITION}/{file.name}"] = sha256(file)
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps(manifest))
    monkeypatch.setattr(b01, "A04_MANIFEST_SHA256", sha256(path))
    with pytest.raises(ValueError, match=pattern):
        b01.load_oof(partition, path)
