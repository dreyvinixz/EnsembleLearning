import hashlib
import json

import pandas as pd
import pytest

from ensemble_learning import feature_contract
from ensemble_learning.feature_contract import FeatureContract, explicit_feature_matrix


def contract():
    return FeatureContract("a" * 64, ("x_first", "x_second"), "test")


def frame():
    return pd.DataFrame({"session_date": ["2026-05-01"], "x_second": [2.0],
                         "y_5m": [1], "x_first": [1.0]})


def test_allowlist_reorders_and_rejects_additions_missing_and_duplicates():
    c = contract()
    matrix = explicit_feature_matrix(frame(), c)
    assert list(matrix.columns) == ["x_first", "x_second"]
    with pytest.raises(ValueError, match="extra"):
        explicit_feature_matrix(frame().assign(x_extra=0), c)
    with pytest.raises(ValueError, match="missing"):
        explicit_feature_matrix(frame().drop(columns="x_second"), c)
    with pytest.raises(ValueError, match="duplicates"):
        c.validate(["x_first", "x_first"], c.features)
    with pytest.raises(ValueError, match="schema contains duplicates"):
        c.validate(c.features, ["x_first", "x_first"])
    with pytest.raises(ValueError, match="differs"):
        c.validate(["x_second", "x_first"], c.features)


def test_contract_rejects_retrospective_names_and_june():
    bad = FeatureContract("a" * 64, ("x_future_return",), "bad")
    with pytest.raises(ValueError, match="Retrospective"):
        bad.validate(bad.features, bad.features)
    data = frame()
    data["session_date"] = "2026-06-01"
    with pytest.raises(ValueError, match="June"):
        explicit_feature_matrix(data, contract())


def test_f1_requires_snapshot_bound_trusted_manifest(tmp_path, monkeypatch):
    snapshot = tmp_path / "f1.csv"
    snapshot.write_text("placeholder", encoding="utf-8")
    manifest = tmp_path / "manifest.json"
    payload = {"snapshot_sha256": "", "features_ordered": ["x_first", "x_second"]}
    payload["snapshot_sha256"] = hashlib.sha256(snapshot.read_bytes()).hexdigest()
    manifest.write_text(json.dumps(payload), encoding="utf-8")
    sha = lambda path: hashlib.sha256(path.read_bytes()).hexdigest()
    monkeypatch.setattr(feature_contract, "_digest", sha)
    monkeypatch.setattr(feature_contract, "F1_SHA256", sha(snapshot))
    monkeypatch.setattr(feature_contract, "F1_MANIFEST_SHA256", sha(manifest))
    monkeypatch.setattr(feature_contract, "F0_SHA256", "not-f0")
    assert feature_contract.contract_for_snapshot(snapshot, manifest=manifest).features == (
        "x_first", "x_second"
    )

    manifest.write_text(json.dumps({**payload, "snapshot_sha256": "another-snapshot"}), encoding="utf-8")
    with pytest.raises(ValueError, match="manifest hash"):
        feature_contract.contract_for_snapshot(snapshot, manifest=manifest)
    monkeypatch.setattr(feature_contract, "F1_MANIFEST_SHA256", sha(manifest))
    with pytest.raises(ValueError, match="manifest does not identify"):
        feature_contract.contract_for_snapshot(snapshot, manifest=manifest)
