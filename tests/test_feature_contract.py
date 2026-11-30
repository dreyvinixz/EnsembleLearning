import hashlib
import json

import pandas as pd
import pytest

from ensemble_learning import feature_contract
from ensemble_learning.feature_contract import (
    FeatureContract,
    explicit_feature_matrix,
    load_authorized_snapshot,
    require_frame_matches_snapshot,
)
from ensemble_learning.validation import validate_feature_allowlist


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


def test_regression_for_previous_self_authorizing_feature_list():
    discovered = ["x_authorized", "x_injected"]
    # This reproduces the former runner call: comparing the discovered list to
    # itself passes, even though the second name is not in the trusted contract.
    validate_feature_allowlist(discovered, discovered)
    authorized = FeatureContract("a" * 64, ("x_authorized",), "regression")
    data = pd.DataFrame({"session_date": ["2026-05-01"],
                         "x_authorized": [1.0], "x_injected": [2.0]})
    with pytest.raises(ValueError, match="extra"):
        explicit_feature_matrix(data, authorized)


def test_f1_accepts_all_51_manifest_features_and_preserves_manifest_order():
    names = tuple(f"x_feature_{i:02d}" for i in range(51))
    authorized = FeatureContract("b" * 64, names, "F1-51")
    data = pd.DataFrame({"session_date": ["2026-05-01"],
                         **{name: [float(i)] for i, name in reversed(list(enumerate(names)))}})
    matrix = explicit_feature_matrix(data, authorized)
    assert matrix.shape == (1, 51)
    assert tuple(matrix.columns) == names


def test_f0_resolver_keeps_legacy_alphabetical_feature_order(tmp_path, monkeypatch):
    snapshot = tmp_path / "f0.csv"
    pd.DataFrame({"x_z": [1], "y_5m": [0], "x_a": [2], "x_m": [3]}).to_csv(
        snapshot, index=False
    )
    sha = lambda path: hashlib.sha256(path.read_bytes()).hexdigest()
    monkeypatch.setattr(feature_contract, "F0_SHA256", sha(snapshot))
    monkeypatch.setattr(feature_contract, "F1_SHA256", "not-f1")
    resolved = feature_contract.contract_for_snapshot(snapshot)
    assert resolved.contract_id == "F0-historical"
    assert resolved.features == ("x_a", "x_m", "x_z")
    loaded, loaded_contract = load_authorized_snapshot(snapshot)
    assert loaded_contract == resolved
    assert tuple(sorted(c for c in loaded if c.startswith("x_"))) == resolved.features
    with pytest.raises(ValueError, match="differs from the hash-authorized snapshot"):
        require_frame_matches_snapshot(
            loaded.assign(x_a=999), loaded, validator=lambda data: data
        )


def test_authorized_snapshot_prefix_parses_no_rows_after_session_cutoff(tmp_path, monkeypatch):
    snapshot = tmp_path / "f0-prefix.csv"
    snapshot.write_text(
        "session_date,x_signal,y_5m\n2026-04-30,1.0,1\n2026-05-01,SECRET_MAY_VALUE,0\n",
        encoding="utf-8",
    )
    sha = lambda path: hashlib.sha256(path.read_bytes()).hexdigest()
    monkeypatch.setattr(feature_contract, "F0_SHA256", sha(snapshot))
    monkeypatch.setattr(feature_contract, "F1_SHA256", "not-f1")
    frame, resolved = load_authorized_snapshot(snapshot, through_session="2026-04-30")
    assert resolved.features == ("x_signal",)
    assert frame.session_date.tolist() == ["2026-04-30"]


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
    names = [f"x_feature_{i:02d}" for i in range(51)]
    payload = {"snapshot_sha256": "", "features_ordered": names}
    payload["snapshot_sha256"] = hashlib.sha256(snapshot.read_bytes()).hexdigest()
    manifest.write_text(json.dumps(payload), encoding="utf-8")
    sha = lambda path: hashlib.sha256(path.read_bytes()).hexdigest()
    monkeypatch.setattr(feature_contract, "F1_SHA256", sha(snapshot))
    monkeypatch.setattr(feature_contract, "F1_MANIFEST_SHA256", sha(manifest))
    monkeypatch.setattr(feature_contract, "F0_SHA256", "not-f0")
    assert feature_contract.contract_for_snapshot(snapshot, manifest=manifest).features == tuple(names)

    manifest.write_text(json.dumps({**payload, "snapshot_sha256": "another-snapshot"}), encoding="utf-8")
    with pytest.raises(ValueError, match="manifest hash"):
        feature_contract.contract_for_snapshot(snapshot, manifest=manifest)
    monkeypatch.setattr(feature_contract, "F1_MANIFEST_SHA256", sha(manifest))
    with pytest.raises(ValueError, match="manifest does not identify"):
        feature_contract.contract_for_snapshot(snapshot, manifest=manifest)
