from datetime import date, timedelta

import pandas as pd
import pytest

from ensemble_learning.feature_screening import (
    InternalFold,
    average_normalized_rankings,
    build_internal_folds,
    jaccard,
    sample_key_digest,
)
from scripts.run_feature_selection_screening import internal_anchor_splits


def test_summary_records_each_feature_and_fold_local_tiebreak(tmp_path, monkeypatch):
    import json

    from scripts import run_feature_selection_screening as runner

    metrics = pd.DataFrame([
        {"fold": "fold01", "horizon_minutes": 5, "representation": "F3_MI",
         "method": "mutual_information", "classifier": "logreg", "configuration": '{"k": 2}',
         "validation_mcc": 0.5, "n_features_or_components": 2, "status": "ok"},
        {"fold": "fold01", "horizon_minutes": 5, "representation": "F3_MI",
         "method": "mutual_information", "classifier": "logreg", "configuration": '{"k": 1}',
         "validation_mcc": 0.5, "n_features_or_components": 1, "status": "ok"},
        {"fold": "fold01", "horizon_minutes": 5, "representation": "F3_boruta",
         "method": "boruta", "classifier": "logreg", "configuration": '{"max_iter": 30}',
         "validation_mcc": 0.9, "n_features_or_components": 1, "status": "ok",
         "selector_converged": False, "selector_blocker": "tentative features remain"},
    ])
    selections = pd.DataFrame([
        {"fold": fold, "horizon_minutes": 5, "representation": "F3_MI",
         "method": "mutual_information", "configuration": '{"k": 2}',
         "selected_features": json.dumps(features)}
        for fold, features in (("fold01", ["x_a", "x_b"]), ("fold02", ["x_a", "x_c"]))
    ] + [{"fold": "fold01", "horizon_minutes": 5, "representation": "F3_boruta",
          "method": "boruta", "configuration": '{"max_iter": 30}',
          "selected_features": json.dumps(["x_d"])}])
    metrics.to_csv(tmp_path / "metrics_by_candidate.csv", index=False)
    selections.to_csv(tmp_path / "selected_features_by_fold.csv", index=False)
    pd.DataFrame([{"fold": "fold01", "horizon_minutes": 5, "feature": "x_d", "status": "confirmed"},
                  {"fold": "fold01", "horizon_minutes": 5, "feature": "x_e", "status": "tentative"}]
                 ).to_csv(tmp_path / "boruta_features_by_fold.csv", index=False)
    monkeypatch.setattr(runner, "plot_outputs", lambda *args: None)
    runner.build_summaries(tmp_path)
    stability = pd.read_csv(tmp_path / "selection_stability.csv").set_index("feature")
    assert set(stability.index) == {"x_a", "x_b", "x_c", "x_d"}
    assert stability.loc["x_a", "selection_frequency"] == 1.0
    assert stability.loc["x_b", "selection_frequency"] == 0.5
    assert stability.loc["x_a", "cross_fold_mean_jaccard"] == pytest.approx(1 / 3)
    pairwise = pd.read_csv(tmp_path / "selection_stability_pairwise.csv")
    assert pairwise.loc[0, "jaccard"] == pytest.approx(1 / 3)
    choices = json.loads((tmp_path / "candidate_choices_by_fold.json").read_text())
    assert json.loads(choices[0]["configuration"]) == {"k": 1}
    assert choices[0]["representation"] == "F3_MI"
    report = (tmp_path / "REPORT.md").read_text(encoding="utf-8")
    assert "## Seletores com decisão incompleta" in report
    assert "1 confirmados, 1 tentativos" in report
    executive = (tmp_path / "RESUMO.md").read_text(encoding="utf-8")
    assert "Boruta foi removido das escolhas locais" in executive
    assert "MCC médio de validação interna" in executive


def test_candidate_fit_persists_metrics_and_selector(tmp_path):
    import joblib
    import numpy as np

    from ensemble_learning.feature_contract import FeatureContract
    from ensemble_learning.feature_selection import Selector
    from scripts.run_feature_selection_screening import fit_candidate

    rng = np.random.default_rng(42)
    data = pd.DataFrame(rng.normal(size=(80, 4)), columns=[f"x_{i}" for i in range(4)])
    labels = (data.x_0 > 0).astype(int).to_numpy()
    contract = FeatureContract("synthetic", tuple(data.columns), "synthetic")
    selector = Selector("pca", n_components=2, contract=contract).fit(data.iloc[:60])
    train = selector.transform(data.iloc[:60])
    validation = selector.transform(data.iloc[60:])
    fitted_dir = tmp_path / "fitted"
    fitted_dir.mkdir()
    metrics, selections, runtimes = [], [], []
    fit_candidate(
        fold="fold01", horizon=5, representation="F5_PCA", method="pca",
        config={"n_components": 2}, classifier_name="logreg",
        selected_features=tuple(train.columns), selector_fit_seconds=0.1, selector=selector,
        x_train=train, y_train=labels[:60], x_validation=validation, y_validation=labels[60:],
        train_keys="train", validation_keys="validation", fitted_dir=fitted_dir,
        metrics_rows=metrics, selections=selections, runtime_rows=runtimes,
    )
    assert len(metrics) == 1 and metrics[0]["status"] == "ok"
    assert pd.read_csv(tmp_path / "metrics_by_candidate.csv").shape[0] == 1
    restored = joblib.load(next(fitted_dir.glob("*.joblib")))
    np.testing.assert_allclose(restored.transform(data.iloc[60:]), validation)


def test_screening_runner_synthetic_one_fold(tmp_path, monkeypatch):
    import numpy as np

    from ensemble_learning.feature_contract import FeatureContract
    from ensemble_learning.feature_selection import Selector
    from scripts import run_feature_selection_screening as runner

    rng = np.random.default_rng(42)
    names = tuple(f"x_{i:02d}" for i in range(51))
    rows = []
    for day in pd.date_range("2026-01-05", periods=6, freq="B"):
        session = day.strftime("%Y-%m-%d")
        for decision in pd.date_range(day + pd.Timedelta(hours=12, minutes=1), periods=80, freq="min", tz="UTC"):
            values = rng.normal(size=51)
            row = {"instrument": "SYNTH", "session_date": session,
                   "decision_time": decision, "features_available_at": decision}
            row.update(dict(zip(names, values, strict=True)))
            for h in (5, 10, 15):
                row[f"y_{h}m"] = int(values[0] + rng.normal() > 0)
                row[f"label_info_end_{h}m"] = decision
                row[f"label_known_at_{h}m"] = decision
            rows.append(row)
    data = pd.DataFrame(rows)
    c0 = FeatureContract("synthetic-f0", names[:21], "synthetic-f0")
    c1 = FeatureContract("synthetic-f1", names, "synthetic-f1")
    fold = InternalFold(
        fold="fold01", allowed_context=data, fit_context=data[data.session_date < "2026-01-12"],
        validation_context=data[data.session_date == "2026-01-12"],
        outer_cutoff=pd.Timestamp("2026-02-01", tz="UTC"),
        inner_cutoff=pd.Timestamp("2026-01-12", tz="UTC"), validation_sessions=("2026-01-12",),
    )
    monkeypatch.setattr(runner, "load_development_snapshots", lambda: (
        data, data, data.loc[:, list(names[:21])], data.loc[:, list(names)], c0, c1
    ))
    monkeypatch.setattr(runner, "build_internal_folds", lambda _: (fold,))
    monkeypatch.setattr(runner, "TOP_K", (10,))
    monkeypatch.setattr(runner, "CLASSIFIERS", ("logreg",))
    monkeypatch.setattr(runner, "plot_outputs", lambda *args: None)
    monkeypatch.setattr(runner, "sha256", lambda _: "synthetic-hash")

    def quick_boruta(self, x, y):
        self.confirmed_ = self.features_in[:2]
        self.rejected_ = self.features_in[2:]
        self.tentative_ = ()
        self.iterations_run_ = self.max_iter
        self.converged_ = True
        return (0, 1)

    monkeypatch.setattr(Selector, "_boruta", quick_boruta)
    output = tmp_path / "synthetic-screen"
    runner.run(output)
    metrics = pd.read_csv(output / "metrics_by_candidate.csv")
    assert set(metrics.method) == {"none", "pca", "mutual_information", "mrmr", "l1", "rfe", "boruta"}
    assert set(metrics.horizon_minutes) == {5, 10, 15}
    assert len(pd.read_csv(output / "pca_explained_variance.csv")) == 30
    assert (output / "manifest.json").is_file()


def test_screening_audit_rejects_incomplete_directory(tmp_path):
    from scripts.audit_feature_selection_screening import audit

    (tmp_path / "REPORT.md").write_text("partial", encoding="utf-8")
    result = audit(tmp_path)
    assert result["status"] == "INCOMPLETE"
    assert "metrics_by_candidate.csv" in result["missing_files"]


def test_screening_audit_checks_matrix_keys_and_fitted_hashes(tmp_path):
    import json

    from scripts.audit_feature_selection_screening import (
        EXPECTED,
        REQUIRED,
        audit,
        expected_configurations,
        sha256,
    )

    rows = []
    for fold in ("fold01", "fold02", "fold03", "fold04"):
        for horizon in (5, 10, 15):
            for representation, (method, count) in EXPECTED.items():
                for config in expected_configurations(representation, horizon):
                    for classifier in ("logreg", "xgboost"):
                        rows.append({
                            "fold": fold, "horizon_minutes": horizon, "representation": representation,
                            "method": method, "configuration": json.dumps(config), "classifier": classifier,
                            "status": "ok", "n_train": 10, "n_validation": 5,
                            "train_key_sha256": "train", "validation_key_sha256": "val",
                        })
    for name in REQUIRED:
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("synthetic", encoding="utf-8")
    metrics = tmp_path / "metrics_by_candidate.csv"
    pd.DataFrame(rows).to_csv(metrics, index=False)
    fitted_dir = tmp_path / "fitted"
    fitted_dir.mkdir()
    artifact = fitted_dir / "selector.joblib"
    artifact.write_bytes(b"synthetic")
    fitted_manifest = fitted_dir / "fitted_manifest.json"
    fitted_manifest.write_text(json.dumps({"artifacts": [{"path": artifact.name,
                                                          "sha256": sha256(artifact)}]}), encoding="utf-8")
    manifest = {
        "aggregate_artifacts": {metrics.name: sha256(metrics)},
        "fitted_manifest_path": str(fitted_manifest), "fitted_manifest_sha256": sha256(fitted_manifest),
    }
    (tmp_path / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    assert audit(tmp_path)["status"] == "PASS"
    artifact.write_bytes(b"tampered")
    assert any("fitted artifact hash mismatch" in x for x in audit(tmp_path)["failures"])
    artifact.write_bytes(b"synthetic")
    rows[0]["train_key_sha256"] = "wrong"
    pd.DataFrame(rows).to_csv(metrics, index=False)
    assert any("inconsistent train_key_sha256" in x for x in audit(tmp_path)["failures"])
    rows[0]["train_key_sha256"] = "train"
    pd.DataFrame([*rows, rows[0]]).to_csv(metrics, index=False)
    assert any("incomplete classifiers" in x for x in audit(tmp_path)["failures"])


def test_consolidation_checks_source_hash_and_preserves_original(tmp_path, monkeypatch):
    import importlib
    import json
    import sys
    from pathlib import Path

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    module = importlib.import_module("consolidate_feature_screening")
    source = tmp_path / "source"
    source.mkdir()
    names = ("metrics_by_candidate.csv", "selected_features_by_fold.csv", "runtime.csv",
             "pca_explained_variance.csv", "split_digests.json")
    for name in names:
        (source / name).write_text(f"synthetic {name}", encoding="utf-8")
    manifest = {"aggregate_artifacts": {name: module.sha256(source / name) for name in names}}
    (source / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    monkeypatch.setattr(module, "build_summaries", lambda output: (
        output / "REPORT.md").write_text("derived", encoding="utf-8"))
    destination = tmp_path / "consolidated"
    module.consolidate(source, destination)
    assert (source / "metrics_by_candidate.csv").read_text() == "synthetic metrics_by_candidate.csv"
    assert (destination / "REPORT.md").read_text() == "derived"
    derived = json.loads((destination / "manifest.json").read_text())
    assert derived["consolidation_source_manifest_sha256"] == module.sha256(source / "manifest.json")
    (source / names[0]).write_text("modified", encoding="utf-8")
    with pytest.raises(ValueError, match="hash mismatch"):
        module.consolidate(source, tmp_path / "must-not-exist")
    assert not (tmp_path / "must-not-exist").exists()
    sys.modules.pop("consolidate_feature_screening", None)


def test_fold_assembly_refuses_existing_or_nested_destination(tmp_path, monkeypatch):
    import importlib
    import sys
    from pathlib import Path

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    module = importlib.import_module("assemble_feature_screening_folds")
    source = tmp_path / "source"
    source.mkdir()
    fold03 = tmp_path / "fold03"
    fold04 = tmp_path / "fold04"
    with pytest.raises(ValueError, match="Destination must be new"):
        module.assemble(source, fold03, fold04, source / "nested", source)
    with pytest.raises(ValueError, match="Destination must be new"):
        module.assemble(source, fold03, fold04, source, source)
    assert list(source.iterdir()) == []
    sys.modules.pop("assemble_feature_screening_folds", None)


def test_fold_assembly_combines_only_requested_folds(tmp_path, monkeypatch):
    import importlib
    import importlib.metadata
    import json
    import sys
    from pathlib import Path
    from types import SimpleNamespace

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    assembly = importlib.import_module("assemble_feature_screening_folds")
    from audit_feature_selection_screening import EXPECTED, REQUIRED, expected_configurations

    monkeypatch.setattr(assembly.subprocess, "check_output", lambda *a, **k:
                        "5d2654a1491d2e360755fb1586f24f4c8600c956\n")
    monkeypatch.setattr(assembly.subprocess, "run", lambda *a, **k: SimpleNamespace(returncode=0))
    inputs = tmp_path / "inputs"
    wrapper = inputs / "scripts/run_screening_single_fold.py"
    wrapper.parent.mkdir(parents=True)
    wrapper.write_text("synthetic wrapper", encoding="utf-8")
    (inputs / "scripts/run_feature_selection_screening.py").write_text(
        "synthetic execution runner", encoding="utf-8"
    )
    monkeypatch.setattr(assembly, "SINGLE_FOLD_WRAPPER_SHA256", assembly.sha256(wrapper))
    for key, relative in (
        ("f0_sha256", "data/processed/win_2026_single_contract_sequence_jan_may_v1.csv"),
        ("f1_sha256", "data/processed/win_2026_single_contract_sequence_jan_may_f1_v2.csv"),
        ("f1_manifest_sha256", "reports/win_f1_v2/manifest.json"),
    ):
        path = inputs / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(key, encoding="utf-8")
        monkeypatch.setitem(assembly.PINNED, key, assembly.sha256(path))
    sources = [tmp_path / name for name in ("original", "parallel03", "parallel04")]
    for source, folds in zip(sources, (("fold01", "fold02", "fold03"), ("fold03",), ("fold04",)), strict=True):
        source.mkdir()
        fitted = source / "fitted"
        fitted.mkdir()
        rows, splits, pca, selected, runtimes = [], [], [], [], []
        for fold in folds:
            pca.append({"fold": fold, "component": 1})
            artifact = fitted / f"{fold}.joblib"
            artifact.write_bytes(fold.encode())
            artifact.with_suffix(".json").write_text(json.dumps({"fold": fold}), encoding="utf-8")
            for horizon in (5, 10, 15):
                split = {"fold": fold, "horizon_minutes": horizon, "f0_f1_keys_equal": True,
                         "n_train": 10, "n_validation": 5, "train_key_sha256": "train",
                         "validation_key_sha256": "val"}
                splits.append(split)
                for representation, (method, count) in EXPECTED.items():
                    for config in expected_configurations(representation, horizon):
                        for classifier in ("logreg", "xgboost"):
                            rows.append({**split, "representation": representation, "method": method,
                                         "configuration": json.dumps(config), "classifier": classifier, "status": "ok"})
                            selected.append({"fold": fold, "selected_features": "[]"})
                            runtimes.append({"fold": fold, "method": method})
        for name, data in (("metrics_by_candidate.csv", rows), ("selected_features_by_fold.csv", selected),
                           ("runtime.csv", runtimes), ("pca_explained_variance.csv", pca)):
            pd.DataFrame(data).to_csv(source / name, index=False)
        (source / "split_digests.json").write_text(json.dumps(splits), encoding="utf-8")
        fitted_manifest = fitted / "fitted_manifest.json"
        fitted_manifest.write_text(json.dumps({"artifacts": [
            {"path": p.name, "sha256": assembly.sha256(p)} for p in fitted.glob("*.joblib")
        ]}), encoding="utf-8")
        manifest = {**assembly.PINNED, "seed": 42, "protocol": "docs/feature-selection-screening-v1.md",
                    "packages": {name: importlib.metadata.version(name) for name in
                                 ("numpy", "pandas", "scikit-learn", "xgboost", "scipy", "joblib")},
                    "aggregate_artifacts": {}, "fitted_manifest_path": str(fitted_manifest),
                    "fitted_manifest_sha256": assembly.sha256(fitted_manifest)}
        (source / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

    def fake_summaries(destination):
        for name in REQUIRED:
            path = destination / name
            if not path.exists():
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text("synthetic", encoding="utf-8")

    monkeypatch.setattr(assembly, "build_summaries", fake_summaries)
    monkeypatch.setattr(assembly, "audit_details", lambda _: {"status": "PASS", "failures": []})
    monkeypatch.setattr(assembly, "export_boruta_status", lambda *args: None)
    output = tmp_path / "assembled"
    assembly.assemble(*sources, output, inputs)
    result = pd.read_csv(output / "metrics_by_candidate.csv")
    assert result.groupby("fold").size().nunique() == 1
    assert json.loads((output / "audit.json").read_text())["status"] == "PASS"
    assert json.loads((output / "audit_details.json").read_text())["status"] == "PASS"
    assert assembly.audit(output)["status"] == "PASS"
    source_copies = json.loads((output / "manifest.json").read_text())["source_snapshot_copies"]
    assert len(source_copies) == 17
    assert all(assembly.sha256(output / item["path"]) == item["sha256"] for item in source_copies)
    assert not any(path.startswith("evidence/") for path in
                   json.loads((output / "manifest.json").read_text())["aggregate_artifacts"])
    (output / source_copies[0]["path"]).write_text("tampered", encoding="utf-8")
    assert assembly.audit(output)["status"] == "FAIL"
    (output / source_copies[0]["path"]).write_bytes(
        (sources[0] / "metrics_by_candidate.csv").read_bytes()
    )
    (output / "audit_details.json").write_text("tampered", encoding="utf-8")
    assert assembly.audit(output)["status"] == "FAIL"
    assert json.loads((output / "manifest.json").read_text())["fold_sources"]["fold03"] == str(sources[1])
    assert json.loads((output / "manifest.json").read_text())["server_output_directory"] == str(output)
    tools = json.loads((output / "manifest.json").read_text())["consolidation_tool_sha256"]
    assert len(tools) == 5 and "execution_runner" in tools and "summary_builder" in tools
    assert "max_iter" in json.loads((output / "manifest.json").read_text())["pca_classifier_parameters"]["logreg"]
    wrapper.write_text("unexpected wrapper", encoding="utf-8")
    with pytest.raises(ValueError, match="Unexpected single-fold execution wrapper"):
        assembly.assemble(*sources, tmp_path / "rejected", inputs)
    assert not (tmp_path / "rejected").exists()
    sys.modules.pop("assemble_feature_screening_folds", None)


def test_boruta_export_preserves_all_three_statuses(tmp_path, monkeypatch):
    import importlib
    import json
    import sys
    from pathlib import Path
    from types import SimpleNamespace

    import joblib

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    module = importlib.import_module("assemble_feature_screening_folds")
    fitted = tmp_path / "fitted"
    fitted.mkdir()
    selector = SimpleNamespace(features_in=("x_a", "x_b", "x_c"), confirmed_=("x_a",),
                               rejected_=("x_b",), tentative_=("x_c",))
    joblib.dump(selector, fitted / "selector.joblib")
    (fitted / "selector.json").write_text(json.dumps({"fold": "fold01", "horizon_minutes": 5,
                                                       "method": "boruta"}), encoding="utf-8")
    metrics = pd.DataFrame([{"fold": "fold01", "horizon_minutes": 5, "method": "boruta", "status": "ok"}])
    module.export_boruta_status(fitted, metrics, tmp_path)
    result = pd.read_csv(tmp_path / "boruta_features_by_fold.csv").set_index("feature")
    assert result.status.to_dict() == {"x_a": "confirmed", "x_b": "rejected", "x_c": "tentative"}
    sys.modules.pop("assemble_feature_screening_folds", None)


def test_provisional_checkpoint_uses_explicit_fold_sources(tmp_path):
    import json

    from scripts.combine_screening_checkpoints import combine

    original, third, fourth = (tmp_path / name for name in ("original.csv", "third.csv", "fourth.csv"))
    pd.DataFrame({"fold": ["fold01", "fold02", "fold03"], "value": [1, 2, 99]}).to_csv(original, index=False)
    pd.DataFrame({"fold": ["fold03"], "value": [3]}).to_csv(third, index=False)
    pd.DataFrame({"fold": ["fold04"], "value": [4]}).to_csv(fourth, index=False)
    output = tmp_path / "combined"
    combine(original, third, fourth, output)
    result = pd.read_csv(output / "checkpoint.csv")
    assert result.value.tolist() == [1, 2, 3, 4]
    assert json.loads((output / "sources.json").read_text())["status"] == "PROVISIONAL"
    with pytest.raises(FileExistsError):
        combine(original, third, fourth, output)


def test_metric_audit_rejects_bad_ranges_and_gap():
    from scripts.audit_feature_screening_results import audit_metrics

    row = {"status": "ok", "n_train": 10, "n_validation": 5, "n_features_or_components": 2,
           "selector_fit_seconds": 0.0, "classifier_fit_seconds": 1.0,
           "generalization_gap_mcc": 0.1}
    for split in ("train", "validation"):
        row.update({f"{split}_mcc": 0.5 if split == "train" else 0.4,
                    f"{split}_accuracy": 0.6, f"{split}_macro_f1": 0.6,
                    f"{split}_brier": 0.2, f"{split}_log_loss": 0.4})
    frame = pd.DataFrame([row])
    assert audit_metrics(frame) == []
    frame.loc[0, "validation_accuracy"] = 1.5
    frame.loc[0, "generalization_gap_mcc"] = 0.7
    errors = audit_metrics(frame)
    assert any("validation_accuracy" in error for error in errors)
    assert any("generalization gap" in error for error in errors)


def development_context():
    rows = []
    current = date(2026, 1, 2)
    while current <= date(2026, 4, 30):
        if current.weekday() < 5:
            session = current.isoformat()
            decision = f"{session}T13:00:00+00:00"
            known = f"{session}T21:02:00+00:00"
            row = {
                "instrument": "SYNTH", "session_date": session,
                "decision_time": decision, "features_available_at": decision,
            }
            for horizon in (5, 10, 15):
                row[f"y_{horizon}m"] = current.day % 2
                row[f"label_info_start_{horizon}m"] = f"{session}T13:00:00+00:00"
                row[f"label_info_end_{horizon}m"] = f"{session}T21:01:00+00:00"
                row[f"label_known_at_{horizon}m"] = known
            rows.append(row)
        current += timedelta(days=1)
    return pd.DataFrame(rows)


def test_internal_folds_are_expanding_and_stop_at_april():
    folds = build_internal_folds(development_context())
    assert [fold.fold for fold in folds] == ["fold01", "fold02", "fold03", "fold04"]
    expected_last_months = [1, 2, 3, 4]
    for fold, month in zip(folds, expected_last_months, strict=True):
        assert pd.to_datetime(fold.allowed_context.session_date).dt.month.max() == month
        assert pd.to_datetime(fold.validation_context.session_date).dt.month.max() == month
        assert fold.validation_sessions[-1] <= "2026-04-30"
        assert fold.fit_context.session_date.max() < fold.validation_context.session_date.min()
        known = pd.to_datetime(
            fold.allowed_context[["label_known_at_5m", "label_known_at_10m",
                                  "label_known_at_15m"]].max(axis=1), utc=True
        )
        assert known.max() < fold.outer_cutoff


def test_may_is_rejected_from_internal_split_builder():
    data = development_context()
    row = data.iloc[[-1]].copy()
    row["session_date"] = "2026-05-04"
    with pytest.raises(ValueError, match="January-April"):
        build_internal_folds(pd.concat([data, row], ignore_index=True))


def test_f4_rank_average_and_ties_follow_canonical_order():
    canonical = ("x_a", "x_b", "x_c")
    rankings = {5: ("x_a", "x_b", "x_c"), 10: ("x_b", "x_a", "x_c"),
                15: ("x_b", "x_a", "x_c")}
    order, _scores = average_normalized_rankings(rankings, canonical)
    assert order == ("x_b", "x_a", "x_c")
    tied_order, tied = average_normalized_rankings(
        {5: ("x_a", "x_b", "x_c"), 10: ("x_b", "x_c", "x_a"),
         15: ("x_c", "x_a", "x_b")}, canonical
    )
    assert len(set(tied.values())) == 1
    assert tied_order == canonical


def test_sample_key_hash_ignores_row_order_and_jaccard_handles_empty_supports():
    data = pd.DataFrame({"instrument": ["B", "A"], "session_date": ["2026-01-02"] * 2,
                         "decision_time": ["2026-01-02T13:01:00Z", "2026-01-02T13:00:00Z"]})
    assert sample_key_digest(data) == sample_key_digest(data.iloc[::-1].reset_index(drop=True))
    assert jaccard(set(), set()) is None
    assert jaccard({"x_a"}, {"x_a", "x_b"}) == 0.5


def test_anchor_splits_preserve_zero_labels_and_horizon_specific_eligibility():
    rows = []
    for session, start in (("2026-01-02", "2026-01-02 12:01Z"),
                           ("2026-01-05", "2026-01-05 12:01Z")):
        times = pd.date_range(start, periods=60, freq="min")
        for position, decision in enumerate(times):
            row = {
                "instrument": "SYNTH", "session_date": session,
                "decision_time": decision.isoformat(),
                "features_available_at": decision.isoformat(), "x_a": float(position),
            }
            for horizon in (5, 10, 15):
                row[f"y_{horizon}m"] = int(horizon == 5)
                row[f"label_info_start_{horizon}m"] = decision.isoformat()
                row[f"label_info_end_{horizon}m"] = decision.isoformat()
                row[f"label_known_at_{horizon}m"] = decision.isoformat()
            rows.append(row)
    context = pd.DataFrame(rows)
    context.loc[context.session_date == "2026-01-05", "y_15m"] = float("nan")
    fit = context.loc[context.session_date == "2026-01-02"].copy()
    validation = context.loc[context.session_date == "2026-01-05"].copy()
    fold = InternalFold(
        fold="synthetic", allowed_context=context, fit_context=fit,
        validation_context=validation, outer_cutoff=pd.Timestamp("2026-02-01", tz="UTC"),
        inner_cutoff=pd.Timestamp("2026-01-05 12:01", tz="UTC"),
        validation_sessions=("2026-01-05",),
    )
    result = internal_anchor_splits(fold, context[["x_a"]])
    assert len(result[5][0]) == 1
    assert result[5][0].y_5m.item() == 1
    assert len(result[10][0]) == 1
    assert result[10][0].y_10m.item() == 0
    assert len(result[15][1]) == 0
