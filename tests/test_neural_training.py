from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import pytest

torch = pytest.importorskip("torch")

from ensemble_learning import neural_training, tracking
from ensemble_learning.contracts import validate_sequence_frame  # noqa: E402, RUF100
from ensemble_learning.feature_contract import FeatureContract  # noqa: E402, RUF100
from ensemble_learning.neural_training import (  # noqa: E402, RUF100
    _training_validation_split,
    _WindowDataset,
    normalizer_sha256,
    run_neural_experiment,
    validate_checkpoint_preprocessor,
)
from ensemble_learning.pairing import paired_metrics  # noqa: E402, RUF100
from ensemble_learning.sequences import CausalWindows  # noqa: E402, RUF100
from ensemble_learning.tracking import run_walk_forward  # noqa: E402, RUF100

TZ = ZoneInfo("America/Sao_Paulo")


@pytest.fixture(autouse=True)
def allow_synthetic_snapshot_contracts(monkeypatch):
    def resolve_synthetic(path, **_kwargs):
        columns = pd.read_csv(path, nrows=0).columns
        features = tuple(sorted(name for name in columns if name.startswith("x_")))
        return FeatureContract("synthetic-test-snapshot", features, "synthetic-test")

    monkeypatch.setattr(neural_training, "contract_for_snapshot", resolve_synthetic)
    monkeypatch.setattr(tracking, "contract_for_snapshot", resolve_synthetic)


def test_checkpoint_preprocessor_rejects_feature_or_normalizer_mismatch():
    normalizer = {"median": [1.0, 2.0], "mean": [1.0, 2.0], "scale": [1.0, 2.0]}
    checkpoint = {"feature_columns": ["x_a", "x_b"], "normalizer": normalizer}
    validate_checkpoint_preprocessor(checkpoint, ["x_a", "x_b"], normalizer)
    with pytest.raises(ValueError, match="feature order"):
        validate_checkpoint_preprocessor(checkpoint, ["x_b", "x_a"], normalizer)
    with pytest.raises(ValueError, match="normalizer"):
        validate_checkpoint_preprocessor(checkpoint, ["x_a", "x_b"], {})


def test_normalizer_hash_preserves_feature_order_and_numeric_parameters():
    normalizer = {"median": [1.0, 2.0], "mean": [1.0, 2.0], "scale": [1.0, 2.0]}
    forward = normalizer_sha256(["x_a", "x_b"], normalizer)
    assert forward == normalizer_sha256(["x_a", "x_b"], normalizer)
    assert forward != normalizer_sha256(["x_b", "x_a"], normalizer)
    changed = {**normalizer, "mean": [1.0, 2.0000001]}
    assert forward != normalizer_sha256(["x_a", "x_b"], changed)


@pytest.mark.parametrize("refit", [True, False])
def test_prediction_uses_normalizer_of_fitted_weights(tmp_path, monkeypatch, refit):
    raw = _neural_development_frame()
    # The later session in each month shifts the complete training block away
    # from the earlier inner-fit partition.
    raw["x_signal"] += raw.session_date.str[5:7].astype(int) * 100.0
    raw.loc[raw.session_date.str.endswith("-06"), "x_signal"] += 50.0
    path = tmp_path / "development.csv"
    raw.to_csv(path, index=False)
    frame = validate_sequence_frame(pd.read_csv(path))
    calls = []
    original = neural_training._build_dataset

    def capture(*args, **kwargs):
        calls.append(kwargs["normalizer"])
        return original(*args, **kwargs)

    monkeypatch.setattr(neural_training, "_build_dataset", capture)
    run_neural_experiment(
        frame, architecture="mlp", strategy="mtl", data_path=path,
        results_root=tmp_path / "results", seed=17, device_name="cpu",
        epochs=1, patience=1, batch_size=16, hidden_size=4,
        refit_after_early_stopping=refit,
    )
    assert len(calls) == 16
    for offset in range(0, len(calls), 4):
        inner, full, validation, prediction = calls[offset:offset + 4]
        assert inner != full
        assert validation == inner
        assert prediction == (full if refit else inner)


def _neural_development_frame():
    rows = []
    for month in range(1, 6):
        for day in (5, 6):
            session = f"2026-{month:02d}-{day:02d}"
            start = datetime.fromisoformat(f"{session}T09:01:00").replace(tzinfo=TZ)
            for minute in range(70):
                decision = start + timedelta(minutes=minute)
                label = minute % 2
                row = {
                    "instrument": "SYNTH", "session_date": session,
                    "decision_time": decision, "features_available_at": decision,
                    "x_signal": float((minute % 7) - 3),
                }
                for horizon in (5, 10, 15):
                    row[f"y_{horizon}m"] = label
                    row[f"label_info_start_{horizon}m"] = datetime.fromisoformat(
                        f"{session}T09:00:00"
                    ).replace(tzinfo=TZ)
                    row[f"label_info_end_{horizon}m"] = datetime.fromisoformat(
                        f"{session}T18:01:00"
                    ).replace(tzinfo=TZ)
                    row[f"label_known_at_{horizon}m"] = datetime.fromisoformat(
                        f"{session}T18:02:00"
                    ).replace(tzinfo=TZ)
                rows.append(row)
    return pd.DataFrame(rows)


def test_window_dataset_materializes_causal_slots_and_missing_mask():
    windows = CausalWindows(
        row_indices=np.array([[0, -1, 2], [1, 2, 3]], dtype=np.int64),
        anchors=pd.DataFrame({"y_5m": [1, 0]}),
        observed_candles=np.array([2, 3]),
    )
    values = np.array([[1.0, 10.0], [2.0, 20.0], [3.0, 30.0], [4.0, 40.0]],
                      dtype=np.float32)
    dataset = _WindowDataset(windows, values, ["y_5m"])
    features, target = dataset[0]
    np.testing.assert_array_equal(features.numpy(), np.array([
        [1.0, 10.0, 1.0], [0.0, 0.0, 0.0], [3.0, 30.0, 1.0],
    ], dtype=np.float32))
    assert target.item() == 1
    assert dataset.feature_tensor_bytes == 2 * 3 * 3 * np.dtype(np.float32).itemsize


def test_purge_keeps_context_but_removes_labels_at_validation_boundary():
    frame = validate_sequence_frame(_neural_development_frame())
    frame = frame.loc[frame.session_date.str.startswith("2026-01")].copy()
    boundary = frame.loc[frame.session_date.eq("2026-01-06"), "decision_time"].min()
    fit_mask = frame.session_date.eq("2026-01-05")
    for horizon in (5, 10, 15):
        frame.loc[fit_mask, f"label_known_at_{horizon}m"] = boundary
    fit, validation = _training_validation_split(frame, validation_fraction=.5)
    assert len(fit) == 70 and len(validation) == 70
    assert fit[["y_5m", "y_10m", "y_15m"]].isna().all().all()


@pytest.mark.parametrize("architecture", ["mlp", "cnn1d", "lstm", "gru"])
@pytest.mark.parametrize("strategy", ["independent", "mtl"])
def test_neural_walk_forward_records_b0_predictions_and_artifacts(
    tmp_path, architecture, strategy,
):
    raw = _neural_development_frame()
    data_path = tmp_path / "development.csv"
    raw.to_csv(data_path, index=False)
    frame = validate_sequence_frame(pd.read_csv(data_path))
    output = run_neural_experiment(
        frame, architecture=architecture, strategy=strategy, data_path=data_path,
        results_root=tmp_path / "results", seed=17, device_name="cpu",
        epochs=1, patience=1, batch_size=16, hidden_size=4,
    )
    required = {
        "config.yaml", "manifest.json", "metrics.json", "metrics_by_horizon.csv",
        "metrics_by_fold_horizon.csv", "metrics_by_session.csv",
        "metrics_by_instrument.csv", "predictions.parquet", "training_history.csv",
        "training_summary.json", "checkpoints",
    }
    assert required <= {path.name for path in output.iterdir()}
    predictions = pd.read_parquet(output / "predictions.parquet")
    manifest = __import__("json").loads((output / "manifest.json").read_text())
    training_summary = __import__("json").loads(
        (output / "training_summary.json").read_text()
    )
    history = pd.read_csv(output / "training_history.csv")
    assert set(predictions.scale) == {"5m", "10m", "15m"}
    assert set(predictions.fold) == {"fold01", "fold02", "fold03", "fold04"}
    assert predictions.session_date.astype(str).max() <= "2026-05-31"
    assert predictions.target_protocol.eq("b0_retrospective").all()
    assert predictions.p_up.between(0, 1).all()
    assert predictions.p_down.between(0, 1).all()
    assert manifest["test_june_accessed"] is False
    assert manifest["target_columns_used_as_features"] is False
    assert all(
        fit["fit_end"] < fit["inner_validation_start"]
        <= fit["inner_validation_end"] < fit["oof_start"]
        for fit in training_summary["fold_fits"]
    )
    assert all(fit["refit_after_early_stopping"] for fit in training_summary["fold_fits"])
    diagnostic_columns = {
        "experiment_id", "phase", "n_train", "n_validation",
        "optimization_train_loss", "diagnostic_train_loss",
        "diagnostic_validation_loss", "train_mcc", "validation_mcc",
        "optimization_loss_aggregation", "diagnostic_loss_aggregation",
        "mtl_diagnostic_train_loss_mean", "mtl_diagnostic_validation_loss_mean",
        "train_accuracy", "validation_accuracy", "train_macro_f1",
        "validation_macro_f1", "train_log_loss", "validation_log_loss",
        "train_brier", "validation_brier", "train_ece", "validation_ece",
        "generalization_gap_mcc",
        "generalization_gap_accuracy", "generalization_gap_loss",
        "generalization_gap_ece",
    }
    assert diagnostic_columns <= set(history.columns)
    assert set(history.phase) == {"inner_early_stopping", "full_block_refit"}
    inner_history = history.loc[history.phase.eq("inner_early_stopping")]
    refit_history = history.loc[history.phase.eq("full_block_refit")]
    assert inner_history.train_mcc.notna().all()
    assert inner_history.validation_mcc.notna().all()
    assert refit_history.train_mcc.isna().all()
    assert refit_history.validation_mcc.isna().all()
    if strategy == "mtl":
        assert inner_history.mtl_diagnostic_train_loss_mean.notna().all()
        assert inner_history.mtl_diagnostic_validation_loss_mean.notna().all()
    else:
        assert inner_history.mtl_diagnostic_train_loss_mean.isna().all()
        assert inner_history.mtl_diagnostic_validation_loss_mean.isna().all()
    np.testing.assert_allclose(
        inner_history.generalization_gap_mcc,
        inner_history.train_mcc - inner_history.validation_mcc,
        atol=1e-15,
    )
    np.testing.assert_allclose(
        inner_history.generalization_gap_accuracy,
        inner_history.train_accuracy - inner_history.validation_accuracy,
        atol=1e-15,
    )
    np.testing.assert_allclose(
        inner_history.generalization_gap_loss,
        inner_history.diagnostic_validation_loss - inner_history.diagnostic_train_loss,
        atol=1e-15,
    )
    np.testing.assert_allclose(
        inner_history.generalization_gap_ece,
        inner_history.validation_ece - inner_history.train_ece,
        atol=1e-15,
    )
    checkpoint_name = (
        f"fold01_{architecture}_{strategy}_5m_refit_best.pt" if strategy == "independent"
        else f"fold01_{architecture}_{strategy}_5m_10m_15m_refit_best.pt"
    )
    checkpoint = torch.load(output / "checkpoints" / checkpoint_name,
                            map_location="cpu", weights_only=True)
    assert checkpoint["fold"] == "fold01"
    assert checkpoint["phase"] == "full_purged_fold_train_refit"
    assert checkpoint["snapshot_sha256"] == __import__("hashlib").sha256(
        data_path.read_bytes()
    ).hexdigest()
    assert checkpoint["normalizer_sha256"] == normalizer_sha256(
        checkpoint["feature_columns"], checkpoint["normalizer"]
    )
    assert all(
        fit["refit_epochs"] == fit["best_epoch"]
        and fit["n_full_purged_train_anchors"] >= fit["n_fit_anchors"]
        and fit["refit_train_end"] < fit["oof_start"]
        for fit in training_summary["fold_fits"]
    )
    assert len(list((output / "checkpoints").glob("*_best.pt"))) == (
        24 if strategy == "independent" else 8
    )


def test_same_seed_reproduces_and_pairs_independent_with_mtl(tmp_path):
    raw = _neural_development_frame()
    raw.loc[(raw.decision_time.dt.hour == 9) & (raw.decision_time.dt.minute < 30),
            ["y_5m", "y_10m", "y_15m"]] = np.nan
    data_path = tmp_path / "development.csv"
    raw.to_csv(data_path, index=False)
    frame = validate_sequence_frame(pd.read_csv(data_path))
    outputs = {}
    for strategy in ("independent", "mtl", "independent"):
        outputs[strategy, len(outputs)] = run_neural_experiment(
            frame, architecture="mlp", strategy=strategy, data_path=data_path,
            results_root=tmp_path / "results", seed=29, device_name="cpu",
            epochs=1, patience=1, batch_size=16, hidden_size=4,
        )
    first = pd.read_parquet(outputs[("independent", 0)] / "predictions.parquet")
    joint = pd.read_parquet(outputs[("mtl", 1)] / "predictions.parquet")
    repeat = pd.read_parquet(outputs[("independent", 2)] / "predictions.parquet")
    classical = run_walk_forward(frame, data_path=data_path, results_root=tmp_path / "results")
    baseline = pd.read_parquet(classical / "predictions.parquet")
    paired, comparison = paired_metrics(baseline, first)
    assert len(paired) == len(baseline) == len(first)
    assert (comparison.available_left == comparison.available_right).all()
    keys = ["sample_id", "fold", "scale", "seed"]
    assert first.sort_values(keys)[keys].reset_index(drop=True).equals(
        joint.sort_values(keys)[keys].reset_index(drop=True)
    )
    pd.testing.assert_series_equal(
        first.sort_values(keys).p_up.reset_index(drop=True),
        repeat.sort_values(keys).p_up.reset_index(drop=True),
        check_exact=True,
    )


def test_neural_refit_can_be_disabled_explicitly(tmp_path):
    raw = _neural_development_frame()
    data_path = tmp_path / "development.csv"
    raw.to_csv(data_path, index=False)
    frame = validate_sequence_frame(pd.read_csv(data_path))
    output = run_neural_experiment(
        frame, architecture="mlp", strategy="mtl", data_path=data_path,
        results_root=tmp_path / "results", seed=11, device_name="cpu",
        epochs=1, patience=1, batch_size=16, hidden_size=4,
        refit_after_early_stopping=False,
    )
    summary = __import__("json").loads((output / "training_summary.json").read_text())
    assert not any(fit["refit_after_early_stopping"] for fit in summary["fold_fits"])
    assert all(fit["refit_fit_anchors"] == 0 for fit in summary["fold_fits"])


def test_neural_runner_rejects_june_before_training(tmp_path):
    frame = _neural_development_frame()
    june = frame.iloc[[0]].copy()
    june["session_date"] = "2026-06-01"
    with pytest.raises(ValueError, match="June is reserved"):
        run_neural_experiment(
            pd.concat([frame, june], ignore_index=True), architecture="mlp",
            strategy="independent", data_path=__file__, results_root=tmp_path,
            epochs=1, patience=1,
        )


def test_dame_target_ablation_pairs_identical_anchors(tmp_path):
    raw = _neural_development_frame()
    data_path = tmp_path / "development.csv"
    raw.to_csv(data_path, index=False)
    frame = validate_sequence_frame(pd.read_csv(data_path))
    reference = None
    keys = ["instrument", "session_date", "decision_time", "fold", "scale", "y_true"]
    for strategy, aux in [
        ("independent", ()), ("mtl", (10,)), ("mtl", (15,)), ("mtl", (10, 15)),
    ]:
        output = run_neural_experiment(
            frame, architecture="gru", strategy=strategy, data_path=data_path,
            results_root=tmp_path / "results", seed=42, device_name="cpu",
            epochs=2, patience=1, batch_size=16, hidden_size=4,
            target_horizon=5, auxiliary_horizons=aux,
        )
        pred = pd.read_parquet(output / "predictions.parquet")
        assert set(pred.scale) == {f"{h}m" for h in (5, *aux)}
        paired = pred.loc[pred.scale == "5m", keys].sort_values(keys).reset_index(drop=True)
        if reference is None:
            reference = paired
        else:
            pd.testing.assert_frame_equal(reference, paired)
        summary = __import__("json").loads((output / "training_summary.json").read_text())
        assert all(fit["checkpoint_selection_horizon"] == 5 for fit in summary["fold_fits"])
        history = pd.read_csv(output / "training_history.csv")
        primary = history.loc[
            (history.phase == "inner_early_stopping") & (history.horizon.astype(str) == "5")
        ]
        assert not primary.empty
        assert (primary.checkpoint_selection_loss - primary.validation_loss).abs().max() < 1e-10


def test_prior_session_policy_preserves_historical_fold_population_without_fit():
    from ensemble_learning.tracking import walk_forward_folds

    frame = validate_sequence_frame(_neural_development_frame())
    historical = walk_forward_folds(frame)
    revised = walk_forward_folds(frame, label_availability_policy="prior_session")
    assert len(historical) == len(revised) == 4
    for old, new in zip(historical, revised, strict=True):
        for key in ("train", "oof"):
            pd.testing.assert_frame_equal(old[key], new[key])
        old_fit, old_val = _training_validation_split(old["train"], validation_fraction=.5)
        new_fit, new_val = _training_validation_split(
            new["train"], validation_fraction=.5, label_availability_policy="prior_session",
        )
        pd.testing.assert_frame_equal(old_fit, new_fit)
        pd.testing.assert_frame_equal(old_val, new_val)
