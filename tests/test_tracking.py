import hashlib
from datetime import datetime, timedelta

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import matthews_corrcoef

from ensemble_learning import feature_contract
from ensemble_learning.contracts import validate_frame
from ensemble_learning.tracking import _session_bootstrap_ci, run_walk_forward, walk_forward_folds


def test_session_bootstrap_matches_resampled_session_mcc():
    frame = pd.DataFrame({
        "session_date": ["2026-01-02"] * 3 + ["2026-01-03"] * 2,
        "y_true": [0, 1, 1, 0, 1],
        "p_up": [.1, .8, .4, .7, .9],
    })
    rng = np.random.default_rng(23)
    sessions = frame.session_date.unique()
    scores = []
    for sampled in (rng.choice(sessions, size=len(sessions), replace=True) for _ in range(40)):
        sample = pd.concat([frame.loc[frame.session_date == day] for day in sampled])
        scores.append(matthews_corrcoef(sample.y_true, (sample.p_up >= .5).astype(int)))
    assert _session_bootstrap_ci(frame, seed=23, iterations=40) == [
        float(np.quantile(scores, .025)), float(np.quantile(scores, .975))
    ]


def _development_frame():
    rows = []
    for month in range(1, 6):
        for day in (2, 3):
            session = f"2026-{month:02d}-{day:02d}"
            for minute in range(70):
                t = datetime.fromisoformat(f"{session}T12:01:00+00:00") + timedelta(minutes=minute)
                row = {"instrument": "SYNTH", "session_date": session,
                    "decision_time": t.isoformat(), "features_available_at": t.isoformat(),
                    "x_signal": float(minute % 2), "x_noise": float(day + minute)}
                for horizon in (5, 10, 15):
                    row[f"y_{horizon}m"] = minute % 2
                    row[f"label_info_start_{horizon}m"] = f"{session}T09:00:00+00:00"
                    row[f"label_info_end_{horizon}m"] = f"{session}T18:01:00+00:00"
                    row[f"label_known_at_{horizon}m"] = f"{session}T18:02:00+00:00"
                rows.append(row)
    return pd.DataFrame(rows)


def test_walk_forward_creates_reproducible_artifacts_without_june(tmp_path, monkeypatch):
    raw = _development_frame()
    csv = tmp_path / "dev.csv"
    raw.to_csv(csv, index=False)
    monkeypatch.setattr(feature_contract, "F0_SHA256", hashlib.sha256(csv.read_bytes()).hexdigest())
    frame = validate_frame(pd.read_csv(csv))
    folds = walk_forward_folds(frame)
    assert [fold["fold"] for fold in folds] == ["fold01", "fold02", "fold03", "fold04"]
    assert all(fold["oof"]["session_date"].str.slice(5, 7).max() <= "05" for fold in folds)
    output = run_walk_forward(frame, data_path=csv, results_root=tmp_path / "results", seed=19)
    assert {"config.yaml", "manifest.json", "metrics.json", "metrics_by_horizon.csv",
            "metrics_by_fold_horizon.csv", "metrics_by_session.csv", "metrics_by_instrument.csv",
            "predictions.parquet", "training_history.csv", "checkpoints"}.issubset(
                {path.name for path in output.iterdir()})
    predictions = pd.read_parquet(output / "predictions.parquet")
    assert set(predictions.scale) == {"5m", "10m", "15m"}
    assert predictions.session_date.max() <= "2026-05-31"
    horizon_metrics = pd.read_csv(output / "metrics_by_horizon.csv")
    assert set(horizon_metrics.evaluation_set) == {"development_oof_feb_apr", "may_validation"}
    with pytest.raises(FileExistsError):
        run_walk_forward(frame, data_path=csv, results_root=tmp_path / "results",
                         seed=19, experiment_id=output.name)


def test_walk_forward_rejects_june_rows():
    frame = _development_frame()
    june = frame.iloc[[0]].copy()
    june["session_date"] = "2026-06-01"
    with pytest.raises(ValueError, match="Jan-May"):
        from ensemble_learning.tracking import run_walk_forward
        run_walk_forward(pd.concat([frame, june]), data_path=__file__, results_root="unused")


def test_gaussian_nb_walk_forward_matches_existing_keys(tmp_path, monkeypatch):
    from ensemble_learning.pairing import paired_metrics

    raw = _development_frame()
    csv = tmp_path / "dev.csv"
    raw.to_csv(csv, index=False)
    monkeypatch.setattr(feature_contract, "F0_SHA256", hashlib.sha256(csv.read_bytes()).hexdigest())
    frame = validate_frame(pd.read_csv(csv))
    results = tmp_path / "results"
    nb = run_walk_forward(frame, model_name="gaussian_nb", data_path=csv, results_root=results)
    lr = run_walk_forward(frame, model_name="logreg", data_path=csv, results_root=results)
    left = pd.read_parquet(nb / "predictions.parquet")
    right = pd.read_parquet(lr / "predictions.parquet")
    paired, _ = paired_metrics(left, right)
    assert len(paired) == len(left) == len(right)
    assert set(left.scale) == {"5m", "10m", "15m"}
    assert set(left.fold) == {"fold01", "fold02", "fold03", "fold04"}
    assert left.p_up.between(0, 1).all()
    assert len(list((nb / "checkpoints").glob("*.joblib"))) == 12


def test_decision_tree_walk_forward_records_complexity_and_aligned_predictions(tmp_path, monkeypatch):
    from ensemble_learning.pairing import paired_metrics
    from scripts.validate_monthly_predictions import expected_predictions

    raw = _development_frame()
    csv = tmp_path / "dev.csv"
    raw.to_csv(csv, index=False)
    digest = hashlib.sha256(csv.read_bytes()).hexdigest()
    monkeypatch.setattr(feature_contract, "F0_SHA256", digest)
    monkeypatch.setattr("scripts.validate_monthly_predictions.SHA256", digest)
    output = run_walk_forward(
        raw, model_name="decision_tree", data_path=csv, results_root=tmp_path / "results"
    )
    predictions = pd.read_parquet(output / "predictions.parquet")
    paired, _ = paired_metrics(expected_predictions(csv), predictions)
    assert len(paired) == len(predictions) > 0

    history = pd.read_csv(output / "training_history.csv")
    assert len(history) == 12
    assert history[["fold", "horizon"]].drop_duplicates().shape[0] == 12
    assert history.max_depth.eq(5).all()
    assert history.min_samples_leaf.eq(50).all()
    assert history.depth.between(0, 5).all()
    assert history.leaf_count.between(1, 32).all()
    assert history.leaf_count.le((history.train_rows // 50).clip(lower=1)).all()


@pytest.mark.parametrize("model_name", ["catboost", "lightgbm"])
def test_boosting_walk_forward_preserves_prediction_population(tmp_path, monkeypatch, model_name):
    from ensemble_learning.pairing import paired_metrics
    from scripts.validate_monthly_predictions import expected_predictions

    raw = _development_frame()
    csv = tmp_path / "dev.csv"
    raw.to_csv(csv, index=False)
    digest = hashlib.sha256(csv.read_bytes()).hexdigest()
    monkeypatch.setattr(feature_contract, "F0_SHA256", digest)
    monkeypatch.setattr("scripts.validate_monthly_predictions.SHA256", digest)

    output = run_walk_forward(
        raw, model_name=model_name, data_path=csv, results_root=tmp_path / "results"
    )
    predictions = pd.read_parquet(output / "predictions.parquet")
    paired, _ = paired_metrics(expected_predictions(csv), predictions)
    assert len(paired) == len(predictions) > 0
    assert predictions.model.eq(model_name).all()
    assert len(list((output / "checkpoints").glob("*.joblib"))) == 12
