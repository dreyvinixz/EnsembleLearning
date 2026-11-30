"""Read-only audit of the approved January–May monthly WIN snapshot."""
import hashlib
import json
from pathlib import Path

import pandas as pd

from ensemble_learning.contracts import (
    feature_columns,
    latest_label_confirmation,
    validate_sequence_frame,
)
from ensemble_learning.sequences import build_causal_windows
from ensemble_learning.tracking import walk_forward_folds

path = Path("data/processed/win_2026_single_contract_sequence_jan_may_v1.csv")
manifest = json.loads(Path("reports/win_single_contract_v1/sequence_snapshot_manifest.json").read_text())
digest = hashlib.sha256(path.read_bytes()).hexdigest()
assert digest == manifest["snapshot_sha256"]
frame = validate_sequence_frame(pd.read_csv(path))
features = feature_columns(frame)
targets = ["y_5m", "y_10m", "y_15m"]
assert len(frame) == 51058 and len(features) == 21
assert set(features) == set(manifest["features"])
assert frame.session_date.between("2026-01-01", "2026-05-31").all()
for column in ["decision_time", "features_available_at"]:
    local_dates = frame[column].dt.tz_convert("America/Sao_Paulo").dt.strftime("%Y-%m-%d")
    assert local_dates.equals(frame.session_date)
roster = {"01": "WING26", "02": "WINJ26", "03": "WINJ26", "04": "WINM26", "05": "WINM26"}
assert all((frame.loc[frame.session_date.str[5:7] == month, "instrument"] == symbol).all()
           for month, symbol in roster.items())
windows = build_causal_windows(frame, feature_columns=features, target_columns=targets)
assert len(windows.anchors) == 44925
for index, anchor in zip(windows.row_indices, windows.anchors.itertuples(), strict=True):
    context = frame.iloc[index[index >= 0]]
    assert (context.instrument == anchor.instrument).all()
    assert (context.session_date == anchor.session_date).all()
    assert (context.decision_time <= anchor.decision_time).all()
folds = []
try:
    from ensemble_learning.neural_training import _training_validation_split
except ImportError:
    _training_validation_split = None
for fold in walk_forward_folds(frame):
    train, evaluation = fold["train"], fold["oof"]
    cutoff = evaluation.decision_time.min()
    labeled = train[targets].notna().all(axis=1)
    assert not set(train.session_date) & set(evaluation.session_date)
    assert train.decision_time.max() < cutoff
    assert (latest_label_confirmation(train.loc[labeled]) < cutoff).all()
    for target in ("5m", "10m", "15m"):
        assert (train.loc[labeled, f"label_info_end_{target}"] < cutoff).all()
    inner = None
    if _training_validation_split is not None:
        fit, val = _training_validation_split(train, validation_fraction=0.2)
        inner_cutoff = val.decision_time.min()
        available = fit[targets].notna().all(axis=1)
        assert not set(fit.session_date) & set(val.session_date)
        assert (latest_label_confirmation(fit.loc[available]) < inner_cutoff).all()
        inner = {"fit_end": fit.session_date.max(), "validation_start": val.session_date.min(),
                 "validation_end": val.session_date.max()}
    anchors = build_causal_windows(evaluation, feature_columns=features, target_columns=targets).anchors
    folds.append({"fold": fold["fold"], "train": [fold["train_start"], fold["train_end"]],
                  "evaluation": [fold["oof_start"], fold["oof_end"]], "anchors": len(anchors), "inner": inner,
                  "purged_labeled_rows": int(frame.loc[frame.session_date < fold["oof_start"], targets].notna().all(axis=1).sum() - labeled.sum())})
assert len(folds) == 4
print(json.dumps({"sha256": digest, "rows": len(frame), "features": len(features), "targets": targets,
                  "label_non_null": frame[targets].notna().sum().to_dict(),
                  "date_min": frame.session_date.min(), "date_max": frame.session_date.max(),
                  "anchors": len(windows.anchors),
                  "anchors_monthly": windows.anchors.groupby(windows.anchors.session_date.str[:7]).size().to_dict(),
                  "folds": folds}, indent=2))
