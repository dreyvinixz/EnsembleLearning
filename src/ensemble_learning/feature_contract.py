"""Snapshot-bound feature allowlists for historical F0 and authorized F1."""
from __future__ import annotations

import csv
import hashlib
import io
import json
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

F0_SHA256 = "f9910726925950433c87ec8599f63ca5fa8726620aa28d2580b9dc7ade4069ff"
F1_SHA256 = "ad690c5829ca412ef3468454847be5306576b80225dde968d90206dcd05b8294"
F1_MANIFEST_SHA256 = "c8131f733f3b7201ff4a2421f155127ad606ab755338d19e4eb9b598cbc29cbf"


@dataclass(frozen=True)
class FeatureContract:
    snapshot_sha256: str
    features: tuple[str, ...]
    contract_id: str

    def validate(self, requested: Sequence[str], available: Sequence[str]) -> tuple[str, ...]:
        if len(self.features) != len(set(self.features)):
            raise ValueError("Authorized feature manifest contains duplicates")
        if len(requested) != len(set(requested)):
            raise ValueError("Requested feature list contains duplicates")
        if len(available) != len(set(available)):
            raise ValueError("Snapshot feature schema contains duplicates")
        if set(available) != set(self.features):
            extra, missing = set(available) - set(self.features), set(self.features) - set(available)
            raise ValueError(f"Snapshot feature schema mismatch; extra={sorted(extra)}, missing={sorted(missing)}")
        if tuple(requested) != self.features:
            raise ValueError("Requested feature list/order differs from authorized contract")
        forbidden = ("label", "target", "trend_mean", "b0_", "pivot", "future", "lead", "segment_")
        if any(any(token in name.lower() for token in forbidden) or not name.startswith("x_")
               for name in self.features):
            raise ValueError("Retrospective or target-derived feature is forbidden")
        return self.features

    def validate_dates(self, frame: pd.DataFrame) -> None:
        if "session_date" not in frame:
            raise ValueError("Snapshot frame is missing session_date")
        dates = pd.to_datetime(frame.session_date, errors="raise")
        if dates.empty or dates.max() > pd.Timestamp("2026-05-31"):
            raise ValueError("Reserved June or later is forbidden")


def contract_for_snapshot(snapshot: Path, *, manifest: Path | None = None) -> FeatureContract:
    """Resolve only explicitly pinned snapshots; F0 keeps its historical order."""
    snapshot = Path(snapshot)
    snapshot_bytes = snapshot.read_bytes()
    return _contract_for_snapshot_bytes(snapshot, snapshot_bytes, manifest=manifest)


def _contract_for_snapshot_bytes(
    snapshot: Path, snapshot_bytes: bytes, *, manifest: Path | None = None,
) -> FeatureContract:
    actual = hashlib.sha256(snapshot_bytes).hexdigest()
    if actual == F0_SHA256:
        names = tuple(sorted(c for c in pd.read_csv(io.BytesIO(snapshot_bytes), nrows=0).columns
                             if c.startswith("x_")))
        return FeatureContract(actual, names, "F0-historical")
    if actual != F1_SHA256:
        raise ValueError("Snapshot hash is not authorized for F0 or F1")
    if manifest is None:
        raise ValueError("F1 requires its trusted feature manifest")
    manifest = Path(manifest)
    manifest_bytes = manifest.read_bytes()
    if hashlib.sha256(manifest_bytes).hexdigest() != F1_MANIFEST_SHA256:
        raise ValueError("F1 feature manifest hash is not authorized")
    payload = json.loads(manifest_bytes.decode("utf-8"))
    if payload.get("snapshot_sha256") != actual:
        raise ValueError("F1 manifest does not identify this snapshot")
    names = tuple(payload.get("features_ordered", ()))
    return FeatureContract(actual, names, "F1-v2")


def load_authorized_snapshot(
    snapshot: Path, *, manifest: Path | None = None, through_session: str | None = None,
) -> tuple[pd.DataFrame, FeatureContract]:
    """Hash and parse the authorized bytes, optionally materializing a date prefix only."""
    snapshot = Path(snapshot)
    snapshot_bytes = snapshot.read_bytes()
    contract = _contract_for_snapshot_bytes(snapshot, snapshot_bytes, manifest=manifest)
    if through_session is None:
        frame = pd.read_csv(io.BytesIO(snapshot_bytes))
    else:
        # Filter raw CSV lines using only the session_date field before pandas
        # parses feature/label columns. Snapshot identity still covers all bytes.
        lines = snapshot_bytes.splitlines(keepends=True)
        if not lines:
            raise ValueError("Authorized snapshot is empty")
        header = lines[0].decode("utf-8-sig").rstrip("\r\n")
        columns = next(csv.reader([header]))
        if "session_date" not in columns:
            raise ValueError("Snapshot is missing session_date")
        date_index = columns.index("session_date")
        retained = [lines[0]]
        for line in lines[1:]:
            cells = line.rstrip(b"\r\n").split(b",")
            if len(cells) != len(columns):
                raise ValueError("Date-prefix parsing requires a flat CSV row without embedded commas")
            session = cells[date_index].strip().strip(b'"').decode("ascii")
            if session[:10] <= through_session:
                retained.append(line)
        frame = pd.read_csv(io.BytesIO(b"".join(retained)))
    return frame, contract


def require_frame_matches_snapshot(
    supplied: pd.DataFrame,
    snapshot_frame: pd.DataFrame,
    *,
    validator: Callable[[pd.DataFrame], pd.DataFrame],
) -> pd.DataFrame:
    """Return the verified file-loaded frame, rejecting any caller substitution."""
    validated_supplied = validator(supplied)
    validated_snapshot = validator(snapshot_frame)
    timestamp_columns = [
        column for column in validated_snapshot
        if column in {"decision_time", "features_available_at"}
        or column.startswith(("label_info_start_", "label_info_end_", "label_known_at_"))
    ]
    for column in timestamp_columns:
        validated_supplied[column] = pd.to_datetime(validated_supplied[column], utc=True, errors="raise")
        validated_snapshot[column] = pd.to_datetime(validated_snapshot[column], utc=True, errors="raise")
    try:
        pd.testing.assert_frame_equal(
            validated_supplied, validated_snapshot, check_exact=True, check_dtype=False
        )
    except AssertionError as error:
        raise ValueError("Supplied DataFrame differs from the hash-authorized snapshot") from error
    return validated_snapshot


def explicit_feature_matrix(frame: pd.DataFrame, contract: FeatureContract,
                            requested: Sequence[str] | None = None) -> pd.DataFrame:
    available = [c for c in frame.columns if c.startswith("x_")]
    ordered = contract.validate(contract.features if requested is None else requested, available)
    contract.validate_dates(frame)
    return frame.loc[:, list(ordered)].copy()
