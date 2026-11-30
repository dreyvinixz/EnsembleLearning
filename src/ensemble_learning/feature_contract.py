"""Snapshot-bound feature allowlists for historical F0 and authorized F1."""
from __future__ import annotations

import hashlib
import json
from collections.abc import Sequence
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


def _digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def contract_for_snapshot(snapshot: Path, *, manifest: Path | None = None) -> FeatureContract:
    """Resolve only explicitly pinned snapshots; F0 keeps its historical order."""
    snapshot = Path(snapshot)
    actual = _digest(snapshot)
    if actual == F0_SHA256:
        names = tuple(sorted(c for c in pd.read_csv(snapshot, nrows=0).columns if c.startswith("x_")))
        return FeatureContract(actual, names, "F0-historical")
    if actual != F1_SHA256:
        raise ValueError("Snapshot hash is not authorized for F0 or F1")
    if manifest is None:
        raise ValueError("F1 requires its trusted feature manifest")
    manifest = Path(manifest)
    if _digest(manifest) != F1_MANIFEST_SHA256:
        raise ValueError("F1 feature manifest hash is not authorized")
    payload = json.loads(manifest.read_text(encoding="utf-8"))
    if payload.get("snapshot_sha256") != actual:
        raise ValueError("F1 manifest does not identify this snapshot")
    names = tuple(payload.get("features_ordered", ()))
    return FeatureContract(actual, names, "F1-v2")


def explicit_feature_matrix(frame: pd.DataFrame, contract: FeatureContract,
                            requested: Sequence[str] | None = None) -> pd.DataFrame:
    available = [c for c in frame.columns if c.startswith("x_")]
    ordered = contract.validate(contract.features if requested is None else requested, available)
    contract.validate_dates(frame)
    return frame.loc[:, list(ordered)].copy()
