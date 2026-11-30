"""Leakage-bounded internal split and ranking helpers for Task E1."""
from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass

import numpy as np
import pandas as pd

from ensemble_learning import HORIZONS
from ensemble_learning.contracts import latest_label_confirmation
from ensemble_learning.validation import validate_label_availability

TARGET_COLUMNS = tuple(f"y_{horizon}m" for horizon in HORIZONS)
KEY_COLUMNS = ("instrument", "session_date", "decision_time")
MARKET_TIMEZONE = "America/Sao_Paulo"


@dataclass(frozen=True)
class InternalFold:
    fold: str
    allowed_context: pd.DataFrame
    fit_context: pd.DataFrame
    validation_context: pd.DataFrame
    outer_cutoff: pd.Timestamp
    inner_cutoff: pd.Timestamp
    validation_sessions: tuple[str, ...]


def build_internal_folds(
    development_frame: pd.DataFrame, *, validation_fraction: float = 0.2,
) -> tuple[InternalFold, ...]:
    """Build expanding Jan-Apr train blocks and chronological inner holdouts.

    The supplied frame must already be restricted to January-April. Monthly
    outer fences are fixed calendar timestamps, so no external fold rows are
    needed to construct or purge the permitted training blocks.
    """
    if not 0 < validation_fraction < 1:
        raise ValueError("validation_fraction must be in (0,1)")
    if development_frame.empty:
        raise ValueError("Internal screening frame is empty")
    dates = development_frame.session_date.astype(str)
    if dates.min() < "2026-01-01" or dates.max() > "2026-04-30":
        raise ValueError("Internal screening accepts January-April context only")

    folds = []
    date_month = pd.to_datetime(development_frame.session_date).dt.month
    for evaluation_month in range(2, 6):
        allowed = development_frame.loc[date_month < evaluation_month].copy()
        if allowed.empty:
            raise ValueError(f"No allowed context for fold{evaluation_month - 1:02d}")
        outer_cutoff = pd.Timestamp(
            f"2026-{evaluation_month:02d}-01 09:00", tz=MARKET_TIMEZONE
        ).tz_convert("UTC")
        outer_purged = pd.to_datetime(
            latest_label_confirmation(allowed), utc=True
        ).ge(outer_cutoff)
        allowed.loc[outer_purged, list(TARGET_COLUMNS)] = np.nan
        validate_label_availability(allowed, outer_cutoff)

        sessions = sorted(allowed.session_date.astype(str).unique())
        if len(sessions) < 2:
            raise ValueError(f"fold{evaluation_month - 1:02d} needs at least two sessions")
        validation_count = max(1, math.ceil(len(sessions) * validation_fraction))
        validation_sessions = tuple(sessions[-validation_count:])
        validation_mask = allowed.session_date.astype(str).isin(validation_sessions)
        fit_context = allowed.loc[~validation_mask].copy()
        validation_context = allowed.loc[validation_mask].copy()
        inner_cutoff = pd.to_datetime(validation_context.decision_time, utc=True).min()
        inner_purged = pd.to_datetime(
            latest_label_confirmation(fit_context), utc=True
        ).ge(inner_cutoff)
        fit_context.loc[inner_purged, list(TARGET_COLUMNS)] = np.nan
        validate_label_availability(fit_context, inner_cutoff)
        folds.append(InternalFold(
            fold=f"fold{evaluation_month - 1:02d}",
            allowed_context=allowed,
            fit_context=fit_context,
            validation_context=validation_context,
            outer_cutoff=outer_cutoff,
            inner_cutoff=inner_cutoff,
            validation_sessions=validation_sessions,
        ))
    return tuple(folds)


def sample_key_digest(frame: pd.DataFrame) -> str:
    """SHA-256 over sorted canonical sample keys, independent of row order."""
    keys = frame.loc[:, list(KEY_COLUMNS)].copy()
    keys["session_date"] = keys.session_date.astype(str)
    keys["decision_time"] = pd.to_datetime(keys.decision_time, utc=True).astype(str)
    lines = keys.sort_values(list(KEY_COLUMNS), kind="stable").astype(str).agg("|".join, axis=1)
    return hashlib.sha256("\n".join(lines).encode("utf-8")).hexdigest()


def average_normalized_rankings(
    rankings: dict[int, tuple[str, ...] | list[str]], canonical_features: tuple[str, ...],
) -> tuple[tuple[str, ...], dict[str, float]]:
    """Average per-horizon rank scores; best=1, worst=0, canonical tie-break."""
    if not rankings or set(rankings) != set(HORIZONS):
        raise ValueError("F4 requires a ranking for each of the three horizons")
    expected = set(canonical_features)
    if any(len(ranking) != len(expected) or set(ranking) != expected for ranking in rankings.values()):
        raise ValueError("Every F4 MI ranking must contain the exact canonical feature set")
    scores = {feature: [] for feature in canonical_features}
    denominator = max(len(canonical_features) - 1, 1)
    for ranking in rankings.values():
        for position, feature in enumerate(ranking):
            scores[feature].append((len(canonical_features) - position - 1) / denominator)
    average = {feature: float(np.mean(values)) for feature, values in scores.items()}
    order = tuple(sorted(
        canonical_features,
        key=lambda feature: (-average[feature], canonical_features.index(feature)),
    ))
    return order, average


def jaccard(left: set[str] | frozenset[str], right: set[str] | frozenset[str]) -> float | None:
    """Jaccard similarity; two empty supports are undefined, not 1.0."""
    union = set(left) | set(right)
    if not union:
        return None
    return len(set(left) & set(right)) / len(union)
