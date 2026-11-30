"""Compare legacy and monthly Logistic Regression on exact common OOF keys."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import pandas as pd

from ensemble_learning.pairing import KEYS
from ensemble_learning.tracking import classification_metrics


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--legacy", type=Path, required=True)
    parser.add_argument("--monthly", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    old, new = (pd.read_parquet(p) for p in (args.legacy, args.monthly))
    columns = [*KEYS, "y_true", "p_up"]
    for label, frame in (("legacy", old), ("monthly", new)):
        if set(columns) - set(frame):
            raise ValueError(f"{label}: missing prediction columns")
        frame["session_date"] = frame.session_date.astype(str)
        frame["decision_time"] = pd.to_datetime(frame.decision_time, utc=True)
        if frame.duplicated(KEYS).any():
            raise ValueError(f"{label}: duplicate keys")
        if frame.session_date.gt("2026-05-31").any():
            raise ValueError(f"{label}: June or later data present")
    old, new = old[columns], new[columns]
    merged = old.merge(new, on=KEYS, how="inner", suffixes=("_legacy", "_monthly"), validate="one_to_one")
    if merged.empty:
        raise ValueError("No common keys")
    if not merged.y_true_legacy.eq(merged.y_true_monthly).all():
        raise ValueError("y_true disagrees on common keys; abort comparison")
    records = []
    for population, data in (("legacy_full", old), ("monthly_full", new), ("common_keys", merged)):
        for (fold, scale), group in data.groupby(["fold", "scale"], sort=True):
            for name, truth_col, proba_col in (
                ("legacy", "y_true_legacy" if population == "common_keys" else "y_true",
                 "p_up_legacy" if population == "common_keys" else "p_up"),
                ("monthly", "y_true_monthly" if population == "common_keys" else "y_true",
                 "p_up_monthly" if population == "common_keys" else "p_up"),
            ):
                if population == "legacy_full" and name == "monthly" or population == "monthly_full" and name == "legacy":
                    continue
                records.append({"population": population, "model": name, "fold": fold,
                    "scale": scale, **classification_metrics(group[truth_col], group[proba_col])})
    args.output.mkdir(parents=True)
    pd.DataFrame(records).to_csv(args.output / "legacy_monthly_metrics.csv", index=False)
    summary = {"legacy_rows": len(old), "monthly_rows": len(new), "common_rows": len(merged),
        "common_fraction_legacy": len(merged) / len(old), "common_fraction_monthly": len(merged) / len(new),
        "keys": KEYS, "y_true_equal_on_common_keys": True, "June_accessed": False,
        "legacy_predictions_sha256": hashlib.sha256(args.legacy.read_bytes()).hexdigest(),
        "monthly_predictions_sha256": hashlib.sha256(args.monthly.read_bytes()).hexdigest(),
        "interpretation": "Full-population metrics describe distinct supports. Protocol contrast is interpretable only on common_keys."}
    (args.output / "manifest.json").write_text(json.dumps(summary, indent=2))
    pd.DataFrame({"instrument": merged.instrument, "session_date": merged.session_date,
        "decision_time": merged.decision_time, "scale": merged.scale, "fold": merged.fold,
        "y_true": merged.y_true_legacy, "p_up_legacy": merged.p_up_legacy,
        "p_up_monthly": merged.p_up_monthly}).to_parquet(args.output / "common_keys.parquet", index=False)


if __name__ == "__main__":
    main()
