"""Build F1 only from the pre-extracted Jan-May market and immutable F0 CSV."""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd

from ensemble_learning.features_f1 import make_f1_features
from ensemble_learning.sequences import build_causal_windows

ROOT = Path(__file__).resolve().parents[1]
F0_HASH = "f9910726925950433c87ec8599f63ca5fa8726620aa28d2580b9dc7ade4069ff"
MARKET_HASH = "1430e2f0139e1c2f68cc6a5acef957a4acb13f1f8a7dfeff19805a83032a15d2"
KEYS = ["instrument", "session_date", "decision_time"]
TARGETS = ["y_5m", "y_10m", "y_15m"]


def sha(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def assemble(f0: pd.DataFrame, market: pd.DataFrame) -> pd.DataFrame:
    old_features = [c for c in f0 if c.startswith("x_")]
    if len(old_features) != 21:
        raise ValueError("F0 must contain 21 features")
    features = make_f1_features(market)
    if len(features.columns) != 30 or set(features) & set(f0):
        raise ValueError("Expected 30 distinct new features")
    source = market[["instrument", "session_date", "candle_start_local"]].copy()
    source["decision_time"] = (pd.to_datetime(source.pop("candle_start_local")) +
                               pd.Timedelta(minutes=1)).dt.tz_localize("America/Sao_Paulo")
    source["session_date"] = source.session_date.astype(str)
    source = pd.concat([source, features], axis=1)
    original = f0.copy()
    original["session_date"] = original.session_date.astype(str)
    original["decision_time"] = pd.to_datetime(original.decision_time, utc=True)
    source["decision_time"] = pd.to_datetime(source.decision_time, utc=True)
    result = original.merge(source, how="outer", on=KEYS, validate="one_to_one", indicator=True,
                            sort=False)
    if not result["_merge"].eq("both").all() or len(result) != len(original):
        raise ValueError("F0 and market keys do not match exactly")
    result = result.drop(columns="_merge")
    pd.testing.assert_frame_equal(result[original.columns], original, check_dtype=True)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "data/processed/win_2026_single_contract_sequence_jan_may_f1_v1.csv")
    parser.add_argument("--report-dir", type=Path, default=ROOT / "reports/win_f1_v1")
    args = parser.parse_args()
    output, report = args.output, args.report_dir
    if output.exists() or report.exists():
        raise FileExistsError("Refusing to overwrite output or report directory")
    f0_path = ROOT / "data/processed/win_2026_single_contract_sequence_jan_may_v1.csv"
    market_path = ROOT / "data/processed/win_2026_single_contract_jan_may_v1/market_candles.parquet"
    base_manifest = market_path.parent / "manifest.json"
    f0_manifest = f0_path.with_suffix(".manifest.json")
    if sha(f0_path) != F0_HASH or sha(market_path) != MARKET_HASH:
        raise ValueError("Unexpected source hash")
    if json.loads(base_manifest.read_text(encoding="utf-8"))["period_inclusive"]["end"] > "2026-05-31":
        raise ValueError("Market source is not capped at May")
    f0 = pd.read_csv(f0_path, float_precision="round_trip")
    market = pd.read_parquet(market_path)
    result = assemble(f0, market)
    old_features = [c for c in f0 if c.startswith("x_")]
    new_features = [c for c in result if c.startswith("x_") and c not in old_features]
    features = old_features + new_features
    if len(result) != 51058 or len(features) != 51:
        raise ValueError("Unexpected row or feature count")
    windows = build_causal_windows(result, feature_columns=features, target_columns=TARGETS)
    old_windows = build_causal_windows(result, feature_columns=old_features, target_columns=TARGETS)
    pd.testing.assert_frame_equal(windows.anchors[KEYS + TARGETS], old_windows.anchors[KEYS + TARGETS])
    np.testing.assert_array_equal(windows.row_indices, old_windows.row_indices)
    if len(windows.anchors) != 44925:
        raise ValueError("Unexpected anchor count")
    months = pd.to_datetime(result.session_date).dt.month
    anchors_month = pd.to_datetime(windows.anchors.session_date).dt.month
    counts = {str(m): {"context_rows": int((months == m).sum()),
                       "anchors": int((anchors_month == m).sum())} for m in range(1, 6)}
    eval_anchors = sum(counts[str(m)]["anchors"] for m in range(2, 6))
    if eval_anchors * 3 != 105297:
        raise ValueError("Unexpected evaluation population")
    coverage = []
    for n in range(1, 5):
        train = result.loc[months <= n]
        evaluation = result.loc[months == n + 1]
        for feature in features:
            valid = int(train[feature].notna().sum())
            eval_valid = int(evaluation[feature].notna().sum())
            coverage.append({"fold": f"fold{n:02}", "feature": feature, "train_rows": len(train),
                             "train_non_null": valid, "train_missing": len(train) - valid,
                             "evaluation_rows": len(evaluation), "evaluation_non_null": eval_valid,
                             "evaluation_missing": len(evaluation) - eval_valid,
                             "all_missing_blocks_use": valid == 0})
    if any(row["all_missing_blocks_use"] for row in coverage):
        raise ValueError("A feature is entirely absent in a training fold")
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    tracked_status = subprocess.check_output(
        ["git", "status", "--porcelain", "--untracked-files=no"], cwd=ROOT, text=True
    )
    if tracked_status.strip():
        raise ValueError("Tracked files must be committed to identify the generation code")
    output.parent.mkdir(parents=True, exist_ok=True)
    report.mkdir(parents=True, exist_ok=False)
    result["decision_time"] = result.decision_time.dt.tz_convert("America/Sao_Paulo").map(lambda x: x.isoformat())
    result.to_csv(output, index=False)
    pd.DataFrame(coverage).to_csv(report / "fold_coverage.csv", index=False)
    summary = {name: {"non_null": int(result[name].notna().sum()),
                      "missing": int(result[name].isna().sum())} for name in features}
    manifest = {"snapshot": output.name, "snapshot_sha256": sha(output),
                "f0_sha256": sha(f0_path), "market_sha256": sha(market_path),
                "market_manifest_sha256": sha(base_manifest), "f0_manifest_sha256": sha(f0_manifest),
                "generation_commit": commit, "rows": len(result), "features_ordered": features,
                "feature_specification": "docs/feature-engineering-f1.md",
                "feature_specification_sha256": sha(ROOT / "docs/feature-engineering-f1.md"),
                "warmup": "NaN; no row or anchor removal", "feature_coverage": summary,
                "monthly_counts": counts, "evaluation_keys": eval_anchors * 3,
                "june_accessed": False, "b0_availability": "18:02 simulated; historically unobserved",
                "population_equality": "all F0 columns, anchors, labels, and window indices equal before serialization"}
    (report / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({"snapshot": str(output), "sha256": manifest["snapshot_sha256"],
                      "rows": len(result), "anchors": len(windows.anchors), "counts": counts}, indent=2))


if __name__ == "__main__":
    main()
