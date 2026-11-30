"""Create a provisional, source-traceable checkpoint from parallel E1 folds."""
from __future__ import annotations

import argparse
import hashlib
import io
import json
from pathlib import Path

import pandas as pd


def combine(original: Path, fold03: Path, fold04: Path, output: Path) -> None:
    sources = ((original, {"fold01", "fold02"}), (fold03, {"fold03"}), (fold04, {"fold04"}))
    frames, provenance = [], []
    for path, folds in sources:
        raw = path.read_bytes()
        frame = pd.read_csv(io.BytesIO(raw))
        chosen = frame.loc[frame.fold.isin(folds)].copy()
        if set(chosen.fold) != folds:
            raise ValueError(f"Missing requested folds {folds} in {path}")
        frames.append(chosen)
        provenance.append({"source": path.name, "source_sha256": hashlib.sha256(raw).hexdigest(),
                           "folds": sorted(folds), "rows": len(chosen)})
    result = pd.concat(frames, ignore_index=True)
    output.mkdir(parents=True, exist_ok=False)
    result.to_csv(output / "checkpoint.csv", index=False, lineterminator="\n")
    (output / "sources.json").write_text(json.dumps({"status": "PROVISIONAL",
        "sources": provenance, "combined_sha256": hashlib.sha256(
            (output / "checkpoint.csv").read_bytes()).hexdigest()}, indent=2), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("original", type=Path)
    parser.add_argument("fold03", type=Path)
    parser.add_argument("fold04", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    combine(args.original, args.fold03, args.fold04, args.output)


if __name__ == "__main__":
    main()
