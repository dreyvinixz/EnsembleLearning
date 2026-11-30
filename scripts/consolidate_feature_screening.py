"""Rebuild aggregate presentation artifacts in a new directory, preserving the raw run."""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from pathlib import Path

from run_feature_selection_screening import build_summaries


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def consolidate(source: Path, destination: Path) -> None:
    source, destination = source.resolve(), destination.resolve()
    if source == destination or source in destination.parents:
        raise ValueError("Destination must be separate from the original run")
    original_manifest = source / "manifest.json"
    if not original_manifest.is_file():
        raise ValueError("Original run is incomplete: manifest.json is missing")
    manifest = json.loads(original_manifest.read_text(encoding="utf-8"))
    for name, expected in manifest.get("aggregate_artifacts", {}).items():
        path = source / name
        if not path.is_file() or sha256(path) != expected:
            raise ValueError(f"Original aggregate hash mismatch: {name}")
    destination.mkdir(parents=True, exist_ok=False)
    for name in (
        "metrics_by_candidate.csv", "selected_features_by_fold.csv", "runtime.csv",
        "pca_explained_variance.csv", "split_digests.json",
    ):
        shutil.copy2(source / name, destination / name)
    build_summaries(destination)
    manifest["consolidation_source"] = str(source)
    manifest["consolidation_source_manifest_sha256"] = sha256(original_manifest)
    manifest["aggregate_artifacts"] = {
        path.relative_to(destination).as_posix(): sha256(path)
        for path in sorted(destination.rglob("*")) if path.is_file()
    }
    (destination / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    consolidate(args.source, args.destination)


if __name__ == "__main__":
    main()
