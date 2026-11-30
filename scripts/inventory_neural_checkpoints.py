"""Inventory historical refit checkpoints without exporting model weights."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import torch


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", action="append", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    rows = []
    for root in args.root:
        for manifest_path in sorted(root.glob("*/manifest.json")):
            manifest = json.loads(manifest_path.read_text())
            if manifest.get("architecture") not in {"mlp", "cnn1d", "lstm", "gru"}:
                continue
            for checkpoint in sorted((manifest_path.parent / "checkpoints").glob("*_refit_best.pt")):
                payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
                rows.append({
                    "experiment": manifest_path.parent.name,
                    "git_commit": manifest.get("git_commit"),
                    "snapshot_sha256": manifest.get("data_sha256"),
                    "architecture": manifest.get("architecture"),
                    "strategy": manifest.get("strategy"),
                    "seed": manifest.get("seed"),
                    "checkpoint": checkpoint.name,
                    "checkpoint_sha256": hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
                    "normalizer_present": bool(payload.get("normalizer")),
                    "target_list": json.dumps(payload.get("target_list")),
                    "training_partition": payload.get("training_partition"),
                    "selected_epoch_count": payload.get("selected_epoch_count"),
                    "test_june_accessed": manifest.get("test_june_accessed"),
                })
    if not rows:
        raise ValueError("No refit checkpoints found")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", newline="", encoding="utf-8") as out:
        writer = csv.DictWriter(out, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Inventoried {len(rows)} checkpoints")


if __name__ == "__main__":
    main()
