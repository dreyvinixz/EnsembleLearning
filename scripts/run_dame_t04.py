"""Prepare the real architecture roster and run a synthetic continuation pilot."""

from __future__ import annotations

import argparse
import json
import time
from datetime import datetime, timedelta
from pathlib import Path
from unittest.mock import patch
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from scripts.audit_dame_mission02 import read, require, sha, write_manifest
from scripts.run_dame_t01_robustness import PROTOCOL as T01
from scripts.run_dame_t01_robustness import paired_folds, plan

DESIGN = Path("experiments/dame-mission03.json")
PROTOCOL = Path("reports/dame-mission03/PROTOCOL.md")


def replication_plan():
    setting = read(DESIGN)["replication"]
    cfg = read(T01)
    require(
        cfg["training"]["architecture"] == "gru"
        and setting["real_execution"] == "REQUIRES_HUMAN_REVIEW",
        "Unexpected base or unlocked execution",
    )
    return [
        {
            "architecture": arch,
            **job,
            "configuration": cfg["training"] | {"architecture": arch},
            "extension": cfg["extension"],
            "snapshot_sha256": cfg["snapshot_sha256"],
            "folds": list(cfg["anchors_by_fold"]),
            "status": "REQUIRES_HUMAN_REVIEW",
        }
        for arch in setting["architectures"]
        for job in plan(cfg)
    ]


def synthetic_frame():
    rows = []
    tz = ZoneInfo("America/Sao_Paulo")
    for month in range(1, 6):
        for day in (5, 6, 7):
            session = f"2026-{month:02d}-{day:02d}"
            start = datetime.fromisoformat(f"{session}T09:01:00").replace(tzinfo=tz)
            for minute in range(74):
                dt = start + timedelta(minutes=minute)
                row = {
                    "instrument": "SYNTH",
                    "session_date": session,
                    "decision_time": dt,
                    "features_available_at": dt,
                    "x_signal": np.sin(minute * 0.4),
                    "x_aux": np.cos((minute + day) * 0.27),
                }
                for h in (5, 10, 15):
                    row[f"y_{h}m"] = (minute // (h // 5) + day + month) % 2
                    row[f"label_info_start_{h}m"] = start
                    row[f"label_info_end_{h}m"] = dt + timedelta(minutes=2)
                    row[f"label_known_at_{h}m"] = start + timedelta(hours=9)
                rows.append(row)
    return pd.DataFrame(rows)


def capacity(arch, d, h, t, heads):
    from ensemble_learning.sequence_models import IndependentSequenceClassifier

    model = IndependentSequenceClassifier(arch, d, hidden_size=h, sequence_length=t)
    params = sum(p.numel() for p in model.parameters()) + (heads - 1) * (2 * h + 2)
    mult = {"gru": 3, "lstm": 4}
    if arch in mult:
        mac = t * mult[arch] * h * (d + h)
    elif arch == "mlp":
        mac = t * d * h
    else:
        mac = t * 3 * d * h
    return {
        "architecture": arch,
        "heads": heads,
        "inputs_with_mask": d,
        "hidden": h,
        "slots": t,
        "parameters": params,
        "forward_mac_proxy": mac + 2 * h * heads,
    }


def run(output):
    import torch

    from ensemble_learning import neural_training as nt
    from ensemble_learning.feature_contract import FeatureContract

    begun = time.monotonic()
    torch.set_num_threads(1)
    cfg = read(DESIGN)["replication"]
    rows = replication_plan()
    require(
        len(rows) == 360 and len({(p["architecture"], p["id"]) for p in rows}) == 360,
        "T04 roster incomplete",
    )
    output.mkdir(parents=True)
    scratch = output / "synthetic-pilot"
    scratch.mkdir()
    snapshot = scratch / "synthetic.csv"
    frame = synthetic_frame()
    frame.to_csv(snapshot, index=False)
    paired = []
    keys = ["instrument", "session_date", "decision_time", "fold", "y_true"]
    for arch in cfg["architectures"]:
        results = {}
        for suffix, strategy, aux in [("il", "independent", ()), ("mtl", "mtl", (10, 15))]:
            options = {
                "architecture": arch,
                "strategy": strategy,
                "data_path": snapshot,
                "results_root": scratch,
                "seed": cfg["pilot_seed"],
                "device_name": "cpu",
                "hidden_size": 8,
                "batch_size": 64,
                "patience": 6,
                "target_horizon": 5,
                "auxiliary_horizons": aux,
                "paired_initialization": True,
                "label_availability_policy": "prior_session",
            }
            with patch.object(
                nt,
                "contract_for_snapshot",
                return_value=FeatureContract(
                    "synthetic-t04", ("x_signal", "x_aux"), "synthetic-t04"
                ),
            ):
                probe = nt.run_neural_experiment(
                    frame,
                    **options,
                    experiment_id=f"{arch}-{suffix}-probe",
                    epochs=cfg["pilot_epochs"],
                    validation_only=True,
                )
                final = nt.run_neural_experiment(
                    frame,
                    **options,
                    experiment_id=f"{arch}-{suffix}-final",
                    epochs=2,
                    resume_inner_dir=probe,
                )
                uninterrupted = nt.run_neural_experiment(
                    frame, **options, experiment_id=f"{arch}-{suffix}-continuous", epochs=2
                )
            manifest = read(final / "manifest.json")
            p = pd.read_parquet(final / "predictions.parquet")
            q = pd.read_parquet(uninterrupted / "predictions.parquet")
            ignored = ["experiment_id"]
            pd.testing.assert_frame_equal(
                p.drop(columns=ignored, errors="ignore"),
                q.drop(columns=ignored, errors="ignore"),
                check_exact=True,
            )
            for f in manifest["folds"]:
                require(
                    f["resumed_inner_epochs"] == 1
                    and f["best_epoch"] == f["refit_epochs"]
                    and f["checkpoint_selection_horizon"] == 5,
                    "Invalid pilot continuation",
                )
                paired.append(
                    {
                        "architecture": arch,
                        "arm": suffix,
                        "fold": f["fold"],
                        "best_epoch": f["best_epoch"],
                        "refit_epochs": f["refit_epochs"],
                        "resumed_epochs": f["resumed_inner_epochs"],
                        "identical_to_uninterrupted": True,
                        "target_rows": int((p.fold.eq(f["fold"]) & p.scale.eq("5m")).sum()),
                        "fit_order_sha256": f["fit_batch_order_sha256"],
                        "refit_order_sha256": f["refit_batch_order_sha256"],
                    }
                )
            results[suffix] = (
                manifest,
                p[p.scale.eq("5m")][keys].sort_values(keys, ignore_index=True),
            )
        left, right = results["il"], results["mtl"]
        paired_folds(
            [left[0], right[0]],
            (
                "initial_weights_sha256",
                "fit_batch_order_sha256",
                "refit_initial_weights_sha256",
                "refit_batch_order_sha256",
            ),
            ("fold01", "fold02", "fold03", "fold04"),
        )
        pd.testing.assert_frame_equal(left[1], right[1])
    pd.DataFrame(paired).to_csv(output / "pilot.csv", index=False)
    pd.DataFrame(rows).to_json(output / "real-plan.json", orient="records", indent=2)
    pd.DataFrame(
        [capacity(a, 22, 32, 60, k) for a in ("gru", *cfg["architectures"]) for k in (1, 2, 3)]
    ).to_csv(output / "capacity.csv", index=False)
    write_manifest(
        output,
        {
            "status": "complete",
            "design": sha(DESIGN),
            "source": sha(Path(__file__)),
            "protocol": sha(PROTOCOL),
            "pilot_rows": len(paired),
            "real_runs_planned": len(rows),
            "real_training": False,
            "wall_seconds": time.monotonic() - begun,
            "synthetic_files": {
                str(p.relative_to(scratch)): sha(p) for p in scratch.rglob("*") if p.is_file()
            },
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, nargs="?")
    parser.add_argument("--plan", action="store_true")
    args = parser.parse_args()
    if args.plan:
        print(json.dumps(replication_plan(), indent=2))
    elif args.output:
        run(args.output)
    else:
        parser.error("Choose --plan or a new pilot output directory")
