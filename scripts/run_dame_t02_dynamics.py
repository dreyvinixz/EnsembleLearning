"""Run the four-arm longitudinal fidelity pilot, using the original T01 trainer."""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from scripts.run_dame_t01_robustness import (
    PROTOCOL,
    ROOT,
    admission,
    hashes,
    lock,
    read_json,
    save_new,
    sha,
    verify_run,
)
from scripts.run_dame_t02_checkpoints import prepare_roster

DESIGN = ROOT / "experiments/dame-t02-training-dynamics.json"
STATIC = ROOT / "experiments/dame-t02-checkpoint-gradients.json"


def worker(payload):
    import pandas as pd

    from ensemble_learning.gradient_dynamics import Observer
    from ensemble_learning.neural_training import run_neural_experiment

    p = read_json(payload)
    job = p["job"]
    path = Path(p["snapshot"])
    if sha(path) != p["config"]["snapshot_sha256"]:
        raise ValueError("Pinned snapshot changed")
    frame = pd.read_csv(path)
    if not frame.session_date.between("2026-01-01", "2026-05-31").all():
        raise ValueError("Snapshot outside the T01 development range")
    with Path(p["log"]).open("x", encoding="utf-8") as stream:
        observer = Observer(stream, read_json(DESIGN), read_json(STATIC)["batch_sampling_seed"])
        run_neural_experiment(
            frame, data_path=path, results_root=Path(p["output"]), experiment_id=job["id"],
            seed=job["seed"], strategy=job["strategy"], target_horizon=job["target_horizon"],
            auxiliary_horizons=tuple(job["auxiliary_horizons"]), validation_only=p["probe"],
            resume_inner_dir=Path(p["resume"]) if p["resume"] else None,
            gradient_observer=observer, **(p["config"]["training"] | {"epochs": p["cap"]}),
        )


def verify_attempt(directory, job, caps, config):
    for phase, cap in caps.items():
        verify_run(directory / phase / job["id"], config, job, probe=phase == "probe", epochs=cap)
    record = read_json(directory / "pilot-integrity.json")
    actual = hashes(directory)
    actual.pop("pilot-integrity.json")
    if {"job": job, "caps": caps, "files": actual} != record:
        raise ValueError(f"Pilot integrity mismatch: {directory}")


def run(args):
    design = read_json(DESIGN)
    config, units = prepare_roster(args.campaign, args.analysis)
    selection = read_json(args.campaign / "selection.json")
    selected = {job["id"]: job for job, fold, _, _ in units
                if (design["full_campaign_enabled"] or (
                    job["seed"] == design["seed"] and job["id"] in design["pilot_arms"]
                )) and fold["fold"] in design["folds"]}
    expected_jobs = 120 if design["full_campaign_enabled"] else 4
    if len(selected) != expected_jobs or sha(args.snapshot) != config["snapshot_sha256"]:
        raise ValueError("Pilot roster or snapshot differs from T01")
    t02 = read_json(args.static / "manifest.json")
    if (t02["benchmark"] or t02["source_campaign_sha256"] != sha(args.campaign / "campaign.json")
            or t02["source_analysis_sha256"] != sha(args.analysis / "analysis-manifest.json")
            or t02["design"]["batches_per_state"] != design["fixed_batches"]
            or t02["protocol_sha256"] != sha(STATIC)
            or any(sha(args.static / name) != digest for name, digest in t02["files"].items())):
        raise ValueError("T02.1 artifacts or diagnostic batch contract differ")
    gpu = admission(args.gpu, args.jobs, 1536, 3072)
    identity = {
        "design": design, "source_t01_sha256": sha(args.campaign / "campaign.json"),
        "source_t01_selection_sha256": sha(args.campaign / "selection.json"),
        "source_t02_sha256": sha(args.static / "manifest.json"), "gpu_uuid": gpu,
        "code": {str(p.relative_to(ROOT)): sha(p) for p in
                 [Path(__file__).resolve(), *sorted((ROOT / "src/ensemble_learning").glob("*.py")),
                  PROTOCOL, STATIC]},
    }
    args.output.mkdir(parents=True, exist_ok=args.resume)
    with lock(args.output / ".lock"), lock(Path("/tmp") / f"dame-t01-{gpu}.lock") as gpu_fd:
        if (args.output / "manifest.json").exists():
            if read_json(args.output / "manifest.json") != identity:
                raise ValueError("Resume identity differs")
        else:
            if any(p.name != ".lock" for p in args.output.iterdir()):
                raise ValueError("Not a fresh pilot directory")
            save_new(args.output / "manifest.json", identity)
        env = os.environ.copy()
        env.pop("DAME_T02_GRAD_LOG", None)
        env.update(CUDA_VISIBLE_DEVICES=gpu, CUBLAS_WORKSPACE_CONFIG=":4096:8",
                   OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", OMP_NUM_THREADS="1")

        def arm(job):
            key = job["id"]
            destination = args.output / key
            caps = {"probe": config["training"]["epochs"],
                    "final": selection["budgets"][f'{job["seed"]}:{job["target_horizon"]}']["epochs"]}
            if destination.exists():
                verify_attempt(destination, job, caps, config)
                return
            stage = Path(tempfile.mkdtemp(prefix=f".{key}-", dir=args.output))
            started = time.perf_counter()
            for phase, cap in caps.items():
                path = stage / phase
                path.mkdir()
                payload = stage / f"{phase}.json"
                save_new(payload, {
                    "job": job, "snapshot": str(args.snapshot.resolve()), "config": config,
                    "output": str(path.resolve()), "cap": cap, "probe": phase == "probe",
                    "resume": str((stage / "probe" / key).resolve()) if phase == "final" else None,
                    "log": str((stage / f"{phase}-gradients.jsonl").resolve()),
                })
                with (stage / f"{phase}.log").open("x") as log:
                    subprocess.run([sys.executable, str(Path(__file__).resolve()), "_worker", str(payload)],
                                   env=env, pass_fds=(gpu_fd,), stdout=log, stderr=subprocess.STDOUT,
                                   check=True)
                results = path / key
                save_new(results / "integrity.json", {
                    "job": job, "validation_only": phase == "probe", "epochs": cap,
                    "files": hashes(results),
                })
            save_new(stage / "duration.json", {"wall_seconds": time.perf_counter()-started})
            save_new(stage / "pilot-integrity.json", {"job": job, "caps": caps, "files": hashes(stage)})
            verify_attempt(stage, job, caps, config)
            stage.rename(destination)
            print(f"Completed {key}", flush=True)

        with ThreadPoolExecutor(max_workers=args.jobs) as pool:
            list(pool.map(arm, selected.values()))


def main():
    if len(sys.argv) == 3 and sys.argv[1] == "_worker":
        worker(Path(sys.argv[2]))
        return
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("campaign", "analysis", "static", "snapshot", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--jobs", type=int, choices=(1, 2, 4), default=2)
    parser.add_argument("--gpu", default="0")
    parser.add_argument("--resume", action="store_true")
    run(parser.parse_args())


if __name__ == "__main__":
    main()
