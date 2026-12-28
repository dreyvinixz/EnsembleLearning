"""Run the frozen T01 robustness campaign in isolated child processes (Linux/CUDA)."""
from __future__ import annotations

import argparse
import fcntl
import hashlib
import importlib.metadata
import itertools
import json
import os
import subprocess
import sys
import uuid
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, contextmanager
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = ROOT / "experiments/dame-t01-robustness.json"


def read_json(path):
    return json.loads(path.read_text())


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def save_new(path, payload):
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        temporary.write_text(json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n")
        os.link(temporary, path)  # Atomic publication; refuses to replace an existing file.
    finally:
        temporary.unlink(missing_ok=True)


def plan(config, benchmark=False):
    targets = config["targets"][:1] if benchmark else config["targets"]
    seeds = config["seeds"][:1] if benchmark else config["seeds"]
    for seed, target in itertools.product(seeds, targets):
        others = [h for h in config["targets"] if h != target]
        for count in range(3):
            for aux in itertools.combinations(others, count):
                suffix = "-".join(map(str, aux)) if aux else "il"
                yield {
                    "id": f"s{seed}-b{target}-{suffix}", "seed": seed,
                    "target_horizon": target, "auxiliary_horizons": list(aux),
                    "strategy": "mtl" if aux else "independent",
                }


def paired_folds(manifests, fields, expected_folds):
    """Assert exact fold coverage and matching initial state / ordered inputs."""
    reference = None
    for manifest in manifests:
        folds = {f["fold"]: f for f in manifest["folds"]}
        if set(folds) != set(expected_folds) or len(folds) != len(manifest["folds"]):
            raise ValueError("Unexpected fold coverage")
        signatures = [[folds[fold][k] for k in fields] for fold in expected_folds]
        if any(not isinstance(s, str) or len(s) != 64 for row in signatures for s in row):
            raise ValueError("Missing or invalid pairing signature")
        if reference is not None and signatures != reference:
            raise ValueError("Initial weights or ordered training partitions differ across arms")
        reference = signatures


def choose_budgets(config, jobs, probes):
    base = config["training"]["epochs"]
    patience = config["training"]["patience"]
    extended = config["extension"]["max_epochs"]
    budgets = {}
    for key, group in itertools.groupby(jobs, key=lambda j: (j["seed"], j["target_horizon"])):
        group = list(group)
        manifests = [probes[j["id"]] for j in group]
        paired_folds(manifests, ("initial_weights_sha256", "fit_batch_order_sha256"),
                     config["anchors_by_fold"])
        trigger = []
        for job, manifest in zip(group, manifests, strict=True):
            for f in manifest["folds"]:
                best, ran = f["best_epoch"], f["epochs_run"]
                if not 1 <= best <= ran <= base:
                    raise ValueError("Invalid internal stopping summary")
                if ran == base and ran - best < patience:
                    trigger.append(f'{job["id"]}/{f["fold"]}')
        budgets[f"{key[0]}:{key[1]}"] = {"epochs": extended if trigger else base, "trigger": trigger}
    return budgets


def hashes(directory):
    return {str(p.relative_to(directory)): sha(p) for p in sorted(directory.rglob("*"))
            if p.is_file() and p != directory / "integrity.json"}


def verify_run(path, config, job, *, probe, epochs):
    record = read_json(path / "integrity.json")
    if record != {"job": job, "validation_only": probe, "epochs": epochs, "files": hashes(path)}:
        raise ValueError(f"Artifact hashes or run identity differ: {path}")
    m = read_json(path / "manifest.json")
    for key in ("seed", "target_horizon", "auxiliary_horizons"):
        if m[key] != job[key]:
            raise ValueError(f"Unexpected {key}: {path}")
    if (m["experiment_id"] != job["id"] or m["data_sha256"] != config["snapshot_sha256"]
            or m["label_availability_policy"] != "prior_session"
            or m["test_june_accessed"] is not False
            or m.get("validation_only", False) != probe
            or (path / "predictions.parquet").is_file() == probe):
        raise ValueError(f"Invalid campaign artifact: {path}")
    if not probe:
        saved = read_json(path / "config.yaml")
        for key in ("architecture", "hidden_size", "batch_size", "learning_rate",
                    "weight_decay", "precision", "refit_after_early_stopping"):
            if saved[key] != config["training"][key]:
                raise ValueError(f"Configuration mismatch for {key}: {path}")
        if saved["epochs"] != epochs or saved["early_stopping_patience"] != config["training"]["patience"]:
            raise ValueError(f"Unexpected training budget: {path}")
    return m


@contextmanager
def lock(path):
    with path.open("a") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield handle.fileno()


def admission(gpu, jobs, vram_per_job, ram_per_job):
    query = subprocess.check_output([
        "nvidia-smi", "-i", gpu, "--query-gpu=name,uuid,memory.free",
        "--format=csv,noheader,nounits",
    ], text=True).strip()
    name, device_id, free = [field.strip() for field in query.split(",")]
    if "RTX 5060 Ti" not in name:
        raise ValueError(f"Expected RTX 5060 Ti, found {name}")
    ram = next(int(line.split()[1]) // 1024 for line in Path("/proc/meminfo").read_text().splitlines()
               if line.startswith("MemAvailable:"))
    if int(free) < jobs * vram_per_job + 1024 or ram < jobs * ram_per_job + 1024:
        raise ValueError("Insufficient free VRAM/RAM for requested workers and 1 GiB headroom")
    return device_id


def code_hashes():
    files = [*sorted((ROOT / "src/ensemble_learning").glob("*.py")), Path(__file__)]
    return {str(p.resolve().relative_to(ROOT)): sha(p) for p in files}


def worker(args):
    import pandas as pd

    from ensemble_learning.neural_training import run_neural_experiment

    payload = read_json(args.job_file)
    config, job = payload["config"], payload["job"]
    if sha(args.snapshot) != config["snapshot_sha256"]:
        raise ValueError("Snapshot differs from the pinned Jan–May F0")
    frame = pd.read_csv(args.snapshot)
    if not frame.session_date.between("2026-01-01", "2026-05-31").all():
        raise ValueError("Invalid development session range")
    options = config["training"] | {"epochs": payload["epochs"]}
    run_neural_experiment(
        frame, data_path=args.snapshot, results_root=args.attempt,
        experiment_id=job["id"], seed=job["seed"], strategy=job["strategy"],
        target_horizon=job["target_horizon"], auxiliary_horizons=tuple(job["auxiliary_horizons"]),
        validation_only=payload["probe"],
        resume_inner_dir=Path(payload["resume_inner_dir"]) if payload["resume_inner_dir"] else None,
        **options,
    )


def run_phase(root, config, jobs, phase, budgets, args, device_id, lock_fds):
    probe = phase == "probe"

    def run(job):
        epochs = budgets[f'{job["seed"]}:{job["target_horizon"]}']["epochs"]
        target = root / phase / job["id"]
        if target.exists():
            return verify_run(target, config, job, probe=probe, epochs=epochs)
        attempt = root / "attempts" / f'{phase}-{job["id"]}-{uuid.uuid4().hex}'
        attempt.mkdir()
        payload = attempt / "job.json"
        save_new(payload, {
            "config": config, "job": job, "epochs": epochs, "probe": probe,
            "resume_inner_dir": None if probe else str(root / "probe" / job["id"]),
        })
        env = os.environ.copy()
        env.pop("DAME_T02_GRAD_LOG", None)
        env.update(CUDA_VISIBLE_DEVICES=device_id, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1",
                   OPENBLAS_NUM_THREADS="1", CUBLAS_WORKSPACE_CONFIG=":4096:8",
                   PYTHONPATH=str(ROOT / "src"))
        with (attempt / "run.log").open("x") as log:
            subprocess.run([
                sys.executable, str(Path(__file__).resolve()), "_worker",
                "--snapshot", str(args.snapshot), "--attempt", str(attempt), "--job-file", str(payload),
            ], env=env, stdout=log, stderr=subprocess.STDOUT, check=True, pass_fds=lock_fds)
        result = attempt / job["id"]
        save_new(result / "integrity.json", {
            "job": job, "validation_only": probe, "epochs": epochs, "files": hashes(result),
        })
        manifest = verify_run(result, config, job, probe=probe, epochs=epochs)
        result.rename(target)
        print(f"{phase} {job['id']} complete ({epochs} max epochs)", flush=True)
        return manifest

    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        futures = {j["id"]: pool.submit(run, j) for j in jobs}
        try:
            return {key: future.result() for key, future in futures.items()}
        except BaseException:
            for future in futures.values():
                future.cancel()
            raise


def execute(args, config, jobs):
    if args.output is None or args.snapshot is None:
        raise ValueError("--snapshot and --output are required for execution")
    if args.jobs < 1 or args.vram_per_job_mib < 1536 or args.ram_per_job_mib < 3072:
        raise ValueError("Require >=1 worker and reserve >=1536 MiB VRAM / >=3072 MiB RAM per worker")
    args.snapshot = args.snapshot.resolve()
    if sha(args.snapshot) != config["snapshot_sha256"]:
        raise ValueError("Snapshot differs from the pinned Jan–May F0")
    device_id = admission(args.gpu, args.jobs, args.vram_per_job_mib, args.ram_per_job_mib)
    root = args.output.resolve()
    root.mkdir(parents=True, exist_ok=args.resume)
    identity = {
        "protocol": config, "protocol_sha256": sha(PROTOCOL), "jobs": jobs,
        "code_sha256": code_hashes(), "benchmark": args.benchmark,
        "device_uuid": device_id, "python": sys.version,
        "versions": {name: importlib.metadata.version(name)
                     for name in ("torch", "numpy", "pandas", "scikit-learn", "pyarrow")},
        "git_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
    }
    with ExitStack() as stack:
        gpu_lock = Path("/tmp") / f"dame-t01-{device_id}.lock"
        fds = (stack.enter_context(lock(root / ".lock")), stack.enter_context(lock(gpu_lock)))
        admission(args.gpu, args.jobs, args.vram_per_job_mib, args.ram_per_job_mib)
        meta = root / "campaign.json"
        if meta.exists():
            if read_json(meta) != identity:
                raise ValueError("Cannot resume with a different campaign, code or job roster")
        else:
            if any(p.name != ".lock" for p in root.iterdir()):
                raise ValueError("Output directory is not an empty campaign directory")
            save_new(meta, identity)
        for name in ("probe", "final", "attempts"):
            (root / name).mkdir(exist_ok=True)
        base = {f'{j["seed"]}:{j["target_horizon"]}': {"epochs": config["training"]["epochs"]}
                for j in jobs}
        probes = run_phase(root, config, jobs, "probe", base, args, device_id, fds)
        selection = {
            "probe_integrity": {j["id"]: sha(root / "probe" / j["id"] / "integrity.json") for j in jobs},
            "budgets": choose_budgets(config, jobs, probes),
        }
        path = root / "selection.json"
        if path.exists():
            if read_json(path) != selection:
                raise ValueError("Frozen budget selection differs")
        else:
            save_new(path, selection)
        run_phase(root, config, jobs, "final", selection["budgets"], args, device_id, fds)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--benchmark", action="store_true", help="Separate 4-arm B5/seed42 resource run")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--snapshot", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--gpu", default="0")
    parser.add_argument("--jobs", type=int, default=2, help="Concurrent GPU workers (default: 2)")
    parser.add_argument("--vram-per-job-mib", type=int, default=2048)
    parser.add_argument("--ram-per-job-mib", type=int, default=4096)
    if sys.argv[1:2] == ["_worker"]:
        child = argparse.ArgumentParser()
        for option in ("snapshot", "attempt", "job-file"):
            child.add_argument(f"--{option}", type=Path, required=True)
        worker(child.parse_args(sys.argv[2:]))
        return
    args = parser.parse_args()
    config = read_json(PROTOCOL)
    jobs = list(plan(config, args.benchmark))
    if args.dry_run:
        print(json.dumps({"protocol": config, "runs": jobs, "count": len(jobs)}, indent=2))
    else:
        execute(args, config, jobs)


if __name__ == "__main__":
    main()
