"""Validate, inspect, and atomically update the persistent DAME research queue."""
from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import os
import signal
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path

STATES = {"PENDING", "RUNNING", "VALIDATING", "COMPLETED", "FAILED", "BLOCKED",
          "REQUIRES_HUMAN_REVIEW"}
REQUIRED_FIELDS = {"id", "depends_on", "status", "protocol", "acceptance", "artifacts",
                   "artifact_hashes", "log", "checkpoint", "stop_conditions", "attempts",
                   "retries"}


def validate(queue):
    if queue.get("retry_limit", -1) < 0:
        raise ValueError("Queue retry_limit must be nonnegative")
    tasks = {task["id"]: task for task in queue["tasks"]}
    if len(tasks) != len(queue["tasks"]):
        raise ValueError("Queue task identifiers must be unique")
    for task in tasks.values():
        missing_fields = REQUIRED_FIELDS - task.keys()
        if missing_fields:
            raise ValueError(f"Missing task fields for {task['id']}: {sorted(missing_fields)}")
        if task["status"] not in STATES:
            raise ValueError(f"Unknown queue state for {task['id']}")
        missing = set(task["depends_on"]) - tasks.keys()
        if missing:
            raise ValueError(f"Missing dependencies for {task['id']}: {sorted(missing)}")
        if task["retries"] > queue["retry_limit"]:
            raise ValueError(f"Retry cap exceeded: {task['id']}")
        if task["attempts"] < task["retries"]:
            raise ValueError(f"Attempt count is below retries: {task['id']}")
    visiting, visited = set(), set()

    def visit(key):
        if key in visiting:
            raise ValueError(f"Dependency cycle at {key}")
        if key in visited:
            return
        visiting.add(key)
        for parent in tasks[key]["depends_on"]:
            visit(parent)
        visiting.remove(key)
        visited.add(key)

    for key in tasks:
        visit(key)
    return tasks


def ready(queue):
    tasks = validate(queue)
    return [task for task in queue["tasks"] if task["status"] in {"PENDING", "FAILED"} and
            all(tasks[key]["status"] == "COMPLETED" for key in task["depends_on"])]


def save(path, queue):
    validate(queue)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    with temporary.open("w") as stream:
        stream.write(json.dumps(queue, indent=2) + "\n")
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)
    directory = os.open(path.parent, os.O_DIRECTORY)
    try:
        os.fsync(directory)
    finally:
        os.close(directory)


# Local code defines the executable roster. Queue contents cannot provide commands or
# authorize sensitive work, even if someone edits their state outside this utility.
MISSION02 = {
    "A00": ("results/dame-mission02-audit-v1", "estimands.csv"),
    "A01": ("results/dame-mission02-queue-validation", "tests.log"),
    "T02.4": ("results/dame-t02-4-v1", "summary.csv"),
    "E01.1": ("results/dame-e01-1-v2/final", "gate.csv"),
    "E01.2": ("results/dame-e01-2-v1", "summary.csv"),
}
EXECUTION = {
    "T02.4": [("scripts/run_dame_t02_4.py", "results/dame-mission02-audit-v1",
                "results/dame-t02-4-v1")],
    "E01.1": [("scripts/run_dame_e01_1.py", "final", "results/dame-e01-1-v2", "--jobs", "4")],
    "E01.2": [("scripts/run_dame_e01_2.py", "results/dame-e01-2-v1", "--jobs", "4")],
}
BUDGETS = {"T02.4": 900, "E01.1": 3600, "E01.2": 1800}
DEPENDENCIES = {
    "A00": (), "A01": ("A00",), "T02.4": ("A00", "A01"),
    "E01.1": ("A00", "A01"), "E01.2": ("A00", "A01"),
    "T03-real": ("E01.1", "T02.4", "E01.2"), "D02-confirmation": ("E01.1",),
}


MISSION03 = {
    "L01": ("results/dame-m03-l01-v1", "LITERATURE_REVIEW.md"),
    "T05": ("results/dame-m03-t05-v1", "tasks.csv"),
    "T04": ("results/dame-m03-t04-v1", "pilot.csv"),
    "T06": ("results/dame-m03-t06-v1", "summary.csv"),
    "T02.5": ("results/dame-m03-t025-v1", "scores.csv"),
    "E01.3": ("results/dame-m03-e013-v1", "power.csv"),
}
V3_EXECUTION = {
    "T05": [("scripts/run_dame_t05.py",
             ("/home/ginfolab/EnsembleLearning-screening-v1-run/data/processed/"
             "win_2026_single_contract_sequence_jan_may_v1.csv"), MISSION03["T05"][0])],
    "T04": [("scripts/run_dame_t04.py", MISSION03["T04"][0])],
    "T06": [("scripts/run_dame_t06.py", MISSION03["T06"][0])],
    "T02.5": [("scripts/run_dame_t02_5.py", MISSION03["T02.5"][0])],
    "E01.3": [("scripts/run_dame_e01_3.py", MISSION03["E01.3"][0])],
}
V3_BUDGETS = {"T05": 300, "T04": 240, "T06": 900, "T02.5": 180, "E01.3": 300}
V3_DEPENDENCIES = {
    "L01": (), "T05": (), "T04": (), "T06": (), "T02.5": ("T05",), "E01.3": (),
    "T04-real": ("L01", "T04"), "T03-real": ("L01", "T02.5", "T06"),
    "MTL-confirmation": ("E01.3", "T05", "T04-real"),
}


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def validate_evidence(task, *, committed=True, mission=MISSION02):
    directory, expected = mission[task["id"]]
    root = Path(directory).resolve()
    path = root / "manifest.json"
    data = json.loads(path.read_text())
    files = data["files"]
    if data["status"] != "complete" or expected not in files or not files:
        raise ValueError(f"Missing completion evidence for {task['id']}")
    for name, value in files.items():
        file = (root / name).resolve()
        if not file.is_relative_to(root) or digest(file) != value:
            raise ValueError(f"Evidence hash mismatch: {name}")
    if task["id"] == "E01.1" and data.get("stage") != "final":
        raise ValueError("E01.1 requires the frozen final evaluation")
    if task["id"] == "T02.4" and set(data.get("rows", {})) != {"early", "retrospective"}:
        raise ValueError("T02.4 feature availability analyses missing")
    if task["id"] == "E01.2" and data.get("seeds") != list(range(81000, 81024)):
        raise ValueError("E01.2 synthetic seed roster differs")
    if task["id"] == "A00" and data.get("verified_arms") != 120:
        raise ValueError("A00 campaign roster was not validated")
    if mission is MISSION03:
        if data.get("design") != digest(Path("experiments/dame-mission03.json")):
            raise ValueError("Mission 03 evidence does not match the frozen design")
        if task["id"] == "T04":
            artifacts = data["synthetic_files"]
            synthetic = (root / "synthetic-pilot").resolve()
            if not artifacts or data["pilot_rows"] != 24 or data["real_training"]:
                raise ValueError("T04 requires evidence from the synthetic pilot only")
            for name, value in artifacts.items():
                file = (synthetic / name).resolve()
                if not file.is_relative_to(synthetic) or digest(file) != value:
                    raise ValueError(f"Pilot hash mismatch: {name}")
    sha = digest(path)
    if committed and task["artifact_hashes"] != {f"{directory}/manifest.json": sha}:
        raise ValueError(f"Completion manifest no longer matches the verified queue: {task['id']}")
    return {f"{directory}/manifest.json": sha}


def transition(queue, task, state, reason):
    previous = task["status"]
    task["status"] = state
    queue.setdefault("events", []).append({
        "task": task["id"], "from": previous, "to": state,
        "at_utc": datetime.now(UTC).isoformat(), "reason": reason,
    })


def execute_approved(command, stream, timeout, lock_fd):
    environment = os.environ | {"OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1",
                                "MKL_NUM_THREADS": "1", "PYTHONPATH": "src:."}
    with subprocess.Popen([sys.executable, *command], env=environment,
                          stdout=stream, stderr=subprocess.STDOUT, start_new_session=True,
                          pass_fds=(lock_fd,)) as process:
        try:
            return process.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            os.killpg(process.pid, signal.SIGTERM)
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait()
            return 124


def validate_v2(queue, mission=MISSION02, dependencies=DEPENDENCIES):
    tasks = validate(queue)
    if set(tasks) != dependencies.keys():
        raise ValueError("Unexpected mission task roster")
    for key, deps in dependencies.items():
        if set(tasks[key]["depends_on"]) != set(deps):
            raise ValueError(f"Dependency contract differs: {key}")
        if key not in mission and tasks[key]["status"] != "REQUIRES_HUMAN_REVIEW":
            raise ValueError(f"Scientific gate cannot be opened by this queue: {key}")
    return tasks


def run_v2(args, schema=2):
    mission, dependencies, execution, budgets = (
        (MISSION03, V3_DEPENDENCIES, V3_EXECUTION, V3_BUDGETS) if schema == 3
        else (MISSION02, DEPENDENCIES, EXECUTION, BUDGETS)
    )
    if args.evidence or sum(bool(x) for x in (args.set, args.run, args.recover, args.verify)) > 1:
        raise ValueError("Choose one queue operation")
    log_root = Path("results/dame-mission02-queue-logs")
    log_root.mkdir(parents=True, exist_ok=True)
    lock_path = log_root / ".lock"
    if schema == 3:
        log_root = Path("results/dame-mission03-queue-logs")
        log_root.mkdir(parents=True, exist_ok=True)
    with lock_path.open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        queue = json.loads(args.queue.read_text())
        tasks = validate_v2(queue, mission, dependencies)
        if args.verify:
            for task in tasks.values():
                if task["status"] == "COMPLETED":
                    validate_evidence(task, mission=mission)
        if args.recover:
            task = tasks[args.recover]
            if task["status"] != "RUNNING":
                raise ValueError("Recovery requires an interrupted RUNNING attempt")
            state = "VALIDATING" if (Path(mission[task["id"]][0]) / "manifest.json").exists() else "FAILED"
            task["retryable"] = state == "FAILED"
            transition(queue, task, state, "recovered state under exclusive lock")
            save(args.queue, queue)
        if args.run or args.set:
            key = args.run or args.set[0]
            task = tasks[key]
            if key not in mission:
                raise ValueError(f"Explicit human review is required: {key}")
            for dependency in dependencies[key]:
                parent = tasks[dependency]
                if parent["status"] != "COMPLETED":
                    raise ValueError(f"Dependency incomplete: {dependency}")
                validate_evidence(parent, mission=mission)
            if args.run:
                if key not in execution or not task["authorized"]:
                    raise ValueError("Task is not authorized for execution")
                if task["status"] == "COMPLETED":
                    validate_evidence(task, mission=mission)
                    print(f"{key} already validated")
                    return
                if task["status"] not in {"PENDING", "FAILED", "VALIDATING"}:
                    raise ValueError("Recover interrupted tasks explicitly")
                manifest = Path(mission[key][0]) / "manifest.json"
                if task["status"] == "FAILED" and (
                    not task.get("retryable") or task["retries"] >= queue["retry_limit"]
                ):
                    raise ValueError("Retry cap or deterministic failure")
                if not manifest.exists():
                    task["retries"] += int(task["status"] == "FAILED")
                    task["attempts"] += 1
                    transition(queue, task, "RUNNING", "authorized local executor")
                    save(args.queue, queue)
                    log = log_root / f"{key}-{task['attempts']}.log"
                    with log.open("ab") as stream:
                        for command in execution[key]:
                            code = execute_approved(command, stream, budgets[key], lock.fileno())
                            if code:
                                task["retryable"] = code in (124, -signal.SIGTERM, -signal.SIGINT)
                                transition(queue, task, "FAILED", f"exit {code}; {log}")
                                save(args.queue, queue)
                                raise ValueError(f"Command failed: {log}")
                if task["status"] != "VALIDATING":
                    transition(queue, task, "VALIDATING", "manifest available for verification")
                    save(args.queue, queue)
            elif args.set[1] != "COMPLETED" or task["status"] != "VALIDATING":
                raise ValueError("Manual completion is available only after entering VALIDATING")
            task["artifact_hashes"] = validate_evidence(task, committed=False, mission=mission)
            transition(queue, task, "COMPLETED", "verified completion evidence")
            save(args.queue, queue)
        for task in queue["tasks"]:
            print(task["status"], task["id"], "attempts", task["attempts"])

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("queue", type=Path)
    parser.add_argument("--set", nargs=2, metavar=("TASK", "STATE"))
    parser.add_argument("--run", metavar="TASK")
    parser.add_argument("--recover", metavar="TASK")
    parser.add_argument("--verify", action="store_true")
    parser.add_argument("--evidence", nargs=2, action="append", metavar=("TASK", "FILE"))
    args = parser.parse_args()
    queue = json.loads(args.queue.read_text())
    if queue.get("schema") in (2, 3):
        run_v2(args, queue["schema"])
        return
    if args.run or args.recover or args.verify:
        parser.error("These operations require queue schema 2")
    if args.evidence:
        tasks = validate(queue)
        for task_id, raw_path in args.evidence:
            task = tasks.get(task_id)
            path = Path(raw_path)
            if task is None or not path.is_file():
                parser.error(f"Unknown task or missing evidence file: {task_id} {path}")
            resolved = path.resolve()
            try:
                recorded_path = str(resolved.relative_to(Path.cwd().resolve()))
            except ValueError:
                recorded_path = str(resolved)
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            if recorded_path not in task["artifacts"]:
                task["artifacts"].append(recorded_path)
            task["artifact_hashes"][recorded_path] = digest
        save(args.queue, queue)
    if args.set:
        task_id, state = args.set
        task = validate(queue).get(task_id)
        if task is None:
            parser.error(f"Unknown task {task_id}")
        if state not in STATES:
            parser.error(f"Unknown state {state}")
        if state == "RUNNING":
            if task not in ready(queue) and task["status"] != "RUNNING":
                parser.error("Task dependencies are not complete")
            if task["status"] == "FAILED":
                task["retries"] += 1
                if task["retries"] > queue["retry_limit"]:
                    parser.error("Task retry limit reached")
            task["attempts"] = task.get("attempts", 0) + 1
        previous = task["status"]
        task["status"] = state
        queue.setdefault("events", []).append({
            "task": task_id,
            "from": previous,
            "to": state,
            "at_utc": datetime.now(UTC).isoformat(),
        })
        save(args.queue, queue)
    tasks = validate(queue)
    for task in queue["tasks"]:
        print(task["status"], task["id"], "attempts", task.get("attempts", 0))
    print("READY", ", ".join(task["id"] for task in ready(queue)) or "none")
    print("BLOCKED", ", ".join(task["id"] for task in tasks.values()
                                if task["status"] == "PENDING" and
                                any(tasks[parent]["status"] != "COMPLETED"
                                    for parent in task["depends_on"])) or "none")


if __name__ == "__main__":
    main()
