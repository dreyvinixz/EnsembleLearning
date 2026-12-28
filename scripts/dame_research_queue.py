"""Validate, inspect, and atomically update the persistent DAME research queue."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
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
    temporary.write_text(json.dumps(queue, indent=2) + "\n")
    os.replace(temporary, path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("queue", type=Path)
    parser.add_argument("--set", nargs=2, metavar=("TASK", "STATE"))
    parser.add_argument("--evidence", nargs=2, action="append", metavar=("TASK", "FILE"))
    args = parser.parse_args()
    queue = json.loads(args.queue.read_text())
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
