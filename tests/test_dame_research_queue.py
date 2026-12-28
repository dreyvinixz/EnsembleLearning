from __future__ import annotations

import json

import pytest

from scripts.dame_research_queue import ready, validate


def task(task_id, *, depends_on=(), status="PENDING"):
    return {
        "id": task_id, "depends_on": list(depends_on), "status": status,
        "protocol": "protocol.json", "acceptance": ["pass"], "artifacts": [],
        "artifact_hashes": {}, "log": "run.log", "checkpoint": "manifest.json",
        "stop_conditions": ["mismatch"], "attempts": 0, "retries": 0,
    }


def test_queue_does_not_schedule_incomplete_dependencies_and_detects_cycles():
    queue = {"retry_limit": 2, "tasks": [task("a"), task("b", depends_on=("a",))]}
    assert [row["id"] for row in ready(queue)] == ["a"]
    queue["tasks"][0]["status"] = "COMPLETED"
    assert [row["id"] for row in ready(queue)] == ["b"]
    queue["tasks"][0]["depends_on"] = ["b"]
    with pytest.raises(ValueError, match="cycle"):
        validate(queue)


def test_queue_records_attempts_retries_and_artifact_hashes(tmp_path, monkeypatch, capsys):
    from scripts import dame_research_queue

    queue_path = tmp_path / "queue.json"
    queue_path.write_text(json.dumps({"retry_limit": 2, "events": [], "tasks": [task("a")]}))

    def invoke(*arguments):
        monkeypatch.setattr("sys.argv", ["queue", str(queue_path), *arguments])
        dame_research_queue.main()
        capsys.readouterr()

    invoke("--set", "a", "RUNNING")
    invoke("--set", "a", "FAILED")
    invoke("--set", "a", "RUNNING")
    artifact = tmp_path / "artifact.json"
    artifact.write_text('{"ok":true}\n')
    invoke("--evidence", "a", str(artifact))
    updated = json.loads(queue_path.read_text())
    observed = updated["tasks"][0]
    assert observed["attempts"] == 2 and observed["retries"] == 1
    assert len(updated["events"]) == 3
    assert observed["artifact_hashes"][str(artifact)]
