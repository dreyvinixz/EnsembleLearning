"""The monthly audit must reject altered snapshots before parsing or training."""
import json
import os
import subprocess
import sys
from pathlib import Path


def test_monthly_audit_rejects_mismatched_hash(tmp_path):
    root = Path(__file__).resolve().parents[1]
    data = tmp_path / "data" / "processed"
    reports = tmp_path / "reports" / "win_single_contract_v1"
    data.mkdir(parents=True)
    reports.mkdir(parents=True)
    (data / "win_2026_single_contract_sequence_jan_may_v1.csv").write_text(
        "untrusted,contents\n1,2\n", encoding="utf-8"
    )
    (reports / "sequence_snapshot_manifest.json").write_text(
        json.dumps({"snapshot_sha256": "0" * 64}), encoding="utf-8"
    )
    env = os.environ.copy()
    env["PYTHONPATH"] = str(root / "src")
    result = subprocess.run(
        [sys.executable, str(root / "scripts" / "audit_monthly_rerun.py")],
        cwd=tmp_path, env=env, capture_output=True, text=True, check=False,
    )
    assert result.returncode != 0
    assert "AssertionError" in result.stderr
