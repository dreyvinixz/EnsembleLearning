import json
from pathlib import Path

import numpy as np
import pytest

from scripts.audit_dame_mission02 import sha, write_manifest
from scripts.dame_research_queue import validate_evidence, validate_v2
from scripts.run_dame_e01_1 import DIRECTIONS, generate, indices, setup, truth_variance

ROOT = Path(__file__).resolve().parents[1]


def test_e01_integer_zero_rho_keeps_variance_and_stationary_indices():
    scenario = {"sizes": [17, 22, 20], "rho": 0, "corr": 0.6}
    p = setup(scenario)
    var, iid = truth_variance(scenario, p)
    np.testing.assert_allclose(var, iid)
    np.testing.assert_allclose(np.diag(var), .005**2 / 59)
    np.testing.assert_allclose(np.diag(DIRECTIONS @ var @ DIRECTIONS.T), 0.8 * .005**2 / 59)
    x, _ = generate(scenario, p, np.random.default_rng(17))
    assert max(g.std() for g in x) > 0
    rng = np.random.default_rng(2)
    for kind in ("moving", "circular", "stationary"):
        draws = indices(17, 10, 79, rng, kind)
        assert draws.shape == (79, 17)
        assert draws.min() >= 0 and draws.max() < 17



def test_queue_evidence_is_rehashed_and_sensitive_states_cannot_be_changed(tmp_path, monkeypatch):
    queue = json.loads((ROOT / "experiments/dame-autonomous-queue-v2.json").read_text())
    tasks = validate_v2(queue)
    monkeypatch.chdir(tmp_path)
    root = Path("results/dame-mission02-audit-v1")
    root.mkdir(parents=True)
    artifact = root / "estimands.csv"
    artifact.write_text("a,b\n1,2\n")
    write_manifest(root, {"status": "complete", "verified_arms": 120})
    tasks["A00"]["artifact_hashes"] = validate_evidence(tasks["A00"], committed=False)
    assert sha(root / "manifest.json") in validate_evidence(tasks["A00"]).values()
    artifact.write_text("a,b\n0,0\n")
    with pytest.raises(ValueError, match="hash mismatch"):
        validate_evidence(tasks["A00"])
    tasks["T03-real"]["status"] = "RUNNING"
    with pytest.raises(ValueError, match="gate"):
        validate_v2(queue)
