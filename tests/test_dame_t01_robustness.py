"""Protocol, traceability and analysis regressions, with an opt-in CUDA smoke test."""
import copy
import itertools
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from ensemble_learning.dame_target_tasks import resolve_target_runs
from ensemble_learning.pairing import align_predictions
from scripts.consolidate_dame_t01_robustness import (
    asymmetry,
    block_indices,
    coverage,
    family_intervals,
    paired_scores,
    simultaneous,
    target_frame,
)
from scripts.run_dame_t01_robustness import (
    PROTOCOL,
    choose_budgets,
    hashes,
    plan,
    read_json,
    save_new,
    verify_run,
)


def test_dry_run_has_exact_matrix_and_writes_nothing(tmp_path):
    output = tmp_path / "unused"
    cmd = [sys.executable, str(PROTOCOL.parents[1] / "scripts/run_dame_t01_robustness.py"),
           "--dry-run", "--output", str(output)]
    raw = subprocess.check_output(cmd)
    assert subprocess.check_output(cmd) == raw
    data = json.loads(raw)
    assert data["count"] == 120
    jobs = data["runs"]
    assert len({j["id"] for j in jobs}) == 120
    for seed in range(42, 52):
        for target in (5, 10, 15):
            arms = [j for j in jobs if j["seed"] == seed and j["target_horizon"] == target]
            assert len(arms) == 4
            for j in arms:
                resolve_target_runs(j["strategy"], target, j["auxiliary_horizons"])
    assert not output.exists()
    assert json.loads(subprocess.check_output([*cmd, "--benchmark"]))["count"] == 4


def make_probe(config, job):
    return {
        "experiment_id": job["id"],
        **{k: job[k] for k in ("seed", "target_horizon", "auxiliary_horizons")},
        "data_sha256": config["snapshot_sha256"], "label_availability_policy": "prior_session",
        "test_june_accessed": False, "validation_only": True,
        "folds": [
            {"fold": f, "epochs_run": 19, "best_epoch": 13,
             "initial_weights_sha256": "a"*64, "fit_batch_order_sha256": "b"*64}
            for f in config["anchors_by_fold"]
        ],
    }


def test_extension_is_paired_and_respects_patience():
    config = read_json(PROTOCOL)
    jobs = list(plan(config))[:8]
    probes = {j["id"]: make_probe(config, j) for j in jobs}
    f = probes[jobs[0]["id"]]["folds"][0]
    f.update(epochs_run=20, best_epoch=14)
    assert all(v["epochs"] == 20 for v in choose_budgets(config, jobs, probes).values())
    f["best_epoch"] = 15
    picks = choose_budgets(config, jobs, probes)
    assert picks["42:5"] == {"epochs": 40, "trigger": ["s42-b5-il/fold01"]}
    assert picks["42:10"]["epochs"] == 20
    f["fit_batch_order_sha256"] = "c"*64
    with pytest.raises(ValueError, match="ordered training"):
        choose_budgets(config, jobs, probes)


def test_integrity_guards_and_no_overwrite(tmp_path):
    config = read_json(PROTOCOL)
    job = next(plan(config))
    m = make_probe(config, job)
    save_new(tmp_path / "manifest.json", m)
    with pytest.raises(FileExistsError):
        save_new(tmp_path / "manifest.json", {})
    save_new(tmp_path / "integrity.json", {
        "job": job, "epochs": 20, "validation_only": True, "files": hashes(tmp_path),
    })
    assert verify_run(tmp_path, config, job, probe=True, epochs=20) == m
    (tmp_path / "manifest.json").write_text("{}")
    with pytest.raises(ValueError, match="hash"):
        verify_run(tmp_path, config, job, probe=True, epochs=20)


@pytest.mark.parametrize("target", [5, 10, 15])
def test_same_encoder_target_head_and_batches_without_fit(target):
    torch = pytest.importorskip("torch")
    from torch.utils.data import DataLoader

    from ensemble_learning.neural_training import (
        _batch_order_contract,
        _new_model,
        _paired_initialization,
    )
    from ensemble_learning.sequences import CausalWindows

    def fingerprint(strategy, seed):
        torch.manual_seed(seed)
        m = _new_model("gru", strategy, input_size=22, hidden_size=32, window_minutes=60)
        return _paired_initialization(m, strategy, target, seed)

    assert fingerprint("independent", 43) == fingerprint("mtl", 43)
    assert fingerprint("independent", 42) != fingerprint("mtl", 43)
    rows = CausalWindows(
        np.array([[0], [1]]),
        pd.DataFrame({"instrument": ["I", "I"], "session_date": ["2026-01-02"]*2,
                      "decision_time": ["a", "b"], f"y_{target}m": [0, 1]}),
        np.array([1, 1]),
    )
    order = _batch_order_contract(rows, seed=42, batch_size=256, target_horizon=target)
    assert order != _batch_order_contract(rows, seed=43, batch_size=256, target_horizon=target)
    flipped = CausalWindows(rows.row_indices[::-1], rows.anchors.iloc[::-1], rows.observed_candles)
    assert order != _batch_order_contract(flipped, seed=42, batch_size=256, target_horizon=target)
    loader_args = {"batch_size": 3, "shuffle": True}
    generator = torch.Generator().manual_seed(42)
    original = DataLoader(list(range(11)), generator=generator, **loader_args)
    list(original)
    resumed = DataLoader(list(range(11)), generator=torch.Generator().set_state(generator.get_state()),
                         **loader_args)
    assert [b.tolist() for b in original] == [b.tolist() for b in resumed]


def test_equal_day_weighting_and_strict_alignment():
    frame = pd.DataFrame({
        "instrument": "I", "session_date": ["2026-02-02"]*3 + ["2026-02-03"],
        "decision_time": ["2026-02-02T14:00Z", "2026-02-02T14:01Z",
                          "2026-02-02T14:02Z", "2026-02-03T14:00Z"],
        "fold": "fold01", "scale": "5m", "y_true": [1, 1, 1, 0], "p_up": [.5]*4,
    })
    candidate = frame.assign(p_up=[1., 1., 1., 1.])
    paired = align_predictions(frame, candidate.iloc[::-1])
    # paired_scores also reports every real fold; give it a complete fake development calendar.
    parts = [paired]
    for number in range(2, 5):
        parts.append(paired.assign(fold=f"fold0{number}"))
    _, scores = paired_scores(pd.concat(parts), 42, "b5<-b10")
    assert scores[0]["delta_brier_day"] == pytest.approx(.25)
    assert scores[0]["delta_brier"] == pytest.approx(0.)
    with pytest.raises(ValueError, match="populations"):
        align_predictions(frame, candidate.iloc[1:])
    changed = candidate.copy()
    changed.loc[0, "y_true"] = 0
    with pytest.raises(ValueError, match="y_true"):
        align_predictions(frame, changed)


def test_blocks_families_and_synthetic_coverage():
    config = copy.deepcopy(read_json(PROTOCOL))
    config["analysis"].update(block_length=3, sensitivity_block_lengths=[2], draws=25)
    indices = block_indices([5, 6], 3, 10, np.random.default_rng(42))
    assert (indices[:, :5] < 5).all() and (indices[:, 5:] >= 5).all()
    for start in (0, 5, 8):
        assert (np.diff(indices[:, start:start+3], axis=1) == 1).all()
    arr = np.full((11, 2), -.001)
    p, lo, hi, _ = simultaneous(arr, np.ones(11), indices, .95)
    np.testing.assert_allclose([p, lo, hi], -.001)
    config["sessions_by_fold"] = {f"fold0{i}": 5 for i in range(1, 5)}
    idx = pd.MultiIndex.from_product([config["sessions_by_fold"], range(5), [42, 43]],
                                     names=["fold", "session_date", "seed"])
    columns = [f"b{t}<-{'+'.join(f'b{a}' for a in aux)}" for t in config["targets"]
               for k in (1, 2) for aux in itertools.combinations(
                   [a for a in config["targets"] if a != t], k)]
    values = pd.DataFrame(np.zeros((len(idx), 9)), index=idx, columns=columns)
    values["b5<-b10"] = -.002
    assert asymmetry(values, config["targets"])["asym_b5_b10"].eq(-.002).all()
    counts = pd.Series(1, index=idx.droplevel("seed").unique())
    intervals = family_intervals(values, counts, config)
    assert set(intervals.family) == {"primary", "asymmetry"}
    assert len(intervals) == 2 * 2 * 2 * (9 + 3)
    assessed = coverage(config, reps=2, draws=8)
    assert assessed == coverage(config, reps=2, draws=8)
    assert len(assessed) == 2 * 4 * 2 * 2


def test_target_frame_rejects_wrong_fold_month_without_accessing_reserved_data(monkeypatch):
    data = pd.DataFrame({"seed": [42], "strategy": ["independent"], "architecture": ["gru"],
                         "session_date": ["2026-05-04"], "fold": ["fold01"], "scale": ["5m"]})
    monkeypatch.setattr(pd, "read_parquet", lambda _: data)
    config = read_json(PROTOCOL)
    with pytest.raises(ValueError, match="identity or dates"):
        target_frame(Path("unused.parquet"), next(plan(config)), config)


def test_external_phase_requires_frozen_budget(tmp_path, monkeypatch):
    from scripts import run_dame_t01_robustness as runner

    config = read_json(PROTOCOL)
    jobs = list(plan(config, benchmark=True))
    snapshot = tmp_path / "fixture"
    snapshot.write_text("synthetic snapshot")
    config["snapshot_sha256"] = runner.sha(snapshot)
    root = tmp_path / "campaign"
    args = runner.argparse.Namespace(snapshot=snapshot, output=root, jobs=2, gpu="0",
                                     vram_per_job_mib=2048, ram_per_job_mib=4096,
                                     resume=False, benchmark=True)
    monkeypatch.setattr(runner, "admission", lambda *a: "GPU-SYNTHETIC")
    package_version = runner.importlib.metadata.version
    monkeypatch.setattr(
        runner.importlib.metadata, "version",
        lambda package: "synthetic" if package == "torch" else package_version(package),
    )

    from contextlib import nullcontext

    monkeypatch.setattr(runner, "lock", lambda *a: nullcontext(123))
    observed = []

    def phase(root, config, jobs, phase, budgets, args, device_id, lock_fds):
        observed.append(phase)
        if phase == "final":
            assert read_json(root / "selection.json")["budgets"] == budgets
            assert budgets["42:5"]["epochs"] == 40
            return {}
        assert budgets["42:5"]["epochs"] == 20
        probes = {j["id"]: make_probe(config, j) for j in jobs}
        for j in jobs:
            path = root / "probe" / j["id"]
            path.mkdir(exist_ok=True)
            if not (path / "integrity.json").exists():
                save_new(path / "integrity.json", {"fixture": True})
        probes[jobs[0]["id"]]["folds"][0].update(epochs_run=20, best_epoch=17)
        return probes

    monkeypatch.setattr(runner, "run_phase", phase)
    runner.execute(args, config, jobs)
    args.resume = True
    runner.execute(args, config, jobs)
    assert observed == ["probe", "final", "probe", "final"]
    (root / "probe" / jobs[0]["id"] / "integrity.json").write_text("{}")
    with pytest.raises(ValueError, match="Frozen budget selection"):
        runner.execute(args, config, jobs)
    assert observed[-1] == "probe"


def test_probe_checkpoint_continues_without_restarting_inner_epoch(tmp_path, monkeypatch):
    """Exercise real state serialization and resume with zero optimizer updates."""
    from types import SimpleNamespace

    torch = pytest.importorskip("torch")
    from ensemble_learning import neural_training as trainer

    normalizer = {"median": [0.0], "mean": [0.0], "scale": [1.0]}
    data = SimpleNamespace(y=np.array([0, 1]), normalizer=normalizer)

    class Dataset:
        y = data.y
        normalizer = data.normalizer

        def __len__(self):
            return 2

    def empty_loader(*args, **kwargs):
        return ()

    calls = []

    def fake_evaluate(model, loader, **kwargs):
        calls.append(1)
        return {5: {"loss": 1 / len(calls), "y_true": np.array([0, 1]),
                    "p_up": np.array([0.25, 0.75])}}

    monkeypatch.setattr(trainer, "DataLoader", empty_loader)
    monkeypatch.setattr(trainer, "_evaluate", fake_evaluate)
    probe = tmp_path / "probe"
    probe.joinpath("checkpoints").mkdir(parents=True)
    final = tmp_path / "final"
    final.mkdir()
    options = {
        "architecture": "gru", "strategy": "independent", "fold_name": "fold01",
        "experiment_id": "fixture", "fit_dataset": Dataset(), "full_train_dataset": Dataset(),
        "early_validation_dataset": Dataset(), "prediction_dataset": Dataset(),
        "target_list": [5], "input_size": 2, "hidden_size": 32, "window_minutes": 60,
        "seed": 42, "device": torch.device("cpu"), "patience": 6, "batch_size": 256,
        "learning_rate": 0.001, "weight_decay": 0.0001, "columns": ["x"],
        "normalizer": normalizer, "snapshot_sha256": "fixture", "precision": "fp32",
        "num_workers": 0, "compile_model": False, "allow_tf32": False,
        "refit_after_early_stopping": False, "target_horizon": 5, "paired_initialization": True,
    }
    predictions, history, _ = trainer._train_one_fold(
        **options, epochs=2, checkpoint_dir=probe / "checkpoints", validation_only=True,
    )
    assert not predictions and len(calls) == 4
    pd.DataFrame(history).to_csv(probe / "training_history.csv", index=False)
    _, history, fit = trainer._train_one_fold(
        **options, epochs=3, checkpoint_dir=final, resume_inner_dir=probe,
    )
    assert fit["resumed_inner_epochs"] == 2
    assert [row["epoch"] for row in history] == [1, 2, 3]
    assert len(calls) == 7  # one epoch of internal scoring, then final scoring


@pytest.mark.skipif(os.environ.get("DAME_T01_CUDA_SMOKE") != "1", reason="Opt-in CUDA fit")
def test_cuda_extension_matches_uninterrupted_optimization(tmp_path, monkeypatch):
    torch = pytest.importorskip("torch")
    from ensemble_learning import neural_training as trainer

    assert torch.cuda.is_available(), "The opt-in test requires CUDA"
    monkeypatch.setenv("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    # Drive only the extension decision. Validation, gradients and scoring use real tensors.
    selection_scores = iter(())
    monkeypatch.setattr(trainer, "selection_loss", lambda *_: next(selection_scores))
    rng_trace = []
    optimizers = []
    original_adamw = torch.optim.AdamW

    class ObservedAdamW(original_adamw):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            optimizers.append(self)

        def step(self, *args, **kwargs):
            # Advance both streams so a missing restore is observable even with a
            # deterministic GRU and a private DataLoader generator.
            rng_trace.append((torch.rand(1).item(), torch.rand(1, device="cuda").item()))
            return super().step(*args, **kwargs)

    monkeypatch.setattr(torch.optim, "AdamW", ObservedAdamW)
    config = read_json(PROTOCOL)
    training = config["training"]
    base, extended = training["epochs"], config["extension"]["max_epochs"]
    normalizer = {"median": [0.0], "mean": [0.0], "scale": [1.0]}
    inputs = torch.randn(260, 60, 2, generator=torch.Generator().manual_seed(31))
    labels = torch.arange(len(inputs)) % 2

    def dataset(features, targets):
        result = torch.utils.data.TensorDataset(features, targets)
        result.y = targets.numpy()
        result.normalizer = normalizer
        return result

    fit_data = dataset(inputs, labels)
    evaluation_data = dataset(inputs[:8], labels[:8])
    options = {
        "architecture": "gru", "strategy": "independent", "fold_name": "fold01",
        "experiment_id": "cuda-smoke", "fit_dataset": fit_data, "full_train_dataset": fit_data,
        "early_validation_dataset": evaluation_data, "prediction_dataset": evaluation_data,
        "target_list": [5], "input_size": 2, "hidden_size": 32, "window_minutes": 60,
        "seed": 42, "device": torch.device("cuda"), "patience": training["patience"],
        "batch_size": 256, "learning_rate": 0.001, "weight_decay": 0.0001,
        "columns": ["x"], "normalizer": normalizer, "snapshot_sha256": "synthetic",
        "precision": "fp32", "num_workers": 0, "compile_model": False, "allow_tf32": False,
        "refit_after_early_stopping": True, "target_horizon": 5, "paired_initialization": True,
    }
    probe = tmp_path / "probe"
    probe.joinpath("checkpoints").mkdir(parents=True)
    selection_scores = iter(range(extended, extended - base, -1))
    _, history, probe_fold = trainer._train_one_fold(
        **options, epochs=base, checkpoint_dir=probe / "checkpoints", validation_only=True,
    )
    config["anchors_by_fold"] = {"fold01": len(evaluation_data)}
    job = next(plan(config, benchmark=True))
    probe_fold["fit_batch_order_sha256"] = "a" * 64
    budgets = choose_budgets(config, [job], {job["id"]: {"folds": [probe_fold]}})
    assert budgets["42:5"] == {"epochs": extended, "trigger": [f"{job['id']}/fold01"]}
    pd.DataFrame(history).to_csv(probe / "training_history.csv", index=False)

    final, uninterrupted = tmp_path / "resumed", tmp_path / "uninterrupted"
    final.mkdir()
    uninterrupted.mkdir()
    selection_scores = iter(range(extended - base, 0, -1))
    resumed_predictions, resumed_history, resumed = trainer._train_one_fold(
        **options, epochs=extended, checkpoint_dir=final, resume_inner_dir=probe,
    )
    resumed_trace = rng_trace.copy()
    rng_trace.clear()
    selection_scores = iter(range(extended, 0, -1))
    reference_predictions, reference_history, reference = trainer._train_one_fold(
        **options, epochs=extended, checkpoint_dir=uninterrupted,
    )
    assert resumed["resumed_inner_epochs"] == base and reference["resumed_inner_epochs"] == 0
    for key in ("epochs_run", "best_epoch", "refit_epochs"):
        assert resumed[key] == reference[key] == extended
    assert resumed_trace == rng_trace
    for column in ("train_loss", "validation_loss"):
        np.testing.assert_array_equal(
            [row[column] for row in resumed_history[base:]],
            [row[column] for row in reference_history[base:]],
        )
    np.testing.assert_array_equal(resumed_predictions[5]["p_up"], reference_predictions[5]["p_up"])
    for file in final.glob("*.pt"):
        assert file.read_bytes() == (uninterrupted / file.name).read_bytes()
    assert len(list(final.glob("*.pt"))) == 4
    probe_optimizer, resumed_optimizer, _, reference_optimizer, _ = optimizers
    for state in probe_optimizer.state.values():
        assert state["step"].item() == base * 2
    for resumed_state, reference_state in zip(
        resumed_optimizer.state.values(), reference_optimizer.state.values(), strict=True,
    ):
        assert resumed_state["step"].item() == extended * 2
        for key in ("step", "exp_avg", "exp_avg_sq"):
            torch.testing.assert_close(resumed_state[key], reference_state[key], rtol=0, atol=0)
