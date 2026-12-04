"""Build the monthly WIN F0 predictive tensors from audited, saved predictions."""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import tempfile
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from ensemble_learning import HORIZONS
from ensemble_learning.contracts import timestamp_column, validate_sequence_frame
from ensemble_learning.feature_contract import F0_SHA256, contract_for_snapshot
from ensemble_learning.pairing import KEYS
from ensemble_learning.sequences import build_causal_windows
from ensemble_learning.tracking import walk_forward_folds

ARCHITECTURES = ("mlp", "cnn1d", "lstm", "gru")
STRATEGIES = ("independent", "mtl")
SEEDS = (42, 43)
CLASSICAL_MODELS = (
    "majority", "logreg", "random_forest", "hist_gradient_boosting", "xgboost",
    "gaussian_nb", "decision_tree", "catboost", "lightgbm",
)
SCALES = tuple(f"{h}m" for h in HORIZONS)
TARGETS = [f"y_{scale}" for scale in SCALES]
ANCHOR_KEYS = ["instrument", "session_date", "decision_time", "fold"]
FOLDS = ("fold01", "fold02", "fold03", "fold04")
PARTITIONS = {"oof_feb_apr": 26_978, "may_validation": 8_121}
ROWS = sum(PARTITIONS.values()) * len(SCALES)


def sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def population(snapshot: Path):
    contract = contract_for_snapshot(snapshot)
    require(contract.snapshot_sha256 == F0_SHA256, "Expected the monthly F0 snapshot")
    frame = validate_sequence_frame(pd.read_csv(snapshot))
    contract.validate_dates(frame)
    features = list(contract.validate(contract.features, [x for x in frame if x.startswith("x_")]))
    folds = walk_forward_folds(frame)
    require(tuple(f["fold"] for f in folds) == FOLDS, "Unexpected monthly folds")
    anchors = pd.concat([
        build_causal_windows(fold["oof"], feature_columns=features, target_columns=TARGETS)
        .anchors.assign(fold=fold["fold"])
        for fold in folds
    ], ignore_index=True).sort_values(["fold", "session_date", "decision_time", "instrument"])
    anchors = anchors.reset_index(drop=True)
    require(not anchors.duplicated(ANCHOR_KEYS).any(), "Duplicate anchors")
    require(anchors[TARGETS].isin([0, 1]).all().all(), "Ineligible joint horizon labels")
    counts = [int(anchors.fold.ne("fold04").sum()), int(anchors.fold.eq("fold04").sum())]
    require(counts == list(PARTITIONS.values()), f"Unexpected joint anchor counts: {counts}")
    metadata = [
        {k: v for k, v in fold.items() if k not in ("train", "oof")}
        | {"anchors": int(anchors.fold.eq(fold["fold"]).sum()),
           "evaluation_cutoff_utc": fold["oof"].decision_time.min().isoformat()}
        for fold in folds
    ]
    return contract, anchors, metadata


def prediction_reference(anchors: pd.DataFrame) -> tuple[pd.MultiIndex, np.ndarray]:
    keys = anchors.loc[anchors.index.repeat(len(SCALES)), ANCHOR_KEYS].copy()
    keys["scale"] = np.tile(SCALES, len(anchors))
    return pd.MultiIndex.from_frame(keys[KEYS]), anchors[TARGETS].to_numpy(dtype=np.uint8).ravel()


def align_predictions(frame, reference, labels, *, label="y_true", probability="p_up"):
    """Return canonical flat indices in source row order and untouched float64 probabilities."""
    keys = frame[KEYS].copy()
    require(not keys.isna().any().any(), "Missing prediction key")
    keys["session_date"] = keys.session_date.astype(str)
    keys["decision_time"] = timestamp_column(keys, "decision_time").astype("datetime64[ns, UTC]")
    require(keys.session_date.between("2026-02-01", "2026-05-31").all(),
            "Prediction session outside February–May")
    index = pd.MultiIndex.from_frame(keys)
    require(index.is_unique, "Duplicate prediction keys")
    positions = reference.get_indexer(index)
    require(len(index) == len(reference) and (positions >= 0).all(),
            "Prediction keys differ from joint horizon population")
    require(np.array_equal(frame[label].to_numpy(), labels[positions]), "Prediction labels differ")
    p = frame[probability].to_numpy(dtype=np.float64)
    require(np.isfinite(p).all() and ((p >= 0) & (p <= 1)).all(), "Invalid probabilities")
    return positions, p


def canonical_matrix(positions, values, anchor_count):
    result = np.empty((anchor_count, len(SCALES)), dtype=np.float64)
    result.ravel()[positions] = values
    return result


def reconstruct(matrix, positions, values):
    """Verify exact float64 reconstruction in the source file's row order."""
    actual = matrix.ravel()[positions]
    require(np.array_equal(actual, values), "Tensor reconstruction differs from source probabilities")
    return float(np.max(np.abs(actual - values)))


def summarize_neural(p):
    """Average the two seeds, then average the four architectures within each strategy."""
    p_avg = p.mean(axis=4, dtype=np.float64)
    groups = p_avg.mean(axis=1, dtype=np.float64)
    return p_avg, groups


def check_file(path, digest):
    require(sha256(path) == digest, f"SHA-256 mismatch: {path}")


def check_columns(frame, **values):
    for column, value in values.items():
        require(frame[column].eq(value).fillna(False).all(), f"Prediction identity mismatch: {column}")


def source_config(path):
    manifest, config = path / "manifest.json", path / "config.yaml"
    return read_json(manifest), read_json(config), {
        "manifest_sha256": sha256(manifest), "config_sha256": sha256(config),
    }


def verify_manifest_folds(manifest, expected):
    bounds = ("fold", "train_start", "train_end", "oof_start", "oof_end")
    signatures = {tuple(f[k] for k in bounds) for f in manifest["folds"]}
    require(signatures == {tuple(f[k] for k in bounds) for f in expected},
            f"Run fold boundaries differ: {manifest['experiment_id']}")
    counts = {f["fold"]: f["anchors"] for f in expected}
    for fold in manifest["folds"]:
        if "n_prediction_anchors" in fold:
            require(fold["n_prediction_anchors"] == counts[fold["fold"]],
                    f"Run anchor count differs: {manifest['experiment_id']}")


def verify_neural_checkpoints(path, identity, recovery, inventory, features, manifest):
    import torch

    from ensemble_learning.neural_training import (
        normalizer_sha256,
        validate_checkpoint_preprocessor,
    )

    arch, strategy, seed = identity
    groups = [[h] for h in HORIZONS] if strategy == "independent" else [list(HORIZONS)]
    specifications = {
        f"{fold}_{arch}_{strategy}_{'_'.join(f'{h}m' for h in horizons)}_refit_best.pt":
        (fold, horizons)
        for fold, horizons in itertools.product(FOLDS, groups)
    }
    hashes = recovery["checkpoint_sha256"]
    normalizers = recovery["normalizer_sha256"]
    require(set(hashes) == set(normalizers) == set(specifications) == set(inventory),
            f"Checkpoint inventory differs for {path.name}")
    recorded_refits = {
        name for task in manifest["folds"] for name in task["checkpoints"]
        if name.endswith("_refit_best.pt")
    }
    require(recorded_refits == set(specifications), f"Manifest refit inventory differs: {path.name}")
    for name, (fold, horizons) in specifications.items():
        file = path / "checkpoints" / name
        require(hashes[name] == inventory[name], f"Published checkpoint hash differs: {name}")
        check_file(file, hashes[name])
        checkpoint = torch.load(file, map_location="cpu", weights_only=True)
        require(
            [checkpoint[k] for k in ("architecture", "strategy", "seed", "target_list")]
            == [arch, strategy, seed, horizons]
            and checkpoint["training_partition"] == "complete_purged_fold_train"
            and checkpoint["target_protocol"] == "b0_retrospective"
            and (checkpoint["window_minutes"], checkpoint["minimum_observed"]) == (60, 48)
            and checkpoint.get("fold", fold) == fold
            and checkpoint.get("snapshot_sha256", F0_SHA256) == F0_SHA256,
            f"Checkpoint metadata differs: {name}",
        )
        normalizer = checkpoint["normalizer"]
        validate_checkpoint_preprocessor(checkpoint, features, normalizer)
        require(normalizer_sha256(features, normalizer) == normalizers[name],
                f"Normalizer hash differs: {name}")
    return {"checkpoint_sha256": hashes, "normalizer_sha256": normalizers}


def verify_classical_checkpoints(path, anchors, features, probabilities):
    """Link trusted local checkpoints to archived probabilities without fitting models."""
    expected = {f"{fold}_{scale}.joblib" for fold, scale in itertools.product(FOLDS, SCALES)}
    require({p.name for p in (path / "checkpoints").glob("*.joblib")} == expected,
            f"Classical checkpoint inventory differs: {path.name}")
    checks = {}
    for fold, scale in itertools.product(FOLDS, SCALES):
        file = path / "checkpoints" / f"{fold}_{scale}.joblib"
        model = joblib.load(file)
        require(np.array_equal(model.classes_, [0, 1]), f"Checkpoint class order: {file.name}")
        selected = anchors.fold.eq(fold)
        predicted = model.predict_proba(anchors.loc[selected, features])[:, 1]
        error = float(np.max(np.abs(predicted - probabilities[selected, SCALES.index(scale)])))
        require(np.isfinite(error) and error <= 1e-12, f"Checkpoint predictions differ: {file}")
        checks[file.name] = {"sha256": sha256(file), "max_abs_prediction_error": error}
    return checks


def load_neural(name, path, original_root, entry, inventory, features, reference, labels, folds):
    recovery_file = path.parent / "manifest.json"
    recovery = read_json(recovery_file)
    require(
        recovery["original_experiment"] == name and recovery["snapshot_sha256"] == F0_SHA256
        and recovery["test_june_accessed"] is False and recovery["trained"] is False
        and recovery["prediction_rows"] == ROWS and recovery["prediction_keys"] == KEYS
        and recovery["recovered_predictions_sha256"] == entry["sha256"],
        f"Recovery manifest mismatch: {name}",
    )
    original = original_root / name
    manifest, config, hashes = source_config(original)
    identity = tuple(manifest[k] for k in ("architecture", "strategy", "seed"))
    require(
        manifest["experiment_id"] == name and manifest["data_sha256"] == F0_SHA256
        and manifest["test_june_accessed"] is False and manifest["feature_columns"] == features
        and manifest["target_protocol"] == "b0_retrospective"
        and manifest["target_class_mapping"] == {"0": "DOWNTREND", "1": "UPTREND"}
        and tuple(config[k] for k in ("architecture", "strategy", "seed")) == identity
        and config["target_protocol"] == "b0_retrospective" and config["features"] == features
        and config["horizons"] == list(HORIZONS) and config["refit_after_early_stopping"] is True
        and (config["window_minutes"], config["minimum_observed_candles"],
             config["first_decision_local"]) == (60, 48, "10:00"),
        f"Original neural identity or F0 contract mismatch: {name}",
    )
    verify_manifest_folds(manifest, folds)
    arch, strategy, seed = identity
    check_columns(inventory, git_commit=manifest["git_commit"], snapshot_sha256=F0_SHA256,
                  architecture=arch, strategy=strategy, seed=seed, test_june_accessed=False)
    ckpt_hashes = dict(zip(inventory.checkpoint, inventory.checkpoint_sha256, strict=True))
    ckpts = verify_neural_checkpoints(original, identity, recovery, ckpt_hashes, features, manifest)
    original_file = original / "predictions.parquet"
    raw = pd.read_parquet(original_file)
    check_columns(raw, architecture=arch, strategy=strategy, seed=seed,
                  target_protocol="b0_retrospective")
    raw_selection = align_predictions(raw, reference, labels)
    corrected = pd.read_parquet(path)
    corrected_selection = align_predictions(
        corrected, reference, labels, label="y_true_recovered", probability="p_corrected"
    )
    archival_selection = align_predictions(corrected, reference, labels, label="y_true_original")
    original_matrix = canonical_matrix(*raw_selection, len(labels) // len(SCALES))
    reconstruct(original_matrix, *archival_selection)
    reconstruct(original_matrix, *align_predictions(
        corrected, reference, labels, label="y_true_original", probability="p_old_reproduced"
    ))
    return identity, corrected_selection, raw_selection, {
        **hashes, **ckpts, "predictions_sha256": entry["sha256"],
        "recovery_manifest_sha256": sha256(recovery_file),
        "original_predictions_sha256": sha256(original_file), "run_commit": manifest["git_commit"],
        "original_predictions": str(original_file), "corrected_predictions": str(path),
        "architecture": arch, "strategy": strategy, "seed": seed,
    }


def load_classical(name, path, entry, anchors, features, reference, labels, folds):
    manifest, config, hashes = source_config(path.parent)
    require(
        manifest["model"] == config["model"] == name and manifest["seed"] == config["seed"] == 42
        and manifest["data_sha256"] == F0_SHA256 and manifest["test_june_accessed"] is False
        and manifest["features"] == config["features"] == features
        and config.get("feature_contract_id", "F0-historical") == "F0-historical"
        and config.get("feature_contract_snapshot_sha256", F0_SHA256) == F0_SHA256,
        f"Classical identity or F0 contract mismatch: {name}",
    )
    verify_manifest_folds(manifest, folds)
    frame = pd.read_parquet(path)
    check_columns(frame, model=name, seed=42)
    selection = align_predictions(frame, reference, labels)
    matrix = canonical_matrix(*selection, len(anchors))
    checkpoints = verify_classical_checkpoints(path.parent, anchors, features, matrix)
    return selection, {
        **hashes, "model": name, "seed": 42, "experiment_id": manifest["experiment_id"],
        "run_commit": manifest["git_commit"], "predictions": str(path),
        "predictions_sha256": entry["sha256"], "checkpoints": checkpoints,
    }


def save_partitions(root, anchors, neural, legacy, classical):
    outputs, dimensions = {}, {}
    for partition, count in PARTITIONS.items():
        selected = anchors.fold.eq("fold04").to_numpy()
        if partition == "oof_feb_apr":
            selected = ~selected
        directory = root / partition
        directory.mkdir()
        index = anchors.loc[selected, ANCHOR_KEYS].copy()
        index.insert(0, "anchor_index", np.arange(count))
        index.insert(1, "global_anchor_index", index.index.to_numpy())
        index.to_parquet(directory / "anchors.parquet", index=False)
        restored = pd.read_parquet(directory / "anchors.parquet")
        pd.testing.assert_frame_equal(index.reset_index(drop=True), restored)
        p_avg, groups = summarize_neural(neural[selected])
        arrays = {
            "P": neural[selected], "P_avg": p_avg, "P_group": groups,
            "P_classical": classical[selected], "P_legacy_audit": legacy[selected],
            "y_true": anchors.loc[selected, TARGETS].to_numpy(dtype=np.uint8),
        }
        dimensions[partition] = {}
        for name, array in arrays.items():
            path = directory / f"{name}.npy"
            np.save(path, array, allow_pickle=False)
            require(np.array_equal(np.load(path, allow_pickle=False), array),
                    f"Array round trip differs: {path}")
            dimensions[partition][name] = {"shape": list(array.shape), "dtype": str(array.dtype)}
        for path in sorted(directory.iterdir()):
            outputs[str(path.relative_to(root))] = sha256(path)
    return outputs, dimensions


def read_partition_array(root, name):
    return np.concatenate([
        np.load(root / partition / f"{name}.npy", allow_pickle=False)
        for partition in PARTITIONS
    ])


def build_tensor(snapshot, alignment, inventory, original_neural_root, output, *, repo_root):
    """Audit source artifacts and atomically publish a complete private tensor directory."""
    require(not output.exists(), f"Output already exists: {output}")
    aligned = read_json(alignment)
    require(aligned["keys"] == KEYS and aligned["reference_rows"] == ROWS
            and aligned["labels_match"] is True, "Unexpected published alignment contract")
    entries = aligned["files"]
    neural_names = set(entries) - set(CLASSICAL_MODELS)
    require(set(CLASSICAL_MODELS).issubset(entries) and len(neural_names) == 16,
            "Expected nine classical and sixteen neural prediction files")
    checkpoint_inventory = pd.read_csv(inventory, dtype={"checkpoint_sha256": str})
    checkpoint_inventory = checkpoint_inventory.loc[checkpoint_inventory.experiment.isin(neural_names)]
    require(not checkpoint_inventory.duplicated(["experiment", "checkpoint"]).any(),
            "Duplicate checkpoint hashes in published inventory")

    contract, anchors, fold_metadata = population(snapshot)
    reference, labels = prediction_reference(anchors)
    features = list(contract.features)
    n = len(anchors)
    neural = np.empty((n, len(ARCHITECTURES), len(STRATEGIES), len(SCALES), len(SEEDS)))
    legacy = np.empty_like(neural)
    classical = np.empty((n, len(CLASSICAL_MODELS), len(SCALES)))
    selections, sources = {}, {}
    used_slots = set()
    identity_set = set(itertools.product(ARCHITECTURES, STRATEGIES, SEEDS))
    for name, entry in sorted(entries.items()):
        path = repo_root / entry["file"]
        require(entry["rows"] == ROWS, f"Expected {ROWS} predictions: {name}")
        check_file(path, entry["sha256"])
        if name in CLASSICAL_MODELS:
            selection, sources[name] = load_classical(
                name, path, entry, anchors, features, reference, labels, fold_metadata
            )
            index = CLASSICAL_MODELS.index(name)
            classical[:, index, :] = canonical_matrix(*selection, n)
            selections[name] = (index, selection)
            continue
        rows = checkpoint_inventory.loc[checkpoint_inventory.experiment.eq(name)]
        identity, current, prior, sources[name] = load_neural(
            name, path, original_neural_root, entry, rows, features, reference, labels, fold_metadata
        )
        require(identity in identity_set and identity not in used_slots,
                f"Unknown or duplicate neural identity: {identity}")
        used_slots.add(identity)
        arch, strategy, seed = identity
        i, j, k = ARCHITECTURES.index(arch), STRATEGIES.index(strategy), SEEDS.index(seed)
        neural[:, i, j, :, k] = canonical_matrix(*current, n)
        legacy[:, i, j, :, k] = canonical_matrix(*prior, n)
        sources[name]["tensor_indices"] = {"architecture": i, "strategy": j, "seed": k}
        selections[name] = ((i, j, k), current, prior)
    require(used_slots == identity_set, "Missing neural tensor slots")

    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent, prefix=".tensor-") as staging:
        root = Path(staging) / "artifact"
        root.mkdir(mode=0o700)
        hashes, dimensions = save_partitions(root, anchors, neural, legacy, classical)
        stored_neural = read_partition_array(root, "P")
        stored_legacy = read_partition_array(root, "P_legacy_audit")
        stored_classical = read_partition_array(root, "P_classical")
        for name, selection in selections.items():
            if name in CLASSICAL_MODELS:
                index, values = selection
                sources[name]["reconstruction_max_abs_error"] = reconstruct(
                    stored_classical[:, index, :], *values
                )
            else:
                (i, j, k), current, prior = selection
                sources[name]["reconstruction_max_abs_error"] = reconstruct(
                    stored_neural[:, i, j, :, k], *current
                )
                sources[name]["legacy_reconstruction_max_abs_error"] = reconstruct(
                    stored_legacy[:, i, j, :, k], *prior
                )

        manifest = {
            "schema_version": 1,
            "snapshot_sha256": contract.snapshot_sha256,
            "feature_contract": contract.contract_id,
            "feature_columns": features,
            "target_contract": "b0_retrospective",
            "target_class_mapping": {"0": "DOWNTREND", "1": "UPTREND"},
            "b0_historical_availability": "NOT_EVALUATED",
            "label_availability_policy": "simulated_post_session",
            "test_june_accessed": False,
            "joint_eligibility": {"window_minutes": 60, "minimum_observed_candles": 48,
                                  "first_decision_local": "10:00", "require_all_horizons": True},
            "anchor_sort": ["fold", "session_date", "decision_time", "instrument"],
            "anchor_keys": ANCHOR_KEYS,
            "prediction_keys": KEYS,
            "decision_time_timezone": "UTC",
            "session_timezone": "America/Sao_Paulo",
            "prediction_rows_per_run": ROWS,
            "axis_identities": {"architecture": ARCHITECTURES, "strategy": STRATEGIES,
                                "horizon": SCALES, "seed": SEEDS, "model": CLASSICAL_MODELS},
            "array_axes": {
                "P": ["anchor", "architecture", "strategy", "horizon", "seed"],
                "P_legacy_audit": ["anchor", "architecture", "strategy", "horizon", "seed"],
                "P_avg": ["anchor", "architecture", "strategy", "horizon"],
                "P_group": ["anchor", "strategy", "horizon"],
                "P_classical": ["anchor", "model", "horizon"],
                "y_true": ["anchor", "horizon"],
            },
            "aggregation": {"seed_weights": [0.5, 0.5], "architecture_weights": [0.25] * 4,
                            "IL_strategy": "independent", "MTL_strategy": "mtl"},
            "folds": fold_metadata,
            "partition_anchors": PARTITIONS,
            "dimensions": dimensions,
            "alignment_manifest_sha256": sha256(alignment),
            "checkpoint_inventory_sha256": sha256(inventory),
            "sources": sources,
            "output_sha256": hashes,
        }
        (root / "manifest.json").write_text(
            json.dumps(manifest, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )
        root.rename(output)
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("snapshot", "alignment", "inventory", "original-neural-root", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--repo-root", type=Path, default=Path.cwd())
    args = parser.parse_args()
    build_tensor(args.snapshot, args.alignment, args.inventory, args.original_neural_root,
                 args.output, repo_root=args.repo_root)
    print(f"Tensor artifacts: {args.output}")


if __name__ == "__main__":
    main()
