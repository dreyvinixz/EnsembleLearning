"""Deterministic OOF disagreement features and separate supervised targets."""

from __future__ import annotations

import argparse
import csv
import importlib.metadata
import itertools
import json
import shutil
import tempfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from ensemble_learning.complementarity import PARTITION, advantage, load_oof
from ensemble_learning.feature_contract import F0_SHA256
from ensemble_learning.predictive_tensor import (
    ARCHITECTURES,
    SCALES,
    SEEDS,
    STRATEGIES,
    require,
    sha256,
)

SETS = ("LOCAL_RAW", "FULL_RAW", "LOCAL_STRUCTURED", "FULL_STRUCTURED", "FULL_RAW_STRUCTURED")
CROSS_PAIRS = tuple(itertools.combinations(range(len(SCALES)), 2))


@dataclass(frozen=True)
class Disagreement:
    """Label-free components in canonical A04 axis order."""

    probabilities: np.ndarray
    signed: np.ndarray
    absolute: np.ndarray
    group_probabilities: np.ndarray
    group_signed: np.ndarray
    group_absolute: np.ndarray
    variance: np.ndarray
    contrasts: np.ndarray

    def _raw(self, h):
        scale = SCALES[h]
        return [
            (f"p__{architecture}__{strategy}__{scale}", self.probabilities[:, a, s, h])
            for a, architecture in enumerate(ARCHITECTURES)
            for s, strategy in enumerate(STRATEGIES)
        ]

    def _local_structured(self, h):
        scale = SCALES[h]
        return [
            *((f"d__{arch}__{scale}", self.signed[:, a, h])
              for a, arch in enumerate(ARCHITECTURES)),
            *((f"abs_d__{arch}__{scale}", self.absolute[:, a, h])
              for a, arch in enumerate(ARCHITECTURES)),
            (f"d__group__{scale}", self.group_signed[:, h]),
            (f"abs_d__group__{scale}", self.group_absolute[:, h]),
            *((f"var__{strategy}__{scale}", self.variance[:, s, h])
              for s, strategy in enumerate(STRATEGIES)),
        ]

    def matrix(self, feature_set: str, target: str) -> tuple[tuple[str, ...], np.ndarray]:
        """Return ordered names and a float64 matrix for the designated target horizon."""
        require(feature_set in SETS and target in SCALES, "Unknown feature set or target horizon")
        h = SCALES.index(target)
        if feature_set == "LOCAL_RAW":
            columns = self._raw(h)
        elif feature_set == "LOCAL_STRUCTURED":
            columns = self._local_structured(h)
        elif feature_set == "FULL_RAW":
            columns = [col for t in range(len(SCALES)) for col in self._raw(t)]
        else:
            structured = [col for t in range(len(SCALES)) for col in self._local_structured(t)]
            structured.extend(
                (f"j__{arch}__{SCALES[i]}__minus__{SCALES[j]}", self.contrasts[:, a, i, j])
                for a, arch in enumerate(ARCHITECTURES) for i, j in CROSS_PAIRS
            )
            columns = structured
            if feature_set == "FULL_RAW_STRUCTURED":
                columns = [col for t in range(len(SCALES)) for col in self._raw(t)] + structured
        names, values = zip(*columns, strict=True)
        return names, np.column_stack(values)


def extract_features(probabilities: np.ndarray) -> Disagreement:
    """Accept only probabilities [anchor, architecture, strategy, horizon]."""
    p = np.asarray(probabilities, dtype=np.float64)
    require(p.ndim == 4 and len(p) > 0
            and p.shape[1:] == (len(ARCHITECTURES), len(STRATEGIES), len(SCALES)),
            "Expected nonempty [anchor, architecture, strategy, horizon] probabilities")
    require(np.isfinite(p).all() and ((p >= 0) & (p <= 1)).all(), "Invalid probabilities")
    signed = p[:, :, 0, :] - p[:, :, 1, :]
    group = p.mean(axis=1, dtype=np.float64)
    group_signed = group[:, 0, :] - group[:, 1, :]
    return Disagreement(
        probabilities=p,
        signed=signed,
        absolute=np.abs(signed),
        group_probabilities=group,
        group_signed=group_signed,
        group_absolute=np.abs(group_signed),
        variance=p.var(axis=1, ddof=0, dtype=np.float64),
        contrasts=signed[..., :, None] - signed[..., None, :],
    )


def supervised_targets(group_probabilities: np.ndarray, labels: np.ndarray):
    """Build binary labels, relative Brier loss and squared group disagreement separately."""
    p, y = np.asarray(group_probabilities), np.asarray(labels)
    require(y.shape == (len(p), len(SCALES)) and np.isin(y, [0, 1]).all(),
            "Expected one binary B0 label per anchor and horizon")
    require(p.shape == (len(y), len(STRATEGIES), len(SCALES))
            and np.isfinite(p).all() and ((p >= 0) & (p <= 1)).all(), "Invalid group probabilities")
    d, delta, identity_error = advantage(y, p[:, 0, :], p[:, 1, :])
    return {"y_true": y.astype(np.uint8), "delta": delta, "d_squared": np.square(d)}, identity_error


def matrix_diagnostics(variant, key, names, matrix):
    """Describe all columns and the uncentered numerical rank without selecting features."""
    require(len(set(names)) == matrix.shape[1] and np.isfinite(matrix).all(), "Invalid feature matrix")
    singular = np.linalg.svd(matrix, full_matrices=False, compute_uv=False)
    tolerance = float(singular[0] * max(matrix.shape) * np.finfo(np.float64).eps)
    rank = int(np.count_nonzero(singular > tolerance))
    q05, median, q95 = np.quantile(matrix, [0.05, 0.5, 0.95], axis=0)
    columns = []
    for i, name in enumerate(names):
        vector = matrix[:, i]
        constant = bool(np.ptp(vector) == 0)
        columns.append({
            "variant": variant, "matrix": key, "column": name, "index": i,
            "min": float(vector.min()), "p05": float(q05[i]), "median": float(median[i]),
            "p95": float(q95[i]), "max": float(vector.max()),
            "mean": float(vector.mean()), "std_ddof0": 0.0 if constant else float(vector.std()),
            "fraction_zero": float(np.mean(vector == 0)), "zero_variance": constant,
        })
    return columns, {
        "variant": variant, "matrix": key, "n_rows": len(matrix), "n_columns": len(names),
        "rank": rank, "nullity": len(names) - rank, "svd_tolerance": tolerance,
        "zero_variance_columns": [col["column"] for col in columns if col["zero_variance"]],
    }


def _save_array(root, relative, array, outputs):
    path = root / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    np.save(path, array, allow_pickle=False)
    require(np.array_equal(np.load(path, allow_pickle=False), array),
            f"Saved array failed exact reconstruction: {relative}")
    outputs[str(relative)] = sha256(path)


def _save_variant(root, variant, features, group_schema, outputs, distributions, ranks):
    schemas = {}
    for target, feature_set in itertools.product(SCALES, SETS):
        suffix = f"{feature_set}__{target}" if feature_set.startswith("LOCAL_") else feature_set
        if suffix not in schemas:
            names, matrix = features.matrix(feature_set, target)
            path = Path("features") / variant / f"{suffix}.npy"
            _save_array(root, path, matrix, outputs)
            columns, summary = matrix_diagnostics(variant, suffix, names, matrix)
            distributions.extend(columns)
            ranks.append(summary)
            schemas[suffix] = {"file": str(path), "shape": list(matrix.shape),
                               "dtype": str(matrix.dtype), "columns": names}
    path = Path("groups") / f"{variant}.npy"
    _save_array(root, path, features.group_probabilities, outputs)
    group_schema[variant] = {"file": str(path), "shape": list(features.group_probabilities.shape),
                             "dtype": "float64", "axes": ["anchor", "strategy", "horizon"]}
    return schemas


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def build_artifacts(partition: Path, a04_manifest: Path, output: Path):
    """Build an atomic, private artifact directory and return manifest and aggregate audits."""
    require(not output.exists(), f"Output already exists: {output}")
    anchors, arrays, source_hashes = load_oof(partition, a04_manifest)
    variants = {"seed_mean": arrays["P_avg"]}
    variants.update({f"seed_{seed}": arrays["P"][..., index] for index, seed in enumerate(SEEDS)})
    outputs, schemas, group_schema, target_schema = {}, {}, {}, {}
    distributions, ranks = [], []
    max_identity_error = 0.0
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".disagreement-", dir=output.parent) as temporary:
        root = Path(temporary) / "artifact"
        root.mkdir(mode=0o700)
        anchor_path = root / "anchors.parquet"
        shutil.copyfile(partition / "anchors.parquet", anchor_path)
        outputs[anchor_path.name] = sha256(anchor_path)
        require(outputs[anchor_path.name] == source_hashes[anchor_path.name], "Anchor hash differs")
        pd.testing.assert_frame_equal(pd.read_parquet(anchor_path), anchors)
        labels = arrays["y_true"]
        _save_array(root, Path("targets/y_true.npy"), labels, outputs)
        for variant, probabilities in variants.items():
            features = extract_features(probabilities)
            if variant == "seed_mean":
                require(np.array_equal(features.group_probabilities, arrays["P_group"]),
                        "Extracted group probabilities differ from A04")
            schemas[variant] = _save_variant(
                root, variant, features, group_schema, outputs, distributions, ranks
            )
            targets, error = supervised_targets(features.group_probabilities, labels)
            max_identity_error = max(max_identity_error, error)
            target_schema[variant] = {
                "y_true": {"file": "targets/y_true.npy", "dtype": "uint8",
                           "shape": list(labels.shape), "axes": ["anchor", "horizon"]},
            }
            for name in ("delta", "d_squared"):
                path = Path("targets") / variant / f"{name}.npy"
                _save_array(root, path, targets[name], outputs)
                target_schema[variant][name] = {"file": str(path), "dtype": "float64",
                                                "shape": list(labels.shape),
                                                "axes": ["anchor", "horizon"]}
        manifest = {
            "schema_version": 1,
            "base_commit": "c6819de3a0af1ba12c9dd30f2b106a5b681eb48c",
            "partition": PARTITION,
            "anchor_count": len(anchors),
            "feature_contract": "F0-historical",
            "snapshot_sha256": F0_SHA256,
            "target_contract": "b0_retrospective",
            "target_class_mapping": {"0": "DOWNTREND", "1": "UPTREND"},
            "b0_historical_availability": "NOT_EVALUATED",
            "may_validation_loaded": False,
            "test_june_accessed": False,
            "legacy_loaded": False,
            "a04_manifest_sha256": sha256(a04_manifest),
            "source_sha256": source_hashes,
            "implementation_sha256": sha256(Path(__file__)),
            "axis_identities": {"architecture": ARCHITECTURES, "strategy": STRATEGIES,
                                "horizon": SCALES, "seed": SEEDS},
            "variant_seeds": {"seed_mean": list(SEEDS), **{f"seed_{s}": [s] for s in SEEDS}},
            "anchor_mapping": {"file": "anchors.parquet", "index": "anchor_index",
                               "order": "identical to A04 OOF"},
            "definitions": {
                "d": "p_IL - p_MTL",
                "abs_d": "abs(d)",
                "group_probability": "uniform architecture mean within each strategy and horizon",
                "group_d": "group_p_IL - group_p_MTL",
                "variance": "architecture variance within a strategy and horizon, ddof=0",
                "contrast": "J[a,h,k] = d[a,h] - d[a,k]",
                "exported_contrast_pairs": [[SCALES[i], SCALES[j]] for i, j in CROSS_PAIRS],
                "delta": "(y - group_p_MTL)^2 - (y - group_p_IL)^2",
                "d_squared": "(group_p_IL - group_p_MTL)^2",
            },
            "feature_views": {
                h: {s: f"{s}__{h}" if s.startswith("LOCAL_") else s for s in SETS}
                for h in SCALES
            },
            "features": schemas,
            "group_probabilities": group_schema,
            "targets": target_schema,
            "max_delta_identity_absolute_error": max_identity_error,
            "versions": {name: importlib.metadata.version(name)
                         for name in ("numpy", "pandas", "pyarrow")},
            "private_output_sha256": outputs,
        }
        write_json(root / "manifest.json", manifest)
        root.rename(output)
    return manifest, distributions, ranks


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("partition", "a04-manifest", "output", "report-output"):
        parser.add_argument(f"--{arg}", required=True, type=Path)
    args = parser.parse_args()
    manifest, distributions, ranks = build_artifacts(args.partition, args.a04_manifest, args.output)
    args.report_output.mkdir(parents=True, exist_ok=True)
    path = args.report_output / "feature_distributions.csv"
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(distributions[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(distributions)
    rank_path = args.report_output / "linear_redundancy.json"
    write_json(rank_path, ranks)
    manifest["aggregate_output_sha256"] = {p.name: sha256(p) for p in (path, rank_path)}
    write_json(args.report_output / "manifest.json", manifest)
    print(f"Private feature and target artifacts: {args.output}")


if __name__ == "__main__":
    main()
