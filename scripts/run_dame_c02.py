"""Evaluate C02 using only verified development artifacts."""

import argparse
import importlib.metadata
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
from paired_session_max_t import max_t_comparisons
from sklearn.metrics import accuracy_score, f1_score, matthews_corrcoef

from ensemble_learning import static_aggregation as sa
from ensemble_learning import temporal_stacking as ts
from ensemble_learning.complementarity import PARTITION, load_oof, scores
from ensemble_learning.dame_linear import make_split
from ensemble_learning.dame_verification import B03_SHA256, temporal_audit
from ensemble_learning.predictive_tensor import (
    CLASSICAL_MODELS,
    SCALES,
    SEEDS,
    check_file,
    read_json,
    require,
    sha256,
)
from ensemble_learning.static_aggregation_report import (
    KEYS,
    METRICS,
    NEURAL,
    append_macros,
    expected_panel,
    write_json,
)
from ensemble_learning.tracking import classification_metrics

BASE = "ab00613e0e0ad9f20dcdca20429a38a419897cd5"
PROTOCOL_COMMIT = "fe948a6"
C01_HASH = "e79c9f94b23f1e4c7c9b5b5096575e461fea010d382088edc5de3bbc9ad5b62e"
C02 = "dame-c02-stacking-bagging"
CLASSICAL = ("gaussian_nb", "decision_tree", "logreg")
ARCHIVED = ("catboost", "lightgbm", "hard_vote", "soft_vote", "static_eight",
            "dame_l", "dame_s_full_raw_structured")
METHODS = (*NEURAL, *CLASSICAL, *ARCHIVED, "stacking", "block_bagging")
METRIC_NAMES = (*METRICS, "ece_10_bins")


def load_sources(a04_root, c01_root, reports):
    a04_manifest = reports / "dame-a04-predictive-tensor/manifest.json"
    partition = a04_root / PARTITION
    require(partition.resolve().name == PARTITION, "Only the corrected OOF partition is allowed")
    anchors, arrays, hashes = load_oof(partition, a04_manifest)
    a04 = read_json(a04_manifest)
    require(tuple(a04["axis_identities"]["model"]) == CLASSICAL_MODELS
            and a04["array_axes"]["P_classical"] == ["anchor", "model", "horizon"],
            "Unexpected A04 classical model axis")
    classical_file = partition / "P_classical.npy"
    hashes[classical_file.name] = a04["output_sha256"][f"{PARTITION}/{classical_file.name}"]
    check_file(classical_file, hashes[classical_file.name])
    classical = np.load(classical_file, allow_pickle=False)
    require(classical.shape == (len(anchors), len(CLASSICAL_MODELS), len(SCALES))
            and classical.dtype == np.float64 and np.isfinite(classical).all()
            and ((0 <= classical) & (classical <= 1)).all(), "Invalid A04 classical probabilities")

    c01_manifest = reports / "dame-c01-static-aggregation/manifest.json"
    check_file(c01_manifest, C01_HASH)
    c01 = read_json(c01_manifest)
    require(all(c01["a04_input_sha256"][key] == hashes[key] for key in c01["a04_input_sha256"]),
            "C01 used different A04 inputs")
    b03_manifest = reports / "dame-b03-linear/manifest.json"
    check_file(b03_manifest, B03_SHA256)
    schedule = c01["splits"]
    audit = temporal_audit(anchors, [schedule, read_json(b03_manifest)["splits"]])
    expected = expected_panel(anchors, arrays["y_true"], schedule)
    source = c01_root / "predictions.parquet"
    digest = c01["private_output_sha256"][source.name]
    check_file(source, digest)
    raw = pd.read_parquet(source, columns=[*KEYS, "method", "p_up", "y_pred"])
    frozen = {}
    for method in (*NEURAL, *ARCHIVED):
        frame = raw.loc[raw.method.eq(method)].reset_index(drop=True)
        assert_aligned(frame, expected)
        frozen[method] = frame
    hashes["c01_predictions.parquet"] = digest
    return anchors, arrays, classical, frozen, schedule, audit, expected, hashes


def assert_aligned(frame, expected):
    pd.testing.assert_frame_equal(frame[KEYS].reset_index(drop=True),
                                  expected[KEYS].reset_index(drop=True), check_exact=True)
    require(np.isfinite(frame.p_up).all() and frame.p_up.between(0, 1).all()
            and frame.y_pred.isin([0, 1]).all(), "Invalid probability or class")


def fit_cell(features, labels, outer, inner, sessions, base, config):
    seed = base["seed"]
    strength, selection, models = ts.choose_regularization(features, labels, inner, seed, config)
    fits = []
    for row, model in zip(selection, models, strict=True):
        split = inner[row["inner_fold"] - 1]
        fits.append(base | row | {"stage": "inner", "selected": row["C"] == strength}
                    | split.metadata | ts.model_parameters(model, split.train))
    fitted = ts.fit_logistic(features[outer.train], labels[outer.train], strength, seed, config)
    fits.append(base | {"stage": "stacking", "C": strength} | outer.metadata
                | ts.model_parameters(fitted, outer.train))

    x_eval = features[outer.evaluate]
    stack = ts.predict(fitted, x_eval)
    dates, blocks = ts.session_blocks(sessions, outer.train)
    members = []
    fold_number = int(base["fold"][-2:])
    horizon_number = SCALES.index(base["horizon"])
    for index in range(config["bootstrap_replicas"]):
        replica_seed = int(np.random.SeedSequence([seed, fold_number, horizon_number, index])
                           .generate_state(1)[0])
        draws, sample = ts.draw_sessions(blocks, replica_seed)
        model = ts.fit_logistic(features[sample], labels[sample], strength, replica_seed, config)
        members.append(ts.predict(model, x_eval))
        fits.append(base | {"stage": "block_bagging", "C": strength, "replica": index,
                            "replica_seed": replica_seed, "sampled_sessions": dates[draws].tolist()}
                    | outer.metadata | ts.model_parameters(model, sample))
    replicas = np.stack(members)
    return stack, replicas.mean(axis=0), replicas.std(axis=0), fits


def prediction_rows(keys, variant, method, p, *, classes=None, source=None, sd=np.nan):
    if classes is None:
        classes = (p >= 0.5).astype("uint8")
    return keys.assign(method=method, variant=variant, source=source or variant,
                       p_up=p, y_pred=classes, replica_sd=sd)


def build_panel(anchors, arrays, classical, frozen, schedule, expected, config):
    pieces, fits = [], []
    sessions = anchors.session_date.to_numpy()
    variants = [("seed_mean", config["primary_seed"], arrays["P_avg"])]
    variants += [(str(seed), seed, arrays["P"][..., index]) for index, seed in enumerate(SEEDS)]
    for variant, seed, tensor in variants:
        for spec in schedule:
            outer = make_split(anchors, spec["train_sessions"], spec["evaluation_sessions"])
            inner = [make_split(anchors, item["train_sessions"], item["evaluation_sessions"])
                     for item in spec["inner"]]
            for h, horizon in enumerate(SCALES):
                fold = spec["fold"]
                features = tensor[:, :, :, h].reshape(len(anchors), len(NEURAL))
                keys = expected.loc[expected.fold.eq(fold) & expected.horizon.eq(horizon)]
                np.testing.assert_array_equal(keys.anchor_index, outer.evaluate)
                evaluation = features[outer.evaluate]
                base = {"variant": variant, "seed": seed, "fold": fold, "horizon": horizon}
                stack, bag, spread, records = fit_cell(
                    features, arrays["y_true"][:, h], outer, inner, sessions, base, config
                )
                fits.extend(records)

                pieces.append(prediction_rows(keys, variant, "stacking", stack))
                pieces.append(prediction_rows(keys, variant, "block_bagging", bag, sd=spread))
                for j, method in enumerate(NEURAL):
                    pieces.append(prediction_rows(keys, variant, method, evaluation[:, j]))
                for method in CLASSICAL:
                    p = classical[outer.evaluate, CLASSICAL_MODELS.index(method), h]
                    pieces.append(prediction_rows(keys, variant, method, p, source="A04_fixed"))
                for method in ARCHIVED:
                    if variant != "seed_mean" and method in ("hard_vote", "soft_vote"):
                        p, classes = (sa.hard_vote(evaluation) if method == "hard_vote"
                                      else (sa.soft_vote(evaluation), None))
                        pieces.append(prediction_rows(keys, variant, method, p, classes=classes))
                    else:
                        frame = frozen[method]
                        frame = frame.loc[frame.fold.eq(fold) & frame.horizon.eq(horizon)]
                        pieces.append(prediction_rows(
                            keys, variant, method, frame.p_up.to_numpy(),
                            classes=frame.y_pred.to_numpy(), source="C01_fixed",
                        ))
    panel = pd.concat(pieces, ignore_index=True)
    for _, frame in panel.groupby(["variant", "method"], sort=False):
        assert_aligned(frame, expected)
    primary_neural = panel.loc[panel.variant.eq("seed_mean") & panel.method.isin(NEURAL)]
    for method, frame in primary_neural.groupby("method"):
        np.testing.assert_array_equal(frame.p_up, frozen[method].p_up)
    require(len(panel) == len(variants) * len(METHODS) * len(expected), "Missing panel cells")
    return panel, fits


def summarize(panel):
    metrics, reliability = [], []
    for period, data in [*panel.groupby("fold"), ("pooled", panel)]:
        for (variant, method, horizon), frame in data.groupby(["variant", "method", "horizon"]):
            y, p, pred = frame.y_true.to_numpy(), frame.p_up.to_numpy(), frame.y_pred.to_numpy()
            base = {"period": period, "variant": variant, "method": method, "horizon": horizon}
            detail = classification_metrics(y, p)
            row = scores(y, p)
            row.update(mcc=matthews_corrcoef(y, pred), accuracy=accuracy_score(y, pred),
                       macro_f1=f1_score(y, pred, labels=[0, 1], average="macro", zero_division=0),
                       ece_10_bins=detail["ece_10_bins"])
            metrics.append(base | {"n": len(frame), **row})
            reliability.extend(base | item for item in detail["reliability_bins"])
    return pd.DataFrame(append_macros(metrics, METRIC_NAMES, ("period", "variant", "method"))), \
        pd.DataFrame(reliability)


def paired_inference(panel, config):
    primary = panel.loc[panel.variant.eq("seed_mean")]
    # The archived bootstrap thresholds p_up; passing the recorded classes
    # preserves C01 hard-vote ties for these classification metrics.
    frames = {
        method: frame.drop(columns="p_up").rename(columns={"horizon": "scale", "y_pred": "p_up"})
        for method, frame in primary.groupby("method")
    }
    data = max_t_comparisons(frames, iterations=config["inference_bootstrap_iterations"],
                             seed=config["inference_seed"])
    return data.loc[data.period.eq("oof_mar_apr")]


def make_figures(metrics, reliability, output):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    primary = metrics.query("period == 'pooled' and variant == 'seed_mean' and horizon == 'macro'")
    primary = primary.sort_values("mcc")
    names = primary.method.str.replace("expert__", "", regex=False).str.replace("_", " ")
    fig, axes = plt.subplots(1, 2, figsize=(11, 8), sharey=True, layout="constrained")
    colors = ["#137970" if name in ("stacking", "block_bagging") else "#567594"
              for name in primary.method]
    for ax, metric, label in zip(axes, ("mcc", "brier"), ("MCC ↑", "Brier ↓"), strict=True):
        ax.scatter(primary[metric], names, c=colors)
        ax.grid(axis="x", alpha=0.25)
        ax.set_xlabel(label)
    fig.suptitle("Desempenho OOF de março–abril · macro de três horizontes")
    fig.savefig(output / "performance.png", dpi=160)
    plt.close(fig)

    subset = reliability.query("period == 'pooled' and variant == 'seed_mean'")
    shown = ("stacking", "block_bagging", "static_eight", "catboost", "dame_s_full_raw_structured")
    labels = ("Stacking", "Block Bagging", "Static C01", "CatBoost", "DAME-S")
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.5), sharey=True, layout="constrained")
    for ax, horizon in zip(axes, SCALES, strict=True):
        ax.plot([0, 1], [0, 1], "--", c="#999999", linewidth=1)
        for method, label in zip(shown, labels, strict=True):
            part = subset.loc[subset.horizon.eq(horizon) & subset.method.eq(method)]
            ax.plot(part.confidence, part.accuracy, marker=".", label=label)
        ax.set(title=horizon, xlabel="Probabilidade média", xlim=(0, 1), ylim=(0, 1))
    axes[0].set_ylabel("Frequência observada")
    axes[-1].legend(frameon=False, fontsize=8)
    fig.suptitle("Calibração OOF · dez intervalos de mesma largura")
    fig.savefig(output / "calibration.png", dpi=160)
    plt.close(fig)


def run(args):
    output = args.report_output
    private = args.private_output
    require(not private.exists() and not output.exists(), "Output already exists")
    spec = args.reports / C02
    config = read_json(spec / "config.json")
    require(config["bootstrap_replicas"] == 100 and config["primary_seed"] in SEEDS,
            "Expected 100 session replicas and an existing seed")
    anchors, arrays, classical, frozen, schedule, audit, expected, hashes = load_sources(
        args.a04_root, args.c01_root, args.reports
    )
    panel, fits = build_panel(anchors, arrays, classical, frozen, schedule, expected, config)
    metrics, reliability = summarize(panel)
    inference = paired_inference(panel, config)
    private.parent.mkdir(parents=True, exist_ok=True)
    output.parent.mkdir(parents=True, exist_ok=True)
    with (tempfile.TemporaryDirectory(dir=private.parent) as private_tmp,
          tempfile.TemporaryDirectory(dir=output.parent) as report_tmp):
        staged = Path(private_tmp) / "artifacts"
        staged.mkdir(mode=0o700)
        panel.to_parquet(staged / "predictions.parquet", index=False)
        pd.testing.assert_frame_equal(pd.read_parquet(staged / "predictions.parquet"),
                                      panel, check_exact=True)
        write_json(staged / "fits.json", fits)
        report = Path(report_tmp) / "artifacts"
        report.mkdir()
        metrics.to_csv(report / "comparison.csv", index=False)
        reliability.to_csv(report / "reliability.csv", index=False)
        inference.to_csv(report / "paired_max_t.csv", index=False)
        outer = [item for item in fits if item["stage"] == "stacking"]
        flattened = [{k: r[k] for k in ("variant", "seed", "fold", "horizon", "C", "n_train", "intercept")}
                     | dict(zip(sa.EXPERTS, r["coefficients"], strict=True)) for r in outer]
        pd.DataFrame(flattened).to_csv(report / "stacking_coefficients.csv", index=False)
        (panel.loc[panel.method.eq("block_bagging")]
         .groupby(["variant", "fold", "horizon"]).replica_sd
         .agg(["mean", "median", "max"]).reset_index()
         .to_csv(report / "replica_variability.csv", index=False))
        make_figures(metrics, reliability, report)
        write_json(report / "manifest.json", {
            "base_commit": BASE, "protocol_commit": PROTOCOL_COMMIT,
            "protocol_sha256": sha256(spec / "PROTOCOL.md"),
            "config_sha256": sha256(spec / "config.json"), "config": config,
            "c01_manifest_sha256": C01_HASH, "a04_sha256": hashes,
            "source_sha256": {"runner": sha256(Path(__file__)), "model": sha256(Path(ts.__file__))},
            "output_sha256": {p.name: sha256(p) for p in sorted(report.iterdir())},
            "private_output_sha256": {p.name: sha256(p) for p in sorted(staged.iterdir())},
            "versions": {name: importlib.metadata.version(name) for name in (
                "numpy", "scipy", "pandas", "scikit-learn", "pyarrow", "matplotlib")},
            "expert_order": sa.EXPERTS, "seeds": SEEDS, "metrics": METRIC_NAMES,
            "evaluation_anchors_per_horizon": int(len(expected) / len(SCALES)),
            "methods": METHODS, "splits": schedule, "temporal_audit": audit,
            "b0_historical_availability": "NOT_EVALUATED", "may_validation_loaded": False,
            "test_june_accessed": False, "legacy_loaded": False, "specialists_retrained": False,
        })
        staged.rename(private)
        report.rename(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("a04-root", "c01-root", "reports", "private-output", "report-output"):
        parser.add_argument("--" + option, type=Path, required=True)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
