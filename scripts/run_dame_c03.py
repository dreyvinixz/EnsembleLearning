"""Run the frozen C03 gate and evaluate it against the exact C02 panel."""

import argparse
import importlib.metadata
import itertools
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
from dame_c03_inference import paired_intervals
from run_dame_c02 import assert_aligned, prediction_rows, summarize

from ensemble_learning import eight_expert_gate as gate
from ensemble_learning import static_aggregation as sa
from ensemble_learning.complementarity import PARTITION, load_oof, pearson
from ensemble_learning.dame_linear import make_split
from ensemble_learning.dame_verification import B03_SHA256, temporal_audit
from ensemble_learning.predictive_tensor import (
    SCALES,
    SEEDS,
    check_file,
    read_json,
    require,
    sha256,
)
from ensemble_learning.static_aggregation_report import KEYS, expected_panel, write_json
from ensemble_learning.structured_disagreement import SETS, extract_features

BASE = "a2c7e5084a9fabeae938f778127ef2319dab9da5"
PROTOCOL_COMMIT = "31722970d782135ffbe3c0c561ae8d8abdf4cc5c"
C02_HASH = "a77b59405dca82641e170a25501522eeec6de792515400175487f3dbdd30e473"
B02_HASH = "808da1941637c17b4bf12c9ba24af29a7ce7b8c720cb60ca1c110d0a4cfc0643"
STAGE = "dame-c03-eight-expert-gating"
C02 = "dame-c02-stacking-bagging"
MATCHED = ("LOCAL_STRUCTURED_MATCHED", "FULL_STRUCTURED_MATCHED")
MODELS = (*SETS, *MATCHED)
CONTROLS = ("catboost", "lightgbm", "expert__gru__mtl", "expert__gru__independent",
            "soft_vote", "static_eight", "stacking", "block_bagging",
            "dame_l", "dame_s_full_raw_structured")
VARIANTS = ("seed_mean", *(str(seed) for seed in SEEDS))
REPRESENTATION_PAIRS = (
    ("LOCAL_STRUCTURED", "LOCAL_RAW"), ("LOCAL_STRUCTURED_MATCHED", "LOCAL_RAW"),
    ("FULL_STRUCTURED", "FULL_RAW"), ("FULL_STRUCTURED_MATCHED", "FULL_RAW"),
    ("FULL_RAW_STRUCTURED", "FULL_RAW"),
)


def oof_partition(root):
    partition = root / PARTITION
    require(partition.resolve().name == PARTITION, "Only the corrected OOF partition is allowed")
    return partition


def load_inputs(args):
    a04 = args.reports / "dame-a04-predictive-tensor/manifest.json"
    b02 = args.reports / "dame-b02-structured-disagreement/manifest.json"
    c02 = args.reports / C02 / "manifest.json"
    b03 = args.reports / "dame-b03-linear/manifest.json"
    c01 = args.reports / "dame-c01-static-aggregation"
    for path, digest in ((b02, B02_HASH), (c02, C02_HASH), (b03, B03_SHA256)):
        check_file(path, digest)
    seeds, prior = read_json(b02), read_json(c02)
    anchors, arrays, hashes = load_oof(oof_partition(args.a04_root), a04)
    require(seeds["source_sha256"] == hashes
            and all(prior["a04_sha256"][name] == value for name, value in hashes.items()),
            "B02 and C02 must use identical A04 inputs")
    schedule = prior["splits"]
    audit = temporal_audit(anchors, [schedule, read_json(b03)["splits"]])
    expected = expected_panel(anchors, arrays["y_true"], schedule)
    controls = load_controls(args.c02_root, prior, expected)
    weights_path = c01 / "expert_weights.csv"
    check_file(weights_path, read_json(c01 / "manifest.json")["output_sha256"][weights_path.name])
    weights = pd.read_csv(weights_path, float_precision="round_trip").sort_values("axis_index")
    hashes.update({"c02_predictions.parquet": prior["private_output_sha256"]["predictions.parquet"],
                   "c01_expert_weights.csv": sha256(weights_path)})
    return anchors, arrays, seeds, controls, schedule, audit, expected, weights, hashes


def load_controls(root, manifest, expected):
    path = root / "predictions.parquet"
    check_file(path, manifest["private_output_sha256"][path.name])
    panel = pd.read_parquet(path, columns=[*KEYS, "method", "variant", "source", "p_up", "y_pred"],
                            filters=[("method", "in", list(CONTROLS))])
    require(len(panel) == len(expected) * len(CONTROLS) * len(VARIANTS), "Incomplete C02 panel")
    require(set(panel.variant) == set(VARIANTS) and set(panel.method) == set(CONTROLS),
            "Unexpected frozen control methods or seed variants")
    for _, frame in panel.groupby(["variant", "method"]):
        assert_aligned(frame, expected)
    return panel


def verified_views(args, b02, tensor, variant):
    extractor = extract_features(tensor)
    name = variant if variant == "seed_mean" else f"seed_{variant}"
    matrices = {}
    for h, representation in itertools.product(SCALES, SETS):
        key = b02["feature_views"][h][representation]
        if key in matrices:
            continue
        schema = b02["features"][name][key]
        file = args.b02_root / schema["file"]
        check_file(file, b02["private_output_sha256"][schema["file"]])
        feature_names, matrix = extractor.matrix(representation, h)
        require(list(feature_names) == schema["columns"], "B02 feature order differs")
        np.testing.assert_array_equal(matrix, np.load(file, allow_pickle=False))
        matrices[key] = matrix
    return matrices


def diagnostic_rows(keys, p, labels, weights, static, base, config):
    mean = weights.mean(axis=0)
    dispersion = np.abs(weights - mean).sum(axis=1)
    entropy = -np.sum(weights * np.log(np.maximum(weights, np.finfo(float).tiny)), axis=1)
    counts = 1 / np.square(weights).sum(axis=1)
    distance = np.abs(weights - static).sum(axis=1)
    dates = keys.session_date.to_numpy()
    sessions = []
    session_means, session_vars = [], []
    for date in np.unique(dates):
        block = weights[dates == date]
        session_means.append(block.mean(axis=0))
        session_vars.append(block.var(axis=0))
        sessions.append(base | {"session_date": date, "n": len(block),
                                "mean_entropy": float(entropy[dates == date].mean()),
                                "mean_static_l1": float(distance[dates == date].mean())}
                        | {name: value for name, value in zip(sa.EXPERTS, block.mean(axis=0), strict=True)})
    realized = (p - labels[:, None]) ** 2
    expert_rows = [base | {
        "expert": name, "mean": mean[i], "sd": weights[:, i].std(),
        "p05": np.quantile(weights[:, i], .05), "p50": np.quantile(weights[:, i], .50),
        "p95": np.quantile(weights[:, i], .95), "historical_static": static[i],
        "between_session_sd": np.asarray(session_means)[:, i].std(),
        "within_session_rms_sd": np.sqrt(np.asarray(session_vars)[:, i].mean()),
        "retrospective_weight_vs_realized_squared_error_r": pearson(weights[:, i], realized[:, i]),
    } for i, name in enumerate(sa.EXPERTS)]
    summary = base | {
        "mean_entropy": float(entropy.mean()), "mean_effective_experts": float(counts.mean()),
        "mean_static_l1": float(distance.mean()), "mean_centered_l1": float(dispersion.mean()),
        "approximately_static": bool(dispersion.mean() < config["approximately_static_mean_l1"]),
    }
    return summary, expert_rows, sessions


def evaluate_view(matrix, experts, labels, splits, statics, dimension, config):
    outer = splits[-1]
    scores = []
    for index, (split, static) in enumerate(zip(splits[:-1], statics[:-1], strict=True), 1):
        transform = gate.fit_projection(matrix[split.train], config["rank_rtol"], dimension)
        train = transform.transform(matrix[split.train])
        valid = transform.transform(matrix[split.evaluate])
        for strength in config["slope_penalties"]:
            fitted, stats = gate.fit_gate(train, experts[split.train], labels[split.train],
                                          static, strength, config)
            p, _ = gate.predictions(fitted, valid, experts[split.evaluate])
            scores.append({"inner_block": index, "lambda": strength, "rank": transform.rank,
                           "dimension": train.shape[1],
                           "n_train": len(train), "n_validation": len(valid),
                           "validation_brier": float(np.mean((p - labels[split.evaluate]) ** 2)),
                           **stats})
    chosen = min(config["slope_penalties"], key=lambda penalty: (
        np.mean([row["validation_brier"] for row in scores if row["lambda"] == penalty]), -penalty
    ))
    for row in scores:
        row["selected"] = bool(row["lambda"] == chosen)

    projection = gate.fit_projection(matrix[outer.train], config["rank_rtol"], dimension)
    train = projection.transform(matrix[outer.train])
    evaluation = projection.transform(matrix[outer.evaluate])
    fit_args = (train, experts[outer.train], labels[outer.train], statics[-1], chosen, config)
    coefficients, primary = gate.fit_gate(*fit_args)
    alternate, alternative = gate.fit_gate(*fit_args, uniform=True)
    p, weights = gate.predictions(coefficients, evaluation, experts[outer.evaluate])
    alt_p, alt_weights = gate.predictions(alternate, evaluation, experts[outer.evaluate])
    df = gate.effective_df(coefficients, train, experts[outer.train],
                           chosen, config["intercept_penalty"])
    record = {
        "selected_lambda": chosen, "n_train": len(train), "n_evaluation": len(evaluation),
        "input_dimension": matrix.shape[1], "rank": projection.rank,
        "dimension": train.shape[1], "free_parameters": int(coefficients.size),
        "effective_df": df, "slope_norm": float(np.linalg.norm(coefficients[1:])),
        "initialization_abs_objective_delta": abs(primary["objective"] - alternative["objective"]),
        "initialization_mean_probability_delta": float(np.abs(p - alt_p).mean()),
        "initialization_max_probability_delta": float(np.abs(p - alt_p).max()),
        "initialization_mean_weight_l1": float(np.abs(weights - alt_weights).sum(axis=1).mean()),
        **{f"primary_{k}": v for k, v in primary.items()},
        **{f"alternate_{k}": v for k, v in alternative.items()},
    }
    checkpoint = {
        "mean": projection.mean.tolist(), "scale": projection.scale.tolist(),
        "projection": projection.components.tolist(), "coefficients": coefficients.tolist(),
        "alternate_coefficients": alternate.tolist(), "static_weights": statics[-1].tolist(),
    }
    return p, weights, scores, record, checkpoint


def evaluate_gates(args, config, anchors, arrays, b02, schedule, expected, frozen_weights):
    tensors = [arrays["P_avg"], *(arrays["P"][..., i] for i in range(len(SEEDS)))]
    predictions, summaries, expert_rows, session_rows = [], [], [], []
    choices, fits, checkpoints = [], [], []
    for variant, tensor in zip(VARIANTS, tensors, strict=True):
        matrices = verified_views(args, b02, tensor, variant)
        for spec in schedule:
            fold = spec["fold"]
            agenda = [*spec["inner"], spec]
            splits = [make_split(anchors, item["train_sessions"], item["evaluation_sessions"])
                      for item in agenda]
            outer = splits[-1]
            for h, horizon in enumerate(SCALES):
                keys = expected.loc[expected.fold.eq(fold) & expected.horizon.eq(horizon)]
                np.testing.assert_array_equal(keys.anchor_index, outer.evaluate)
                p = tensor[:, :, :, h].reshape(len(anchors), len(sa.EXPERTS))
                y = arrays["y_true"][:, h]
                statics = [sa.fit_static(p[s.train], y[s.train]).weights for s in splits]
                if variant == "seed_mean":
                    weights = frozen_weights.loc[frozen_weights.period.eq(fold)
                                                 & frozen_weights.horizon.eq(horizon)]
                    require(tuple(weights.expert) == sa.EXPERTS, "Wrong C01 expert order")
                    np.testing.assert_allclose(statics[-1], weights.static_weight, atol=2e-10, rtol=0)
                for method in MODELS:
                    representation = method.removesuffix("_MATCHED")
                    matrix = matrices[b02["feature_views"][horizon][representation]]
                    dimension = config["matched_dimensions"][representation] if method in MATCHED else None
                    score, w, rows, fit, model = evaluate_view(
                        matrix, p, y, splits, statics, dimension, config
                    )
                    base = {"variant": variant, "fold": fold, "horizon": horizon, "method": method}
                    predictions.append(prediction_rows(keys, variant, method, score).drop(
                        columns="replica_sd"
                    ).assign(**dict(zip(sa.EXPERTS, w.T, strict=True))))
                    info, by_expert, by_session = diagnostic_rows(
                        keys, p[outer.evaluate], y[outer.evaluate], w, statics[-1], base, config
                    )
                    summaries.append(info)
                    expert_rows.extend(by_expert)
                    session_rows.extend(by_session)
                    choices.extend(base | item for item in rows)
                    fits.append(base | fit)
                    checkpoints.append(base | model)
                print(f"{variant} {fold} {horizon} complete", flush=True)
    tables = {
        "weight_summary.csv": pd.DataFrame(summaries), "expert_weights.csv": pd.DataFrame(expert_rows),
        "session_weights.csv": pd.DataFrame(session_rows), "selection.csv": pd.DataFrame(choices),
        "fits.csv": pd.DataFrame(fits),
    }
    panel = pd.concat(predictions, ignore_index=True)
    for _, part in panel.groupby(["variant", "method"]):
        assert_aligned(part, expected)
    return panel, tables, checkpoints


def verify_controls(metrics, args):
    manifest = read_json(args.reports / C02 / "manifest.json")
    file = args.reports / C02 / "comparison.csv"
    check_file(file, manifest["output_sha256"][file.name])
    frozen = pd.read_csv(file, float_precision="round_trip")
    index = ["variant", "period", "horizon", "method"]
    prior = frozen.loc[frozen.method.isin(CONTROLS)].set_index(index).sort_index()
    current = metrics.loc[metrics.method.isin(CONTROLS)].set_index(index).sort_index()
    pd.testing.assert_frame_equal(current[prior.columns], prior, check_exact=True, check_dtype=False)


def figures(metrics, reliability, experts, output):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    primary = metrics.query("period == 'pooled' and variant == 'seed_mean' and horizon == 'macro'")
    primary = primary.sort_values("mcc")
    labels = (primary.method.str.replace("expert__", "", regex=False)
              .str.replace("dame_s_full_raw_structured", "DAME-S", regex=False)
              .str.replace("_", " "))
    colors = ["#137970" if m in MODELS else "#52617a" for m in primary.method]
    fig, axes = plt.subplots(1, 2, figsize=(11, 7), sharey=True, layout="constrained")
    for ax, name, xlabel in zip(axes, ("mcc", "brier"), ("MCC ↑", "Brier ↓"), strict=True):
        ax.scatter(primary[name], labels, c=colors)
        ax.grid(axis="x", alpha=0.25)
        ax.set_xlabel(xlabel)
    fig.suptitle("C03 · Desempenho macro OOF, março–abril")
    fig.savefig(output / "performance.png", dpi=145)
    plt.close(fig)

    subset = reliability.query("period == 'pooled' and variant == 'seed_mean'")
    shown = ("FULL_RAW", "FULL_STRUCTURED_MATCHED", "FULL_RAW_STRUCTURED", "static_eight")
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.5), sharey=True, layout="constrained")
    for ax, h in zip(axes, SCALES, strict=True):
        ax.plot([0, 1], [0, 1], "--", color="#919191", linewidth=1)
        for method in shown:
            part = subset.loc[subset.horizon.eq(h) & subset.method.eq(method)]
            ax.plot(part.confidence, part.accuracy, marker=".", label=method.replace("_", " "))
        ax.set(title=h, xlabel="Probabilidade média", xlim=(0, 1), ylim=(0, 1))
    axes[0].set_ylabel("Frequência observada")
    axes[-1].legend(frameon=False, fontsize=7)
    fig.suptitle("C03 · Calibração OOF em dez intervalos")
    fig.savefig(output / "calibration.png", dpi=145)
    plt.close(fig)

    fig, axes = plt.subplots(2, 3, figsize=(12, 7), sharey=True, layout="constrained")
    fig.suptitle("C03 · Peso médio por especialista e representação")
    for ax, (fold, horizon) in zip(axes.flat, itertools.product(("fold02", "fold03"), SCALES),
                                    strict=True):
        subset = experts.query("variant == 'seed_mean' and fold == @fold and horizon == @horizon")
        values = subset.pivot(index="method", columns="expert", values="mean")
        weights = values.loc[list(MODELS), list(sa.EXPERTS)]
        image = ax.imshow(weights, aspect="auto", vmin=0, vmax=1, cmap="Blues")
        month = "Março" if fold == "fold02" else "Abril"
        ax.set(title=f"{month} · {horizon}", yticks=range(len(MODELS)), yticklabels=MODELS,
               xticks=range(len(sa.EXPERTS)), xticklabels=[
                   k.replace("__", " ").replace("independent", "IL") for k in sa.EXPERTS
               ])
        ax.tick_params(axis="x", labelrotation=65)
    fig.colorbar(image, ax=axes, shrink=.86, label="Peso médio")
    fig.savefig(output / "weights.png", dpi=145)
    plt.close(fig)


def run(args):
    private, output = args.private_output, args.report_output
    require(not private.exists() and not output.exists(), "Output already exists")
    settings = args.reports / STAGE
    config = read_json(settings / "config.json")
    anchors, arrays, b02, controls, schedule, audit, expected, static, hashes = load_inputs(args)
    p, tables, checkpoints = evaluate_gates(
        args, config, anchors, arrays, b02, schedule, expected, static
    )
    panel = pd.concat([controls, p[controls.columns]], ignore_index=True)
    metrics, reliability = summarize(panel)
    verify_controls(metrics, args)
    pairs = (*itertools.product(MODELS, CONTROLS), *REPRESENTATION_PAIRS)
    inference = paired_intervals(panel, pairs, config)
    tables.update({"comparison.csv": metrics, "paired_intervals.csv": inference,
                   "reliability.csv": reliability})
    private.parent.mkdir(parents=True, exist_ok=True)
    output.parent.mkdir(parents=True, exist_ok=True)
    with (tempfile.TemporaryDirectory(dir=private.parent) as private_tmp,
          tempfile.TemporaryDirectory(dir=output.parent) as public_tmp):
        staged = Path(private_tmp) / "artifacts"
        staged.mkdir(mode=0o700)
        p.to_parquet(staged / "predictions.parquet", index=False)
        pd.testing.assert_frame_equal(pd.read_parquet(staged / "predictions.parquet"), p,
                                      check_exact=True)
        write_json(staged / "fits.json", checkpoints)
        report = Path(public_tmp) / "artifacts"
        report.mkdir()
        for name, table in tables.items():
            table.to_csv(report / name, index=False)
        figures(metrics, reliability, tables["expert_weights.csv"], report)
        write_json(report / "manifest.json", {
            "base_commit": BASE, "protocol_commit": PROTOCOL_COMMIT,
            "config_sha256": sha256(settings / "config.json"),
            "protocol_sha256": sha256(settings / "PROTOCOL.md"),
            "source_sha256": {file.name: sha256(file) for file in (
                Path(__file__), Path(gate.__file__), Path(__file__).with_name("dame_c03_inference.py")
            )},
            "config": config, "optimizer_preconditioner_floor": gate.PRECONDITIONER_FLOOR,
            "input_sha256": hashes, "b02_manifest_sha256": B02_HASH,
            "c02_manifest_sha256": C02_HASH,
            "b02_feature_sha256": {key: value for key, value in b02["private_output_sha256"].items()
                                   if key.startswith("features/")},
            "controls_recomputed_metrics_match_exactly": True,
            "variants": VARIANTS, "expert_order": sa.EXPERTS, "gates": MODELS, "controls": CONTROLS,
            "evaluation_anchors_per_horizon": len(expected) // len(SCALES),
            "splits": schedule, "temporal_audit": audit, "inference_pairs": pairs,
            "versions": {package: importlib.metadata.version(package) for package in (
                "numpy", "scipy", "pandas", "scikit-learn", "pyarrow", "matplotlib")},
            "private_output_sha256": {file.name: sha256(file) for file in sorted(staged.iterdir())},
            "output_sha256": {file.name: sha256(file) for file in sorted(report.iterdir())},
            "b0_historical_availability": "NOT_EVALUATED", "may_validation_loaded": False,
            "test_june_accessed": False, "legacy_loaded": False, "specialists_retrained": False,
        })
        staged.rename(private)
        report.rename(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("a04-root", "b02-root", "c02-root", "reports", "private-output", "report-output"):
        parser.add_argument("--" + option, type=Path, required=True)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
