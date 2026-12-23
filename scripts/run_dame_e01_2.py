"""Compare static and C03 synthetic aggregators on paired regimes."""

from __future__ import annotations

import argparse
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

from ensemble_learning.eight_expert_gate import fit_gate, fit_projection, predictions
from ensemble_learning.static_aggregation import best_expert, fit_static
from ensemble_learning.synthetic_regimes import (
    SyntheticDesign,
    SyntheticSchedule,
    convex_oracle,
    expected_brier,
    generate_trajectory,
)
from scripts.audit_dame_mission02 import read, sha, write_manifest

PROTOCOL = Path("reports/dame-e01-2/PROTOCOL.md")
C03 = Path("reports/dame-c03-eight-expert-gating/config.json")
SCHEDULE = SyntheticSchedule(development=1500, calibration=401, evaluation=2401)
SCENARIOS = {
    "partial": {},
    "perfect": {"signal_accuracy": 1.0},
    "noise": {"signal_accuracy": 0.5},
    "hidden_iid": {"signal_visible": False},
    "visible_persistent": {"persistence": 0.9},
    "hidden_persistent": {"persistence": 0.9, "signal_visible": False},
    "inversion": {"invert_in_evaluation": True},
    "redundancy": {"shared_noise_fraction": 1.0},
    "complementary": {"interior_biases": (0.06, -0.06, 0.0, 0.0, 0.0, 0.0)},
    "one_expert_bias": {"interior_biases": (0.06, 0.0, 0.0, 0.0, 0.0, 0.0)},
    "wide": {"envelope_radius": 0.22},
    "narrow": {"envelope_radius": 0.10},
}


def features(inputs, view):
    values = np.concatenate([inputs.target[..., None], inputs.auxiliary], axis=-1)
    if view == "RAW_target":
        return inputs.target
    if view == "RAW":
        return values.reshape(len(values), -1)
    mean = values.mean(axis=1)
    dev = values - mean[:, None, :]
    return np.column_stack(
        (
            mean,
            values.std(axis=1),
            values[:, :2].mean(axis=1) - values[:, 2:].mean(axis=1),
            dev.reshape(len(values), -1),
            np.abs(dev).reshape(len(values), -1),
        )
    )


def score(p, weights, observed, truth, reference, static, calibration_brier):
    losses = (p - observed) ** 2
    return dict(
        brier=losses.mean(),
        calibration_brier=calibration_brier,
        delta_vs_simplex=(losses - static).mean(),
        delta_vs_current=(losses - (reference - observed) ** 2).mean(),
        excess_risk_vs_current=(expected_brier(p, truth) - expected_brier(reference, truth)).mean(),
        **(
            {f"weight_{i}": w for i, w in enumerate(weights.mean(axis=0))}
            | {f"weight_sd_{i}": w for i, w in enumerate(weights.std(axis=0))}
            if weights is not None
            else {}
        ),
    )


def one_seed(seed):
    settings = read(C03)
    base = generate_trajectory(SyntheticDesign(), SCHEDULE, seed=seed)
    records, roster = [], []
    dev, cal, ev = (SCHEDULE.origins(s) for s in ("development", "calibration", "evaluation"))
    for name, update in SCENARIOS.items():
        design = replace(SyntheticDesign(), **update)
        trace = generate_trajectory(design, SCHEDULE, seed=seed)
        if design.persistence == 0.5:
            for field in ("eta_full", "outcome", "regime", "center"):
                np.testing.assert_array_equal(
                    getattr(trace.truth, field), getattr(base.truth, field)
                )
        truth = trace.truth
        if any(
            np.any(truth.available_at[idx] >= cut)
            for idx, cut in [
                (dev, SCHEDULE.development),
                (cal, SCHEDULE.development + SCHEDULE.calibration),
            ]
        ):
            raise ValueError("Synthetic label crosses a partition boundary")
        d, c, e = (trace.gate_inputs(s) for s in ("development", "calibration", "evaluation"))
        fit = fit_static(d.target, truth.outcome[dev])
        simplex = fit.weights
        reference = truth.eta_current[ev]
        observed = truth.outcome[ev]
        const = e.target @ simplex
        loss = (const - observed) ** 2
        pred, timing = {}, {}
        selected, _ = best_expert(d.target, truth.outcome[dev])
        for method, w in [
            ("uniform", np.ones(8) / 8),
            ("simplex", simplex),
            ("best_dev", np.eye(8)[selected]),
        ]:
            pred[method] = (e.target @ w, np.broadcast_to(w, e.target.shape), c.target @ w)
        for view in ("P1", "P1_uniform_start", "RAW", "STRUCTURED", "RAW_target"):
            start = time.perf_counter()
            if view.startswith("P1"):
                xdev, xcal, xeval = (np.zeros((len(z.target), 0)) for z in (d, c, e))
            else:
                projection = fit_projection(features(d, view), settings["rank_rtol"])
                xdev, xcal, xeval = (projection.transform(features(z, view)) for z in (d, c, e))
            fitted, info = fit_gate(
                xdev,
                d.target,
                truth.outcome[dev],
                simplex,
                0.001,
                settings,
                uniform=view == "P1_uniform_start",
            )
            probability, weight = predictions(fitted, xeval, e.target)
            calibration, _ = predictions(fitted, xcal, c.target)
            timing[view] = info | {"fit_seconds": time.perf_counter() - start}
            pred[view] = (probability, weight, calibration)
        for method, p in [
            ("current_information", reference),
            (
                "frozen_orientation",
                2 * truth.center[ev] - reference if design.invert_in_evaluation else reference,
            ),
            ("latent_envelope", convex_oracle(e.target, truth.eta_full[ev])),
            ("outcome_oracle", convex_oracle(e.target, observed)),
        ]:
            pred[method] = (p, None, None)
        for method, (p, w, cprob) in pred.items():
            cscore = None if cprob is None else float(np.mean((cprob - truth.outcome[cal]) ** 2))
            records.append(
                {"seed": seed, "scenario": name, "method": method}
                | score(p, w, observed, truth.eta_full[ev], reference, loss, cscore)
                | timing.get(method, {})
            )
        error = e.target - truth.eta_full[ev, None]
        diff = e.target - e.target.mean(axis=1, keepdims=True)
        spectrum = np.linalg.svd(diff, compute_uv=False) ** 2
        roster.append(
            {
                "seed": seed,
                "scenario": name,
                "evaluation_rows": len(ev),
                "mean_disagreement": e.target.std(axis=1).mean(),
                "mean_error_correlation": np.corrcoef(error, rowvar=False)[
                    np.triu_indices(8, 1)
                ].mean(),
                "effective_rank": spectrum.sum() ** 2 / np.square(spectrum).sum(),
                "simplex_vs_uniform_weights_l1": abs(simplex - 0.125).sum(),
                "analytic_gain": design.advantage**2 * (2 * design.signal_accuracy - 1) ** 2
                if design.signal_visible
                else 0.0,
                "paired_target_sha256": __import__("hashlib")
                .sha256(e.target.tobytes())
                .hexdigest(),
                "paired_outcome_sha256": __import__("hashlib")
                .sha256(observed.tobytes())
                .hexdigest(),
            }
        )
    return records, roster


def run(output, jobs, pilot):
    if pilot:
        r, d = one_seed(80999)
        print("Pilot", len(r), len(d))
        return
    output.mkdir(parents=True, exist_ok=True)
    if (output / "manifest.json").exists():
        raise FileExistsError(output)
    signature = {
        "protocol": sha(PROTOCOL),
        "code": sha(Path(__file__)),
        "c03_config": sha(C03),
        "generator": sha(Path("src/ensemble_learning/synthetic_regimes.py")),
        "gate_code": sha(Path("src/ensemble_learning/eight_expert_gate.py")),
        "static_code": sha(Path("src/ensemble_learning/static_aggregation.py")),
        "seeds": list(range(81000, 81024)),
    }
    ident = output / "identity.json"
    if ident.exists() and read(ident) != signature:
        raise ValueError("Partial E01.2 output identity differs")
    if not ident.exists():
        ident.write_text(json.dumps(signature))
    start = time.monotonic()
    pending = [i for i in signature["seeds"] if not (output / f"seed-{i}.json").exists()]
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        for seed, (records, diag) in zip(pending, pool.map(one_seed, pending), strict=True):
            temp = output / f".seed-{seed}.tmp"
            temp.write_text(
                json.dumps({"rows": records, "diagnostics": diag}, default=float, allow_nan=False)
            )
            os.replace(temp, output / f"seed-{seed}.json")
    parts = [read(output / f"seed-{i}.json") for i in signature["seeds"]]
    frame = pd.DataFrame(x for part in parts for x in part["rows"])
    diag = pd.DataFrame(x for part in parts for x in part["diagnostics"])
    for a, b in (
        ("partial", "hidden_iid"),
        ("visible_persistent", "hidden_persistent"),
        ("partial", "perfect"),
        ("partial", "noise"),
        ("partial", "inversion"),
    ):
        key = diag.set_index(["scenario", "seed"])
        for col in ("paired_target_sha256", "paired_outcome_sha256"):
            np.testing.assert_array_equal(key.loc[a, col], key.loc[b, col])
    frame.to_csv(output / "scores-by-seed.csv", index=False)
    diag.to_csv(output / "diversity.csv", index=False)
    frame.groupby(["scenario", "method"], as_index=False).agg(
        brier=("brier", "mean"),
        delta_static=("delta_vs_simplex", "mean"),
        delta_static_sd=("delta_vs_simplex", "std"),
        seeds_better_than_static=("delta_vs_simplex", lambda s: int((s < 0).sum())),
        gap_analytic=("delta_vs_current", "mean"),
        expected_excess=("excess_risk_vs_current", "mean"),
        mean_fit_seconds=("fit_seconds", "mean"),
    ).to_csv(output / "summary.csv", index=False)
    write_manifest(
        output,
        signature
        | {
            "status": "complete",
            "rows": len(frame),
            "jobs": jobs,
            "wall_seconds": time.monotonic() - start,
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--jobs", type=int, choices=(1, 2, 3, 4), default=4)
    parser.add_argument("--pilot", action="store_true")
    args = parser.parse_args()
    run(args.output, args.jobs, args.pilot)
