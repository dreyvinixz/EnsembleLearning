"""Plan power for directional asymmetry while preserving the MTL confirmation gate."""

from __future__ import annotations

import argparse
import itertools
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import lfilter
from scipy.stats import norm

from scripts.audit_dame_mission02 import read, require, sha, verify_files, write_manifest

DESIGN = Path("experiments/dame-mission03.json")
PROTO = Path("reports/dame-mission03/PROTOCOL.md")
TRANSFORM = np.vstack([np.ones(3) / 3, np.eye(3)])


def effective_size(n, rho):
    lags = np.arange(1, n)
    return n / (1 + np.sum(2 * (1 - lags / n) * rho**lags))


def hac(draws, lag):
    n = draws.shape[1]
    z = draws - draws.mean(axis=1, keepdims=True)
    value = np.einsum("rnc,rnc->rc", z, z)
    for k in range(1, lag + 1):
        value += 2 * (1 - k / (lag + 1)) * np.einsum("rnc,rnc->rc", z[:, :-k], z[:, k:])
    return np.maximum(value / n**2, 1e-16)


def simulated(n, rho, cross, sd, reps, seed):
    rng = np.random.default_rng(seed)
    covariance = sd**2 * ((1 - cross) * np.eye(3) + cross * np.ones((3, 3)))
    chol = np.linalg.cholesky(covariance)
    points, estimates = {}, {}
    for at in range(0, reps, 128):
        size = min(128, reps - at)
        z = rng.standard_normal((size, n + 120, 3)) @ chol.T
        series = lfilter([np.sqrt(1 - rho**2)], [1, -rho], z, axis=1)[:, 120:] @ TRANSFORM.T
        points[at] = series.mean(axis=1)
        estimates[at] = hac(series, max(1, int(n ** (1 / 3))))
    true = np.diag(TRANSFORM @ covariance @ TRANSFORM.T) / effective_size(n, rho)
    return np.concatenate(list(points.values())), np.concatenate(list(estimates.values())), true


def evaluate(point, se, theta, meta, alpha):
    truth = TRANSFORM @ theta
    q = np.array([norm.ppf(1 - alpha / 2), *([norm.ppf(1 - alpha / 6)] * 3)])
    width = se * q
    center = point + truth
    contained = (point >= -width) & (point <= width)
    reject = np.abs(center) > width
    positive = center > width
    negative = center < -width
    primary = contained[:, 0].mean()
    family = contained[:, 1:].all(axis=1).mean()
    null = truth[1:] == 0
    return meta | {
        "global_effect": truth[0],
        "global_coverage": primary,
        "family_coverage": family,
        "global_reject": reject[:, 0].mean(),
        "global_directional_power": (
            positive[:, 0].mean() if truth[0] >= 0 else negative[:, 0].mean()
        ),
        "pair_family_null_fwer": reject[:, 1:][:, null].any(axis=1).mean()
        if null.any()
        else np.nan,
        "pair_any_reject": reject[:, 1:].any(axis=1).mean(),
        "pair_all_positive": positive[:, 1:].all(axis=1).mean(),
        "pair1_coverage": contained[:, 1].mean(),
        "pair2_coverage": contained[:, 2].mean(),
        "pair3_coverage": contained[:, 3].mean(),
        "global_width": 2 * width[:, 0].mean(),
        "pair_width": 2 * width[:, 1:].mean(),
        "coverage_mcse": np.sqrt(family * (1 - family) / len(point)),
        "global_reject_mcse": np.sqrt(reject[:, 0].mean() * (1 - reject[:, 0].mean()) / len(point)),
    }


def archived_effects():
    audit = Path("results/dame-mission02-audit-v1")
    checked = read(audit / "manifest.json")
    require(
        sha(audit / "manifest.json") == sha(Path("reports/dame-mission02/audit-manifest.json")),
        "Evidence must match the archived audit manifest",
    )
    verify_files(audit, checked["files"])
    v = pd.read_csv(audit / "estimands.csv")
    v = v[v.contrast.str.startswith("asym_")].copy()
    # Old asymmetry = ΔBrier(target short) − ΔBrier(target long),
    # which equals G(short→long) − G(long→short).
    v = v.rename(columns={"equal_day": "A"})
    summary = (
        v.groupby(["period", "contrast"])
        .A.agg(mean="mean", sd="std", positive=lambda x: int((x > 0).sum()))
        .reset_index()
    )
    glob = (
        v.groupby(["period", "seed"])
        .A.mean()
        .groupby("period")
        .agg(mean="mean", sd="std", positive=lambda x: int((x > 0).sum()))
        .reset_index()
    )
    return pd.concat([summary, glob.assign(contrast="global_equal_pairs")], ignore_index=True)


def run(output):
    begun = time.monotonic()
    d = read(DESIGN)["e013"]
    records = []
    for i, (n, rho, cross, sd) in enumerate(
        itertools.product(d["sample_sizes"], d["rho"], d["rho_cross"], d["sd"])
    ):
        ss = np.random.SeedSequence([d["seed"], i]).spawn(3)
        point, observed, true = simulated(n, rho, cross, sd, d["reps"], ss[0])
        rng = np.random.default_rng(ss[1])
        seedcov = d["seed_sd"] ** 2 * (0.5 * np.eye(3) + 0.5 * np.ones((3, 3)))
        seeds = (
            rng.standard_normal((d["reps"], max(d["seed_counts"]), 3))
            @ np.linalg.cholesky(seedcov).T
            @ TRANSFORM.T
        )
        for count in [0, *d["seed_counts"]]:
            if count:
                p = point + seeds[:, :count].mean(axis=1)
                s = seeds[:, :count].var(axis=1, ddof=1) / count
                v = true + np.diag(TRANSFORM @ seedcov @ TRANSFORM.T) / count
            else:
                p, s, v = point, 0, true
            for m, vv in [("oracle", np.broadcast_to(v, p.shape)), ("hac", observed + s)]:
                for g in d["effects"]:
                    for pattern in ["uniform"] if g == 0 else ["uniform", "opposite"]:
                        theta = np.full(3, g) if pattern == "uniform" else np.array([g, -g, 0.0])
                        meta = {
                            "days": n,
                            "effective_days": effective_size(n, rho),
                            "rho": rho,
                            "rho_cross": cross,
                            "sd": sd,
                            "seed_count_marginal": count,
                            "method": m,
                            "pattern": pattern,
                            "component_effect": g,
                            "replicates": d["reps"],
                        }
                        records.append(evaluate(p, np.sqrt(vv), theta, meta, d["alpha"]))
    frame = pd.DataFrame(records)
    output.mkdir(parents=True)
    frame.to_csv(output / "power.csv", index=False)
    archived_effects().to_csv(output / "archived-asymmetry.csv", index=False)
    write_manifest(
        output,
        {
            "status": "complete",
            "design": sha(DESIGN),
            "source": sha(Path(__file__)),
            "protocol": sha(PROTO),
            "rows": len(frame),
            "gate": "REQUIRES_HUMAN_REVIEW",
            "wall_seconds": time.monotonic() - begun,
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    run(args.output)
