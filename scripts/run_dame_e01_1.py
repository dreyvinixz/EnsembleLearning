"""Independently calibrate simultaneous intervals on synthetic loss differences."""

from __future__ import annotations

import argparse
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import lfilter
from scipy.stats import norm

from scripts.audit_dame_mission02 import read, sha, write_manifest

PROTOCOL = Path("experiments/dame-e01-1.json")
DIRECTIONS = np.eye(9)[[0, 1, 4]] - np.eye(9)[[3, 6, 7]]
MARGIN_EFFECTS = (0.0, -0.001, 0.001, -0.002, 0.002)


def setup(scenario):
    sizes = scenario["sizes"]
    design = scenario.get("design", "A")
    dim = 9 if design == "A" else 2
    rho = np.broadcast_to(float(scenario["rho"]), (len(sizes), dim)).copy()
    sigma = np.full_like(rho, 0.005)
    if scenario.get("heterogeneous"):
        if design == "A":
            rho[:] = np.repeat([0.12, 0.3, 0.65], 3)
            sigma[:] = np.repeat([0.003, 0.005, 0.009], 3)
            sigma *= np.linspace(0.75, 1.25, len(sizes))[:, None]
        else:
            rho[0:3], rho[3:6] = 0.2, 0.6
            sigma[0:3], sigma[3:6] = 0.003, 0.008
    correlation = np.full((dim, dim), scenario["corr"])
    if scenario.get("shared_il"):
        groups = np.repeat(np.arange(3), 3)
        correlation += scenario["shared_il"] * (groups[:, None] == groups)
    np.fill_diagonal(correlation, 1)
    if design == "A":
        weights = np.asarray(sizes) / sum(sizes)
    else:
        groups = np.array(sizes).reshape(2, 3)
        weights = (0.5 * groups / groups.sum(axis=1, keepdims=True)).ravel()
    return sizes, rho, sigma, correlation, weights


def scale_profile(n, stress):
    return np.linspace(0.5, 1.5, n) if stress else np.ones(n)


def truth_variance(scenario, parameters):
    sizes, rho, sigma, corr, weights = parameters
    variance = np.zeros_like(corr)
    independent_variance = np.zeros_like(corr)
    for j, n in enumerate(sizes):
        p = rho[j]
        loading = sigma[j] * np.sqrt(1 - p**2)
        covariance = corr * np.outer(loading, loading) / (1 - np.outer(p, p))
        scale = scale_profile(n, scenario.get("stress"))
        lag_weight = np.correlate(scale, scale, "full")[n - 1 :]
        lag = (p[:, None] ** np.arange(1, n)) @ lag_weight[1:]
        constant = (weights[j] / n) ** 2 * covariance
        variance += constant * (lag_weight[0] + lag[:, None] + lag[None, :])
        independent_variance += constant * lag_weight[0]
    variance += scenario.get("window_sd", 0) ** 2 / 2 * corr
    seed_variance = scenario.get("seed_sd", 0) ** 2 / 10 * corr
    return variance + seed_variance, independent_variance


def generate(scenario, parameters, rng):
    sizes, rho, sigma, corr, _ = parameters
    dim = len(corr)
    factor = np.linalg.cholesky(corr)
    coupling = scenario.get("window_sd", 0) * rng.standard_normal((2, dim)) @ factor.T
    seeds = scenario.get("seed_sd", 0) * rng.standard_normal((10, dim)) @ factor.T
    blocks = []
    for j, n in enumerate(sizes):
        raw = rng.uniform(-np.sqrt(3), np.sqrt(3), (n + 160, dim))
        if scenario.get("stress"):
            raw = (rng.beta(2, 5, raw.shape) - 2 / 7) / np.sqrt(10 / 392)
        innovation = (raw @ factor.T) * sigma[j] * np.sqrt(1 - rho[j] ** 2)
        data = np.column_stack(
            [lfilter([1], [1, -rho[j, k]], innovation[:, k])[160:] for k in range(dim)]
        )
        data *= scale_profile(n, scenario.get("stress"))[:, None]
        if scenario.get("offset"):
            data += [0.00075, -0.00075][j // 3] + [-0.0005, 0, 0.0005][j % 3]
        blocks.append(data + seeds.mean(axis=0) + coupling[j // 3 if dim == 2 else 0])
    if max(np.abs(x).max() for x in blocks) >= 0.99:
        raise ValueError("Synthetic losses outside the declared bounds")
    return blocks, seeds


def indices(n, length, draws, rng, kind):
    if kind == "stationary":
        starts = rng.integers(n, size=(draws, n))
        restart = rng.random((draws, n)) < 1 / length
        restart[:, 0] = True
        positions = np.arange(n)
        recent = np.maximum.accumulate(np.where(restart, positions, 0), axis=1)
        return (np.take_along_axis(starts, recent, axis=1) + positions - recent) % n
    k = (n + length - 1) // length
    bound = n if kind == "circular" else n - length + 1
    start = rng.integers(bound, size=(draws, k))
    return ((start[..., None] + np.arange(length)) % n).reshape(draws, -1)[:, :n]


def hac_variance(x, lag=5):
    n = x.shape[-2]
    lag = min(lag, n - 1)
    z = x - x.mean(axis=-2, keepdims=True)
    iid = np.sum(z * z, axis=-2)
    v = iid.copy()
    for k in range(1, lag + 1):
        v += 2 * (1 - k / (lag + 1)) * np.sum(z[..., k:, :] * z[..., :-k, :], axis=-2)
    return np.maximum(v, 0.01 * iid) / n**2


def compute_widths(blocks, seeds, true_se, weights, draws, rng, design):
    """Return marginal and simultaneous half-widths plus unadjusted scale."""
    k = blocks[0].shape[-1]
    point = sum(w * x.mean(axis=0) for w, x in zip(weights, blocks, strict=True))
    hv = sum(w * w * hac_variance(x) for w, x in zip(weights, blocks, strict=True))
    seed_v = seeds.var(axis=0, ddof=1) / len(seeds)
    seed_draw = seeds[rng.integers(len(seeds), size=(draws, len(seeds)))].mean(axis=1)
    seed_draw -= seed_draw.mean(axis=0)
    output = {}
    normal_joint = norm.ppf(1 - 0.025 / k)
    for name, se, q in [
        ("HAC", np.sqrt(hv), normal_joint),
        ("HAC_seed", np.sqrt(hv + seed_v), normal_joint),
        ("HAC_unadjusted", np.sqrt(hv), norm.ppf(0.975)),
        ("oracle_variance", true_se, normal_joint),
    ]:
        output[name] = (se * norm.ppf(0.975), se * q, se, 0.0)
    for kind, length in (
        ("moving", 3),
        ("moving", 5),
        ("moving", 10),
        ("moving", 20),
        ("circular", 5),
        ("stationary", 5),
        ("subsample", 0),
    ):
        if length == 20 and design == "A":
            continue
        mean_draw = np.zeros((draws, k))
        var_draw = np.zeros_like(mean_draw)
        for w, x in zip(weights, blocks, strict=True):
            n = len(x)
            if kind == "subsample":
                b = int(np.sqrt(n))
                start = rng.integers(n - b + 1, size=draws)
                y = x[start[:, None] + np.arange(b)]
                mean_draw += w * np.sqrt(b / n) * (y.mean(axis=1) - x.mean(axis=0))
            else:
                y = x[indices(n, length, draws, rng, kind)]
                mean_draw += w * y.mean(axis=1)
                if kind == "circular":
                    var_draw += w * w * hac_variance(y)
        centered = mean_draw - mean_draw.mean(axis=0)
        for name, sample, student in [
            (f"{kind}{length}", centered, False),
            *(
                [("CBB_student", centered, True), ("CBB_seed", centered + seed_draw, False)]
                if kind == "circular"
                else []
            ),
        ]:
            se = np.sqrt(hv) if student else sample.std(axis=0, ddof=1)
            denom = np.sqrt(var_draw) if student else se
            z = np.abs(sample / np.maximum(denom, 1e-15))
            peak = z.max(axis=1)
            q = np.quantile(peak, 0.95)
            inner = abs(float(q - np.quantile(peak[: draws // 2], 0.95)))
            output[name] = (se * np.quantile(z, 0.95, axis=0), se * q, se, inner)
        if kind == "moving" and design == "B":
            tail = np.quantile(mean_draw - point, [0.025 / k, 1 - 0.025 / k], axis=0)
            marginal = np.quantile(mean_draw - point, [0.025, 0.975], axis=0)
            # Signed left/right widths for E00's basic interval.
            output[f"E00_basic{length}"] = (
                marginal[::-1] * [[1], [-1]],
                tail[::-1] * [[1], [-1]],
                centered.std(axis=0, ddof=1),
                0.0,
            )
    return point, output


def wilson(rate, n, side):
    z = norm.ppf(0.975)
    return (
        rate + z * z / (2 * n) + side * z * np.sqrt(rate * (1 - rate) / n + z * z / (4 * n * n))
    ) / (1 + z * z / n)


def simulate(argument):
    index, scenario, stage, cfg, multiplier = argument
    param = setup(scenario)
    v, iid = truth_variance(scenario, param)
    design = scenario.get("design", "A")
    maps = {"primary": np.eye(len(v))}
    if design == "A":
        maps["asymmetry"] = DIRECTIONS
    by_method = {}
    start = time.perf_counter()
    cost = {family: 0.0 for family in maps}
    n = stage["replications"]
    for rep in range(n):
        r1, r2 = np.random.SeedSequence([stage["seed"], index, rep]).spawn(2)
        blocks, seeds = generate(scenario, param, np.random.default_rng(r1))
        for family, transform in maps.items():
            begin = time.perf_counter()
            true_se = np.sqrt(np.diag(transform @ v @ transform.T))
            rng = np.random.default_rng(r2)
            point, widths = compute_widths(
                [x @ transform.T for x in blocks],
                seeds @ transform.T,
                true_se,
                param[-1],
                stage["draws"],
                rng,
                design,
            )
            cost[family] += time.perf_counter() - begin
            alt = transform @ cfg["alternative"] if design == "A" else np.array([-0.003, 0.0])
            for method, (marg, joint, se, inner) in widths.items():
                key = (family, method)
                by_method.setdefault(key, []).append((point, marg, joint, se, inner, alt))
    results, calibration = [], {}
    for (family, method), data in by_method.items():
        transform = maps[family]
        point, marg, joint, se, inner, alt = (
            np.asarray(items) for items in zip(*data, strict=True)
        )
        fkey = f"{design}/{family}/{method}"
        marginal_lo, marginal_hi = (marg[:, 0], marg[:, 1]) if marg.ndim == 3 else (marg, marg)
        joint_lo, joint_hi = (joint[:, 0], joint[:, 1]) if joint.ndim == 3 else (joint, joint)
        required = np.where(
            point >= 0, point / np.maximum(joint_lo, 1e-15), -point / np.maximum(joint_hi, 1e-15)
        ).max(axis=1)
        if not method.startswith(("oracle", "HAC_un", "E00")):
            calibration[fkey] = float(np.quantile(required, cfg["calibration_quantile"]))
        variants = {"raw": 1.0}
        if fkey in multiplier:
            variants["calibrated"] = multiplier[fkey]
        for variant, factor in variants.items():
            left, right = joint_lo * factor, joint_hi * factor
            hit = (point >= -right) & (point <= left)
            mhit = (point >= -marginal_hi * factor) & (point <= marginal_lo * factor)
            fail = (point + alt > left) | (point + alt < -right)
            mixed = fail[:, alt[0] == 0].any(axis=1).mean()
            coverage = hit.all(axis=1).mean()
            min_marginal = mhit.mean(axis=0).min()
            row = {
                "design": design,
                "scenario": scenario["id"],
                "family": family,
                "method": method,
                "variant": variant,
                "factor": factor,
                "repetitions": n,
                "draws": stage["draws"],
                "joint": coverage,
                "joint_lower": wilson(coverage, n, -1),
                "type_i_global": 1 - coverage,
                "type_i_mixed": mixed,
                "mixed_upper": wilson(mixed, n, 1),
                "joint_mcse": np.sqrt(coverage * (1 - coverage) / n),
                "marginal": mhit.mean(),
                "marginal_min": min_marginal,
                "marginal_lower": wilson(min_marginal, n, -1),
                "sign_power": fail[:, alt[0] != 0].mean(),
                "width": (left + right).mean(),
                "inner_critical_difference": inner.mean(),
                "bias_max": np.abs(point.mean(0)).max(),
                "estimator_sd_mean": point.std(0, ddof=1).mean(),
                "estimated_se_mean": se.mean(),
                "true_se_mean": np.sqrt(np.diag(transform @ v @ transform.T)).mean(),
                "time_ess_min": (
                    sum(param[0])
                    * np.diag(transform @ iid @ transform.T)
                    / np.diag(transform @ v @ transform.T)
                ).min(),
                "family_compute_seconds": cost[family],
            }
            for effect in MARGIN_EFFECTS:
                lo, hi = point + effect - left, point + effect + right
                margin = cfg["margin"]
                sup = (hi < -margin).all(axis=1)
                det = (lo > margin).all(axis=1)
                eq = ((lo > -margin) & (hi < margin)).all(axis=1)
                for label, indicator in [
                    ("superiority", sup),
                    ("deterioration", det),
                    ("equivalence", eq),
                    ("inconclusive", ~(sup | det | eq)),
                ]:
                    row[f"{label}@{effect:g}"] = indicator.mean()
                if abs(effect) == margin:
                    row[f"boundary_upper@{effect:g}"] = wilson((sup | det | eq).mean(), n, 1)
            results.append(row)
    return {"rows": results, "calibration": calibration, "seconds": time.perf_counter() - start}


def gate(frame, cfg):
    results = []
    for (design, method, variant), rows in frame.groupby(["design", "method", "variant"]):
        eligible = not method.startswith(("oracle", "HAC_un"))
        main = rows[~rows.scenario.isin(["seed_variance", "unseen_shift"])]
        ref = main[main.scenario.eq("iid59" if design == "A" else "d02_iid")]
        g = cfg["gate"]
        coverage = main.joint_lower.min() >= g["joint_lower"]
        marginal = main.marginal_lower.min() >= g["marginal_lower"]
        errors = main.mixed_upper.max() <= g["mixed_fwer_upper"]
        width = ref.width.max() <= g["reference_width"]
        if design == "A":
            power = ref.sign_power.min() >= g["reference_power"]
        else:
            power = ref[["superiority@-0.002", "equivalence@0"]].min().min() >= g["reference_power"]
            errors &= (
                main[["boundary_upper@-0.001", "boundary_upper@0.001"]].max().max()
                <= g["mixed_fwer_upper"]
            )
        results.append(
            {
                "design": design,
                "method": method,
                "variant": variant,
                "joint": coverage,
                "marginal": marginal,
                "error": errors,
                "width": width,
                "power": power,
                "passed": eligible and all((coverage, marginal, errors, width, power)),
            }
        )
    return pd.DataFrame(results)


def run(stage_name, base, workers):
    cfg = read(PROTOCOL)
    stage = cfg["stages"][stage_name]
    root = base / stage_name
    if (root / "manifest.json").is_file():
        raise FileExistsError(root)
    root.mkdir(parents=True, exist_ok=True)
    multiplier = {}
    if stage_name == "final":
        cal = base / "calibration"
        frozen = read(base / "evaluation-freeze.json")
        expected = {
            "protocol": sha(PROTOCOL),
            "source": sha(Path(__file__)),
            "calibration": sha(cal / "multipliers.json"),
            "calibration_manifest": sha(cal / "manifest.json"),
        }
        if frozen != expected:
            raise ValueError("Frozen final evaluation inputs changed")
        multiplier = read(cal / "multipliers.json")
    signature = {
        "protocol": sha(PROTOCOL),
        "source": sha(Path(__file__)),
        "stage": stage_name,
        "multiplier": multiplier,
    }
    status = root / "identity.json"
    if status.exists() and read(status) != signature:
        raise ValueError("Partial stage identity changed")
    if not status.exists():
        status.write_text(json.dumps(signature))
    tasks = [
        (i, s, stage, cfg, multiplier)
        for i, s in enumerate(cfg["scenarios"])
        if not s.get("final_only") or stage_name == "final"
    ]
    started = time.monotonic()
    pending = [t for t in tasks if not (root / f"part-{t[1]['id']}.json").exists()]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for task, result in zip(pending, pool.map(simulate, pending), strict=True):
            path = root / f"part-{task[1]['id']}.json"
            temp = path.with_suffix(".tmp")
            temp.write_text(json.dumps(result, default=float, allow_nan=False))
            os.replace(temp, path)
            print(stage_name, task[1]["id"], round(result["seconds"], 2), flush=True)
    parts = [read(root / f"part-{s['id']}.json") for _, s, *_ in tasks]
    frame = pd.DataFrame(row for part in parts for row in part["rows"])
    frame.to_csv(root / "metrics.csv", index=False)
    if stage_name == "calibration":
        factors = {}
        for part in parts:
            for key, value in part["calibration"].items():
                # Seed-marginal scenarios supply the seed-aware candidates but are
                # excluded from the conditional calibration of temporal-only methods.
                desc = part["rows"][0]["scenario"]
                if desc == "seed_variance" and not key.endswith("_seed"):
                    continue
                factors[key] = max(factors.get(key, 1.0), value)
        (root / "multipliers.json").write_text(json.dumps(factors, indent=2) + "\n")
    if stage_name == "final":
        gate(frame, cfg).to_csv(root / "gate.csv", index=False)
    write_manifest(
        root,
        signature
        | {
            "status": "complete",
            "scenarios": len(parts),
            "parallel_workers": workers,
            "wall_seconds": time.monotonic() - started,
            "sum_worker_seconds": sum(p["seconds"] for p in parts),
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("pilot", "development", "calibration", "freeze", "final"))
    parser.add_argument("output", type=Path)
    parser.add_argument("--jobs", type=int, choices=(1, 2, 3, 4), default=4)
    args = parser.parse_args()
    if args.stage == "freeze":
        cal = args.output / "calibration"
        with (args.output / "evaluation-freeze.json").open("x") as stream:
            json.dump(
                {
                    "protocol": sha(PROTOCOL),
                    "source": sha(Path(__file__)),
                    "calibration": sha(cal / "multipliers.json"),
                    "calibration_manifest": sha(cal / "manifest.json"),
                },
                stream,
                indent=2,
            )
    elif args.stage == "pilot":
        cfg = read(PROTOCOL)
        for i in [0, 7, len(cfg["scenarios"]) - 2]:
            p = simulate(
                (i, cfg["scenarios"][i], {"seed": 90887, "replications": 12, "draws": 79}, cfg, {})
            )
            print(cfg["scenarios"][i]["id"], len(p["rows"]), round(p["seconds"], 3))
    else:
        run(args.stage, args.output, args.jobs)
