"""E00 coverage and power sensitivity on artificial paired Brier differences only."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import lfilter
from scipy.stats import norm

from ensemble_learning.predictive_tensor import sha256


def block_counts(size, block, replicates, rng):
    """Rows count visits to each day in a noncircular moving-block draw."""
    if not 1 <= block <= size:
        raise ValueError("Block length must fit the window")
    n_blocks = (size + block - 1) // block
    starts = rng.integers(size - block + 1, size=(replicates, n_blocks, 1))
    indices = (starts + np.arange(block)).reshape(replicates, -1)[:, :size]
    counts = np.zeros((replicates, size))
    np.add.at(counts, (np.arange(replicates)[:, None], indices), 1)
    return counts


def design_effect(size, rho):
    lags = np.arange(1, size)
    return 1 + 2 * np.sum((1 - lags / size) * rho**lags)


def artificial_losses(profile, size, config, rng):
    """Return (two domains, windows, origins, paired replications, contrasts)."""
    reps = config["replications"]
    windows = config["windows_per_stratum"]
    corr = config["cross_contrast_correlation"]
    warmup = 128
    shape = (windows, size + warmup, reps, 2)
    values = []
    for domain, (sd, rho) in enumerate(zip(profile["sd"], profile["rho"], strict=True)):
        shocks = rng.uniform(-np.sqrt(3), np.sqrt(3), size=shape)
        shocks[..., 1] = corr * shocks[..., 0] + np.sqrt(1 - corr**2) * shocks[..., 1]
        losses = sd * lfilter([np.sqrt(1 - rho**2)], [1, -rho], shocks, axis=1)[:, warmup:]
        domain_shift = profile.get("stratum_offset", [0, 0])[domain]
        window_shift = np.asarray(profile.get("window_offset", [0] * windows))
        values.append(losses + domain_shift + window_shift[:, None, None, None])
    return np.stack(values)


def basic_intervals(values, counts, alpha):
    """Bonferroni basic bootstrap intervals for the two paired contrasts."""
    domains, windows, size, reps, contrasts = values.shape
    observed = values.mean(axis=(0, 1, 2))
    bootstrap = np.zeros((counts.shape[2], reps * contrasts))
    for i in range(domains):
        for j in range(windows):
            bootstrap += counts[i, j] @ values[i, j].reshape(size, reps * contrasts)
    bootstrap /= domains * windows * size
    bootstrap = bootstrap.reshape(-1, reps, contrasts)
    tail = alpha / (2 * contrasts)
    lo, hi = np.quantile(bootstrap, [tail, 1 - tail], axis=0)
    return 2 * observed - hi, 2 * observed - lo


def summarize_intervals(low, high, truth, margin):
    included = (low <= truth) & (truth <= high)
    superior = (high < -margin).all(axis=1)
    equivalent = ((low > -margin) & (high < margin)).all(axis=1)
    inferior = (low > margin).all(axis=1)
    return {
        "coverage_contrast_1": included[:, 0].mean(),
        "coverage_contrast_2": included[:, 1].mean(),
        "joint_coverage": included.all(axis=1).mean(),
        "joint_superiority": superior.mean(),
        "joint_equivalence": equivalent.mean(),
        "joint_deterioration": inferior.mean(),
        "joint_inconclusive": (~(superior | equivalent | inferior)).mean(),
        "mean_ci_width": np.mean(high - low),
    }


def effective_requirements(profile, config):
    """Approximate balanced effective days per stratum, not a sample size decision."""
    delta = config["margin"]
    z = norm.ppf(1 - config["family_alpha"] / 4)
    effective_variance = 0.25 * np.square(profile["sd"]).sum()
    se_superior = delta / (z + norm.ppf(.90))
    se_equivalent = delta / (z + norm.ppf(.95))
    return {
        "superiority_effective_each_stratum": int(np.ceil(effective_variance / se_superior**2)),
        "equivalence_effective_each_stratum": int(np.ceil(effective_variance / se_equivalent**2)),
    }


def simulate(config):
    seed = config["seed"]
    windows = config["windows_per_stratum"]
    profiles, rows = [], []
    for name, profile in config["profiles"].items():
        profiles.append({"profile": name, **effective_requirements(profile, config)})
    for size in config["window_sizes"]:
        boot_banks = {}
        for block in config["block_sizes"]:
            rng = np.random.default_rng(np.random.SeedSequence([seed, size, block]))
            boot_banks[block] = np.stack([
                block_counts(size, block, config["bootstrap_replicates"], rng)
                for _ in range(2 * windows)
            ]).reshape(2, windows, config["bootstrap_replicates"], size)
        for i, (name, profile) in enumerate(config["profiles"].items()):
            rng = np.random.default_rng(np.random.SeedSequence([seed, size, i, 92]))
            values = artificial_losses(profile, size, config, rng)
            center = np.mean(profile.get("stratum_offset", [0, 0])) + np.mean(
                profile.get("window_offset", [0] * windows)
            )
            raw = windows * size
            n_eff = [raw / design_effect(size, rho) for rho in profile["rho"]]
            if np.max(np.abs(values)) + max(map(abs, config["true_effects"].values())) > 1:
                raise ValueError("Artificial differences exceed the Brier loss difference support")
            for block, counts in boot_banks.items():
                low, high = basic_intervals(values, counts, config["family_alpha"])
                for effect, shift in config["true_effects"].items():
                    rows.append({
                        "profile": name, "raw_days_each_stratum": raw,
                        "effective_days_stratum_a": n_eff[0], "effective_days_stratum_b": n_eff[1],
                        "block_days": block, "effect_scenario": effect,
                        "delta": center + shift, **summarize_intervals(
                            low + shift, high + shift, center + shift, config["margin"]
                        ),
                    })
    return pd.DataFrame(rows), pd.DataFrame(profiles)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise ValueError("Use a new output directory")
    settings = json.loads(args.config.read_text())
    results, requirements = simulate(settings)
    args.output.mkdir(parents=True)
    files = {
        "power_results.csv": results,
        "power_effective_requirements.csv": requirements,
    }
    for name, frame in files.items():
        frame.to_csv(args.output / name, index=False, float_format="%.9g")
    evidence = {
        "source_sha256": sha256(Path(__file__)), "config_sha256": sha256(args.config),
        "settings": settings, "simulation_only": "artificial_paired_loss_differences",
        "observations_or_model_fits": False,
        "sha256": {name: sha256(args.output / name) for name in files},
        "numpy_version": np.__version__, "pandas_version": pd.__version__,
    }
    (args.output / "power_manifest.json").write_text(json.dumps(evidence, indent=2) + "\n")


if __name__ == "__main__":
    main()
