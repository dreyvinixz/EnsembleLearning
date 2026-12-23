"""Controlled paired IL/MTL classification on independent synthetic trajectories."""

from __future__ import annotations

import argparse
import hashlib
import itertools
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import lfilter
from scipy.special import expit
from scipy.stats import t

from scripts.audit_dame_mission02 import read, require, sha, write_manifest

DESIGN = Path("experiments/dame-mission03.json")
PROTOCOL = Path("reports/dame-mission03/PROTOCOL.md")
H = (2, 6)


def generate(seed, n, scenario, *, split, flip):
    """Observed causal state, Bernoulli outcomes and independent training flips."""
    rng = np.random.default_rng(np.random.SeedSequence([seed, split]))
    burn = 80
    phi = np.array([0.85, 0.50, 0.85, 0.50, 0.35, 0.60, 0.60, 0.4])
    innovations = rng.normal(size=(burn + n + max(H), len(phi)))
    z = np.column_stack(
        [lfilter([np.sqrt(1 - p * p)], [1, -p], innovations[:, k]) for k, p in enumerate(phi)]
    )
    x = z[burn : burn + n, :6].copy()
    future = [np.mean([z[burn + d : burn + d + n] for d in range(1, h + 1)], axis=0) for h in H]
    shared = scenario.get("shared", 0.0)
    strength = np.array([scenario.get("short_strength", 1.0), scenario.get("long_strength", 1.0)])
    latent = (scenario.get("short_latent", 0.4), scenario.get("long_latent", 0.4))
    logits = []
    for index, zf in enumerate(future):
        specificity = 1.3 * zf[:, 2 * index] + 0.45 * np.tanh(zf[:, 2 * index + 1])
        common = shared * (zf[:, 4] if index == 0 or not scenario.get("conflict") else -zf[:, 4])
        interaction = 0.7 * zf[:, 5] * np.tanh(zf[:, 2 * index]) if scenario.get("conflict") else 0
        logits.append(
            strength[index] * (specificity + common + interaction)
            + latent[index] * zf[:, 6 + index]
        )
    eta = expit(np.column_stack(logits))
    clean = rng.random((n, 2)) < eta
    rates = (scenario.get("short_flip", 0), scenario.get("long_flip", 0))
    noise = rng.random((n, 2)) < rates
    observed = np.logical_xor(clean, noise) if flip else clean.copy()
    return x.astype("float32"), observed.astype("float32"), clean.astype("float32"), eta


def roster(cfg, pilot):
    seeds = [92999] if pilot else range(cfg["seed_start"], cfg["seed_start"] + cfg["trajectories"])
    cases = ["independent", "noise_short", "noise_long"] if pilot else list(cfg["scenarios"])
    return itertools.product(seeds, cases)


def run_unit(seed, case, cfg):
    import torch
    from torch import nn

    sc = cfg["scenarios"][case]
    train, y, _, _ = generate(seed, cfg["train"], sc, split=1, flip=True)
    test, ytest, _, eta = generate(seed, cfg["evaluation"], sc, split=2, flip=False)
    x = torch.from_numpy(train)
    labels = torch.from_numpy(y)
    evalx = torch.from_numpy(test)
    rng = np.random.default_rng(np.random.SeedSequence([seed, 3]))
    indices = rng.permutation(len(x))
    # Same epoch permutations and positions across optimization arms.
    batches = []
    while len(batches) < cfg["steps"]:
        batches.extend(np.split(indices, len(x) // cfg["batch"]))
        indices = rng.permutation(len(x))
    batches = np.stack(batches[: cfg["steps"]])
    digest = hashlib.sha256(batches.tobytes()).hexdigest()
    torch.manual_seed(seed)
    encoder = nn.Linear(train.shape[1], cfg["hidden"])
    head = nn.Linear(cfg["hidden"], 2)
    enc = {k: v.detach().clone() for k, v in encoder.state_dict().items()}
    heads = {k: v.detach().clone() for k, v in head.state_dict().items()}
    rows = []
    for mode, active in [("IL_short", [0]), ("IL_long", [1]), ("MTL", [0, 1])]:
        encoder.load_state_dict(enc)
        head.load_state_dict(heads)
        optimizer = torch.optim.AdamW(
            [*encoder.parameters(), *head.parameters()],
            lr=cfg["learning_rate"],
            weight_decay=cfg["weight_decay"],
        )
        for ids in batches:
            optimizer.zero_grad(set_to_none=True)
            predictions = head(torch.tanh(encoder(x[ids])))[:, active]
            loss = nn.functional.binary_cross_entropy_with_logits(
                predictions, labels[ids][:, active]
            )
            loss.backward()
            optimizer.step()
        with torch.no_grad():
            p = torch.sigmoid(head(torch.tanh(encoder(evalx)))).numpy()
        for task in active:
            delta = p[:, task] - ytest[:, task]
            prob = np.clip(p[:, task].astype(float), 1e-7, 1 - 1e-7)
            ce = -(ytest[:, task] * np.log(prob) + (1 - ytest[:, task]) * np.log1p(-prob)).mean()
            rows.append(
                {
                    "seed": seed,
                    "scenario": case,
                    "mode": mode,
                    "horizon": H[task],
                    "brier": float(np.mean(delta**2)),
                    "latent_brier": float(
                        np.mean(
                            eta[:, task] * (1 - eta[:, task]) + (p[:, task] - eta[:, task]) ** 2
                        )
                    ),
                    "ce": ce,
                    "batch_sha256": digest,
                    "n_eval": len(p),
                    "updates": cfg["steps"],
                    "ce_train_final": float(loss.detach()),
                }
            )
    return rows


def summarize(frame):
    index = ["seed", "scenario", "horizon"]
    single = frame[frame["mode"].str.startswith("IL")].set_index(index)
    multi = frame[frame["mode"].eq("MTL")].set_index(index)
    require(
        single.index.is_unique
        and multi.index.is_unique
        and single.batch_sha256.sort_index().equals(multi.batch_sha256.sort_index()),
        "Unpaired batch schedule",
    )
    out = (single[["brier", "latent_brier"]] - multi[["brier", "latent_brier"]]).unstack("horizon")
    effects = out["brier"].rename(columns={2: "G_long_to_short", 6: "G_short_to_long"})
    effects["A"] = effects.G_short_to_long - effects.G_long_to_short
    effects["latent_A"] = out["latent_brier"][6] - out["latent_brier"][2]
    effects = effects.reset_index()
    rows = []
    for key, g in effects.groupby("scenario"):
        for metric in ("G_long_to_short", "G_short_to_long", "A", "latent_A"):
            values = g[metric]
            sd = values.std()
            half = (
                t.ppf(0.975, len(values) - 1) * sd / np.sqrt(len(values))
                if len(values) > 1
                else np.nan
            )
            rows.append(
                {
                    "scenario": key,
                    "metric": metric,
                    "n": len(values),
                    "mean": values.mean(),
                    "sd": sd,
                    "positive": int(values.gt(0).sum()),
                    "lower": values.mean() - half,
                    "upper": values.mean() + half,
                }
            )
    return effects, pd.DataFrame(rows)


def run(output, pilot=False):
    import torch

    cfg = read(DESIGN)["t06"]
    require(cfg["gap"] >= max(H), "Declared audit gap is smaller than the maximum label span")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    start = time.monotonic()
    rows = [r for seed, case in roster(cfg, pilot) for r in run_unit(seed, case, cfg)]
    effects, summary = summarize(pd.DataFrame(rows))
    if pilot:
        print(summary[summary.metric.eq("A")].to_string(index=False))
        return
    output.mkdir(parents=True)
    pd.DataFrame(rows).to_csv(output / "fits.csv", index=False)
    effects.to_csv(output / "paired.csv", index=False)
    summary.to_csv(output / "summary.csv", index=False)
    write_manifest(
        output,
        {
            "status": "complete",
            "design": sha(DESIGN),
            "source": sha(Path(__file__)),
            "protocol": sha(PROTOCOL),
            "fits": len(rows),
            "cases": len(cfg["scenarios"]),
            "trajectories_per_case": cfg["trajectories"],
            "torch": str(torch.__version__),
            "wall_seconds": time.monotonic() - start,
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--pilot", action="store_true")
    args = parser.parse_args()
    run(args.output, args.pilot)
