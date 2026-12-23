"""Parcimonious diagnostics on fixed, chronological and seed-held-out splits."""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd

from scripts.audit_dame_mission02 import ASYM, read, require, sha, verify_files, write_manifest
from scripts.run_dame_t02_4 import evaluate, splits

DESIGN = Path("experiments/dame-mission03.json")
PROTO = Path("reports/dame-mission03/PROTOCOL.md")
KEY = ["seed", "fold", "contrast"]


def checked(root):
    m = read(root / "manifest.json")
    verify_files(root, m["files"])
    return m


def feature_matrix():
    t05 = Path("results/dame-m03-t05-v1")
    t024 = Path("results/dame-t02-4-v1")
    audit = Path("results/dame-mission02-audit-v1")
    manifests = {str(p): sha(p / "manifest.json") for p in (t05, t024, audit)}
    for p in (t05, t024, audit):
        checked(p)
    d = pd.read_csv(t024 / "matrix-early.csv")
    d = d[~d.contrast.str.contains("+", regex=False)].copy()
    require(
        len(d) == 240 and not d.duplicated(KEY).any(), "Expected six directed pairs per seed/fold"
    )
    raw = pd.read_csv(audit / "estimands.csv").rename(columns={"period": "fold"})
    raw = raw[raw.fold.str.startswith("fold") & raw.contrast.isin(d.contrast)][[*KEY, "equal_day"]]
    merged = d.merge(raw, on=KEY, validate="one_to_one", suffixes=("", "_audited"))
    require(len(merged) == len(d), "Mismatched archived diagnostic rows")
    np.testing.assert_allclose(merged.equal_day, merged.equal_day_audited, rtol=0, atol=1e-12)
    d = merged
    d["aux"] = d.contrast.str.extract(r"<-b(\d+)").astype(int)
    d["short"], d["long"] = np.minimum(d.target, d.aux), np.maximum(d.target, d.aux)
    d["direction"] = np.sign(d.target - d.aux)
    d["gap"] = d.long - d.short
    d["target_scale"] = d.target
    f = pd.read_csv(t05 / "tasks.csv").query('partition == "fit"')
    variables = ["entropy", "markov_skill"]
    for suffix, left in [("source", "aux"), ("target", "target")]:
        d = d.merge(
            f[["fold", "horizon", *variables]].rename(
                columns={"horizon": left, **{v: v + "_" + suffix for v in variables}}
            ),
            on=["fold", left],
            validate="many_to_one",
        )
    for name in variables:
        d[name + "_gap"] = d[name + "_source"] - d[name + "_target"]
    rel = pd.read_csv(t05 / "pairs.csv").query('partition == "fit"')
    d = d.merge(
        rel[["fold", "short", "long", "mutual_information", "kappa"]],
        on=["fold", "short", "long"],
        validate="many_to_one",
    )
    aliases = {
        "L_average_log_ratio_aux_fit": "grad_norm_ratio",
        "L_average_conflicted_target_aux1_fit": "grad_conflict",
        "L_average_mean_projection_relative_to_target_fit": "grad_projection",
    }
    d = d.rename(columns=aliases)
    require(len(d) == 240, "Task labels did not map to the archived population")
    return d.sort_values(KEY, ignore_index=True), manifests


def fit(x, y, xt, penalty):
    finite = np.isfinite(x)
    fill = np.zeros(x.shape[1])
    valid = finite.any(axis=0)
    fill[valid] = np.nanmedian(np.where(finite[:, valid], x[:, valid], np.nan), axis=0)
    x = np.where(finite, x, fill)
    xt = np.where(np.isfinite(xt), xt, fill)
    scale = x.std(axis=0)
    use = scale > 1e-12
    center = x[:, use].mean(axis=0)
    z = (x[:, use] - center) / scale[use]
    zt = (xt[:, use] - center) / scale[use]
    u, s, vt = np.linalg.svd(z, full_matrices=False)
    v = s / (s * s + len(x) * penalty)
    beta = vt.T @ (v * (u.T @ (y - y.mean())))
    return y.mean() + zt @ beta, float(1 + (s * v).sum())


def run(output):
    begun = time.monotonic()
    design = read(DESIGN)["t025"]
    require(design["fit_prefix_max_epoch"] == 3, "Archived T02.4 prefix is fixed at three")
    data, manifests = feature_matrix()
    base = ["direction", "gap", "target_scale"]
    blocks = {
        "M0": [],
        "difficulty": ["entropy_gap", "markov_skill_gap"],
        "labels": ["mutual_information", "kappa"],
        "gradients": ["grad_norm_ratio", "grad_conflict", "grad_projection"],
    }
    blocks["joint"] = [x for fields in blocks.values() for x in fields]
    require(all(col in data for col in base + blocks["joint"]), "Feature schema differs")
    all_rows = []
    for penalty in design["ridge"]:
        for scheme in ("forward", "seed_only"):
            for train, test in splits(data, scheme):
                a, b = data[train], data[test]
                require(set(a.seed).isdisjoint(b.seed), "Seed leakage")
                if scheme == "forward":
                    require(a.fold.max() < b.fold.min(), "Temporal leakage")
                for family, extra in blocks.items():
                    columns = base + extra
                    p, edf = fit(
                        a[columns].to_numpy(),
                        a.equal_day.to_numpy(),
                        b[columns].to_numpy(),
                        penalty,
                    )
                    all_rows.append(
                        b[KEY].assign(
                            family=family,
                            penalty=penalty,
                            scheme=scheme,
                            prediction=p,
                            y=b.equal_day,
                            baseline=a.equal_day.mean(),
                            edf=edf,
                        )
                    )
    predictions = pd.concat(all_rows, ignore_index=True)
    predictions["period"] = np.where(predictions.fold.eq("fold04"), "may_dev", "feb_apr_oof")
    groups = ["family", "penalty", "scheme", "period"]
    scores = pd.DataFrame(
        dict(zip(groups, k, strict=True)) | evaluate(v) | {"edf": v.edf.mean()}
        for k, v in predictions.groupby(groups)
    )
    wide = predictions.pivot(
        index=[*groups, "seed", "fold"], columns="contrast", values=["prediction", "y", "baseline"]
    )
    asym = []
    for name, (a, b) in ASYM.items():
        t = pd.DataFrame(
            {col: wide[col, a] - wide[col, b] for col in ("prediction", "y", "baseline")}
        )
        asym.append(t.reset_index().assign(pair=name))
    asym = pd.concat(asym, ignore_index=True)
    keys = [*groups, "pair"]
    asym_summary = pd.DataFrame(
        dict(zip(keys, k, strict=True)) | evaluate(v) for k, v in asym.groupby(keys)
    )
    output.mkdir(parents=True)
    scores.to_csv(output / "scores.csv", index=False)
    predictions.to_csv(output / "predictions.csv", index=False)
    asym_summary.to_csv(output / "asymmetry.csv", index=False)
    write_manifest(
        output,
        {
            "status": "complete",
            "design": sha(DESIGN),
            "protocol": sha(PROTO),
            "source": sha(Path(__file__)),
            "artifacts": manifests,
            "rows": len(data),
            "wall_seconds": time.monotonic() - begun,
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    run(args.output)
