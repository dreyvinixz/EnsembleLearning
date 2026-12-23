"""Test transfer diagnostics on audited fold responses and archived gradients."""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.linalg import solve
from scipy.stats import spearmanr

from scripts.audit_dame_mission02 import (
    ASYM,
    FOLDS,
    read,
    require,
    sha,
    verify_files,
    write_manifest,
)

PROTOCOL = Path("reports/dame-t02-4/PROTOCOL.md")
KEY = ["job", "fold", "phase", "epoch"]
UNIT = ["seed", "fold", "contrast"]
CP_STATES = ("fit_initial", "fit_selected", "fit_last", "refit_final")


def channels(data, roster):
    data = data.drop(columns=["target", "auxiliaries"], errors="ignore").merge(
        roster[["job", "target", "auxiliaries"]], on="job", validate="many_to_one"
    )
    aux = data.auxiliaries.str.extract(r"^b(\d+)(?:\+b(\d+))?$").astype("Int64")
    other = np.where(data.h1.eq(data.target), data.h2, data.h1)
    data["channel"] = np.where(
        data.pair_role.eq("target_aux"),
        np.where(aux[0].eq(other).fillna(False), "target_aux1", "target_aux2"),
        "aux_aux",
    )
    return data.drop(columns=["target", "auxiliaries"])


def longitudinal(pairs, tasks, batches, roster, cut):
    pieces = []
    if cut is not None:
        eligible = [p.phase.eq("fit") & p.epoch.le(cut) for p in (pairs, tasks, batches)]
        pairs, tasks, batches = (
            df.loc[ok].copy() for df, ok in zip((pairs, tasks, batches), eligible, strict=True)
        )
    pair = channels(pairs.loc[pairs.kind.eq("fixed")], roster)
    pair["conflict_mag"] = (-pair.inner_product).clip(lower=0)
    # Use the numeric cosine to define whether the original conflict flag is valid.
    pair["conflicted"] = np.where(pair.cosine.notna(), pair.cosine.lt(0), np.nan)
    pair_key = ["job", "fold", "phase", "channel", "h1", "h2", "batch"]
    require(not pair.duplicated([*pair_key, "epoch"]).any(), "Duplicate trajectory observation")
    require(
        pair.groupby(pair_key).batch_sha256.nunique().eq(1).all(),
        "Repeated diagnostic batch changed between epochs",
    )
    pair = pair.sort_values([*pair_key, "epoch"])
    history = pair.groupby(pair_key)
    prior = history.conflicted.shift()
    successive = history.epoch.diff().eq(1)
    require((successive | history.epoch.diff().isna()).all(), "Nonconsecutive trajectory epochs")
    pair["persistence"] = pair.conflicted.where(prior.eq(1) & successive)
    pm = ["cosine", "inner_product", "conflicted", "conflict_mag", "persistence"]
    per_epoch = pair.groupby([*KEY, "channel"])[pm].mean().unstack("channel")
    per_epoch.columns = [f"{metric}_{channel}" for metric, channel in per_epoch]
    pieces.append(per_epoch)
    fixed = tasks[tasks.kind.eq("fixed")].merge(
        roster[["job", "target"]], on="job", validate="many_to_one"
    )
    fixed = fixed.assign(
        log_norm=np.log1p(fixed.norm),
        log_ratio=np.log1p(fixed.norm_ratio_to_target),
        zero_norm=fixed.norm.eq(0),
        role=np.where(fixed.horizon.eq(fixed.target), "target", "aux"),
    )
    nt = (
        fixed.groupby([*KEY, "role"])[["log_norm", "log_ratio", "zero_norm"]].mean().unstack("role")
    )
    nt.columns = [f"{metric}_{role}" for metric, role in nt]
    pieces.append(nt)
    all_fixed = ["cancellation", "mean_projection_relative_to_target", "mean_projection_on_target"]
    actual = ["update_norm", "update_cosine_target_negative", "update_cosine_mean_negative"]
    for kind, features in [("fixed", all_fixed), ("actual", actual)]:
        pieces.append(batches[batches.kind.eq(kind)].groupby(KEY)[features].mean())
    epochs = pd.concat(pieces, axis=1).sort_index()
    valid_epochs = epochs.index.to_frame(index=False).groupby(KEY[:3]).epoch.max()
    if cut is not None:
        valid_keys = valid_epochs[valid_epochs.eq(cut)].index
        epochs = epochs[epochs.index.droplevel("epoch").isin(valid_keys)]
    group = epochs.groupby(KEY[:3])
    # iloc endpoints preserve missingness, unlike GroupBy.first()/last().
    endpoints = epochs.loc[~epochs.index.droplevel("epoch").duplicated(keep="first")]
    final = epochs.loc[~epochs.index.droplevel("epoch").duplicated(keep="last")]
    change = final.droplevel("epoch") - endpoints.droplevel("epoch")
    # AdamW is absent at epoch 0. Its change uses the first observed update epoch.
    change[actual] = group[actual].last() - group[actual].first()
    stats = pd.concat(
        {"average": group.mean(), "spread": group.std(ddof=0), "change": change}, axis=1
    )
    stats = stats.unstack("phase")
    stats.columns = ["L_" + "_".join(columns) for columns in stats]
    return stats.reset_index()


def build(work, audit, moment, cut):
    checkpoints = work.parent / "t02-checkpoint-gradients/results/t02-checkpoint-report-v1"
    dynamic = work / "results/t02-dynamics-full-report-v5"
    states = pd.read_csv(checkpoints / "diagnostics-by-fold.csv")
    states = states[states.auxiliaries.notna()]
    roster = states[["job", "seed", "target", "auxiliaries", "contrast"]].drop_duplicates()
    require(len(roster) == 90, "Invalid MTL job roster")
    point = states[states.state.isin(CP_STATES if moment == "retrospective" else ["fit_initial"])]
    use = [
        "target_cosine",
        "target_conflict",
        "aux_ratio",
        "cancellation",
        "mean_projection_relative_to_target",
        "target_norm",
        "mean_gradient_norm",
    ]
    cp = point.pivot(index=["job", "fold"], columns="state", values=use)
    cp.columns = ["P_" + "_".join(s) for s in cp]
    p_pairs = pd.read_csv(checkpoints / "pairs-by-fold.csv")
    p_pairs = p_pairs[p_pairs.job.isin(roster.job) & p_pairs.state.isin(point.state.unique())]
    p_pairs = channels(p_pairs, roster)
    pp = p_pairs.pivot(
        index=["job", "fold"],
        columns=["state", "channel"],
        values=["cosine_mean", "conflict_fraction"],
    )
    pp.columns = ["P_" + "_".join(s) for s in pp]
    cp = cp.join(pp)
    cp = cp.join(roster.set_index("job"), on="job")
    # Encode known design factors separately so unseen contrasts still have metadata.
    meta = pd.DataFrame(index=cp.index)
    for h in [5, 10, 15]:
        meta[f"M_target_{h}"] = cp.target.eq(h).astype(float)
        meta[f"M_aux_{h}"] = cp.auxiliaries.str.contains(rf"(?:^|\+)b{h}(?:\+|$)").astype(float)
    meta["M_planned"] = 20.0
    if moment == "retrospective":
        budget = point[point.state.isin(["fit_last", "refit_final"])].pivot(
            index=["job", "fold"],
            columns="state",
            values=[
                "cap",
                "epoch",
                "updates_within_phase",
                "epoch_delta_vs_il",
                "updates_delta_vs_il",
            ],
        )
        budget.columns = ["M_" + "_".join(s) for s in budget]
        meta = meta.join(budget)
    arrays = [
        pd.read_csv(dynamic / f"{stem}.csv").loc[lambda f: f.job.isin(roster.job)]
        for stem in ("pairs", "tasks", "batches")
    ]
    long = longitudinal(*arrays, roster, None if moment == "retrospective" else cut)
    frame = cp.join(meta).reset_index().merge(long, on=["job", "fold"], validate="one_to_one")
    loss = pd.read_csv(audit / "estimands.csv").rename(columns={"period": "fold"})
    loss = loss[loss.fold.isin(FOLDS) & ~loss.contrast.str.startswith("asym_")]
    frame = frame.merge(loss, on=UNIT, validate="one_to_one").sort_values(UNIT, ignore_index=True)
    require(
        len(frame) == len(long)
        and np.isfinite(frame[["equal_day", "anchor_weighted"]]).all().all(),
        "Feature and response keys differ",
    )
    return frame


def ridge(train, test, columns, outcome, penalty):
    x = train[columns].to_numpy(dtype=float)
    z = test[columns].to_numpy(dtype=float)
    miss = ~np.isfinite(x)
    miss_test = ~np.isfinite(z)
    valid = np.any(~miss, axis=0)
    fill = np.zeros(x.shape[1])
    fill[valid] = np.nanmedian(np.where(miss[:, valid], np.nan, x[:, valid]), axis=0)
    indicators = miss.any(0) & ~miss.all(0)
    x = np.column_stack((np.where(miss, fill, x), miss[:, indicators]))
    z = np.column_stack((np.where(miss_test, fill, z), miss_test[:, indicators]))
    names = np.array(
        [*columns, *[col + "_undefined" for col, m in zip(columns, indicators, strict=True) if m]]
    )
    std = x.std(axis=0)
    use = std > 1e-12
    center = x[:, use].mean(axis=0)
    x = (x[:, use] - center) / std[use]
    z = (z[:, use] - center) / std[use]
    y = train[outcome].to_numpy()
    baseline = y.mean()
    if x.shape[1] > len(x):
        coef = x.T @ solve(
            x @ x.T + np.eye(len(x)) * len(x) * penalty, y - baseline, assume_a="pos"
        )
    else:
        coef = solve(
            x.T @ x + np.eye(x.shape[1]) * len(x) * penalty, x.T @ (y - baseline), assume_a="pos"
        )
    return baseline + z @ coef, baseline, dict(zip(names[use], coef, strict=True))


def splits(frame, scheme):
    if scheme == "descriptive":
        sel = frame.fold.ne("fold04")
        yield sel, sel
        return
    if scheme == "seed_only":
        for seed in sorted(frame.seed.unique()):
            v = frame.fold.ne("fold04")
            yield v & frame.seed.ne(seed), v & frame.seed.eq(seed)
        return
    label = {"contrast_out": "contrast", "target_out": "target"}.get(scheme)
    for fold in list(FOLDS)[1 if scheme != "fold_sensitivity" else 0 :]:
        for seed in sorted(frame.seed.unique()):
            past = (
                frame.fold.lt(fold)
                if scheme != "fold_sensitivity"
                else (frame.fold.ne(fold) & frame.fold.ne("fold04"))
            )
            if scheme == "fold_sensitivity" and fold == "fold04":
                continue
            allow = past & frame.seed.ne(seed)
            test = frame.fold.eq(fold) & frame.seed.eq(seed)
            if label:
                for level in sorted(frame[label].unique()):
                    yield allow & frame[label].ne(level), test & frame[label].eq(level)
            else:
                yield allow, test


def predict(frame, moment, scheme, penalty, outcome, ablation=False):
    records, coef_records = [], []
    cols = {p: [c for c in frame if c.startswith(p + "_")] for p in "MPL"}
    if ablation:
        cols["L"] = [c for c in cols["L"] if "persistence" not in c and "log_ratio" not in c]
    for train, test in splits(frame, scheme):
        if not test.any():
            continue
        if not train.any():
            raise ValueError("Unexpected empty training split")
        train_rows, test_rows = frame[train], frame[test]
        if scheme not in ("descriptive", "seed_only"):
            require(set(train_rows.fold).isdisjoint(test_rows.fold), "Fold leakage")
            require(set(train_rows.seed).isdisjoint(test_rows.seed), "Seed leakage")
        for name, blocks in [("M0", "M"), ("M1", "MP"), ("M2", "ML"), ("M3", "MPL")]:
            pred, base, coef = ridge(
                train_rows, test_rows, [c for b in blocks for c in cols[b]], outcome, penalty
            )
            group = test_rows[[*UNIT, "target"]].assign(
                prediction=pred,
                y=test_rows[outcome],
                baseline=base,
                family=name,
                moment=moment,
                scheme=scheme,
                penalty=penalty,
                outcome=outcome,
                ablation=ablation,
            )
            records.append(group)
            if scheme == "descriptive":
                coef_records += [
                    {"moment": moment, "family": name, "feature": k, "coefficient": v}
                    for k, v in coef.items()
                ]
    df = pd.concat(records, ignore_index=True)
    require(not df.duplicated(UNIT + ["family"]).any(), "Duplicate test predictions")
    return df, coef_records


def evaluate(data):
    d = data.prediction - data.y
    base = (data.baseline - data.y).pow(2).sum()
    return {
        "mae": d.abs().mean(),
        "rmse": np.sqrt(d.pow(2).mean()),
        "r2": 1 - d.pow(2).sum() / base if base > 0 else np.nan,
        "spearman": spearmanr(data.y, data.prediction).statistic
        if data.y.nunique() > 1 and data.prediction.nunique() > 1
        else np.nan,
        "sign": np.mean(np.sign(data.y) == np.sign(data.prediction)),
        "val_rows": len(data),
        "seeds": data.seed.nunique(),
        "folds": data.fold.nunique(),
    }


def summarize(df, groups):
    return pd.DataFrame(
        dict(zip(groups, keys, strict=True)) | evaluate(g) for keys, g in df.groupby(groups)
    )


def run(work, audit, out):
    started = time.monotonic()
    m = read(audit / "manifest.json")
    verify_files(audit, m["files"])
    for rel, digest in m["sources"].items():
        require(sha(work.parent / rel) == digest, "Audited source changed: " + rel)
    checkpoint = work.parent / "t02-checkpoint-gradients/results/t02-checkpoint-report-v1"
    dynamic = work / "results/t02-dynamics-full-report-v5"
    verify_files(checkpoint, read(checkpoint / "analysis-manifest.json")["output_sha256"])
    verify_files(dynamic, read(dynamic / "manifest.json")["files"])
    frames = {}
    result, coef = [], []
    for moment in ("early", "retrospective"):
        frame = frames[moment] = build(work, audit, moment, 3)
        for scheme in (
            "forward",
            "seed_only",
            "contrast_out",
            "target_out",
            "fold_sensitivity",
            "descriptive",
        ):
            pred, c = predict(frame, moment, scheme, 0.1, "equal_day")
            result.append(pred)
            coef += c
        for pen in (0.01, 1.0):
            result.append(predict(frame, moment, "forward", pen, "equal_day")[0])
        result.append(predict(frame, moment, "forward", 0.1, "equal_day", True)[0])
        result.append(predict(frame, moment, "forward", 0.1, "anchor_weighted")[0])
    if len(frames["early"]) < 360:
        early_one = build(work, audit, "early", 1)
        result.append(predict(early_one, "early_epoch1", "forward", 0.1, "equal_day")[0])
    data = pd.concat(result, ignore_index=True).assign(
        period=lambda d: np.where(d.fold.eq("fold04"), "may_dev", "feb_apr_oof")
    )
    group = ["moment", "scheme", "penalty", "outcome", "ablation", "period", "family"]
    summary = summarize(data, group)
    out.mkdir(parents=True)
    summary.to_csv(out / "summary.csv", index=False)
    data.to_csv(out / "predictions.csv", index=False)
    pd.DataFrame(coef).to_csv(out / "standardized-coefficients.csv", index=False)
    for moment, df in frames.items():
        df.to_csv(out / f"matrix-{moment}.csv", index=False)
    primary = data[
        data.scheme.eq("forward")
        & data.penalty.eq(0.1)
        & data.outcome.eq("equal_day")
        & ~data.ablation
    ]
    for level in ("seed", "fold", "contrast"):
        summarize(primary, [*group, level]).to_csv(out / f"by-{level}.csv", index=False)
    paired = primary.pivot(
        index=["moment", "period", "family", "seed", "fold"],
        columns="contrast",
        values=["prediction", "y", "baseline"],
    )
    asym = []
    for name, (a, b) in ASYM.items():
        v = pd.DataFrame(
            {col: paired[col, a] - paired[col, b] for col in ("prediction", "y", "baseline")}
        )
        asym.append(v.reset_index().assign(asymmetry=name))
    summarize(pd.concat(asym), ["moment", "period", "family", "asymmetry"]).to_csv(
        out / "asymmetry.csv", index=False
    )
    write_manifest(
        out,
        {
            "status": "complete",
            "rows": {k: len(v) for k, v in frames.items()},
            "audit_sha256": sha(audit / "manifest.json"),
            "protocol_sha256": sha(PROTOCOL),
            "source_sha256": sha(Path(__file__)),
            "wall_seconds": time.monotonic() - started,
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("audit", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    run(Path.cwd(), args.audit, args.output)
