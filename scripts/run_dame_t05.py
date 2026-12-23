"""Characterize B0 labels without training on the verified T01 population."""
from __future__ import annotations

import argparse
import itertools
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import entr
from sklearn.metrics import matthews_corrcoef

from ensemble_learning.contracts import validate_sequence_frame
from ensemble_learning.feature_contract import contract_for_snapshot, explicit_feature_matrix
from ensemble_learning.sequences import build_causal_windows
from ensemble_learning.tracking import walk_forward_folds
from scripts.audit_dame_mission02 import read, require, sha, verify_files, write_manifest

DESIGN = Path("experiments/dame-mission03.json")
PROTOCOL = Path("reports/dame-mission03/PROTOCOL.md")
HORIZONS = (5, 10, 15)
LABELS = [f"y_{h}m" for h in HORIZONS]
KEYS = ["instrument", "session_date", "decision_time"]


def population(frame, columns):
    rows = build_causal_windows(frame, feature_columns=columns, target_columns=LABELS).anchors
    rows = rows[[*KEYS, *LABELS]].sort_values(KEYS, ignore_index=True)
    rows["decision_time"] = pd.to_datetime(rows.decision_time, utc=True)
    return rows


def entropy(frequencies):
    return float(entr(np.asarray(frequencies, dtype=float)).sum() / np.log(2))


def describe(rows):
    definitions, pairs, transitions, runs = [], [], [], []
    clock = rows.decision_time.diff().eq(pd.Timedelta(minutes=1))
    contiguous = rows[KEYS[:2]].eq(rows[KEYS[:2]].shift()).all(axis=1) & clock
    span = (~contiguous).cumsum()
    for h, label in zip(HORIZONS, LABELS, strict=True):
        y = rows[label].astype(int)
        prevalence = y.mean()
        lag = {}
        for k in (1, 5, 15):
            valid = span.eq(span.shift(k))
            a, b = y[valid], y.shift(k)[valid]
            lag[f"n_lag{k}"] = int(valid.sum())
            lag[f"corr_lag{k}"] = a.corr(b) if a.nunique() > 1 and b.nunique() > 1 else np.nan
        a, b = y.shift()[contiguous].astype(int), y[contiguous]
        counts = np.bincount(2 * a + b, minlength=4).reshape(2, 2)
        # The Markov score is an offline description of the fit labels, not an
        # operational predictor that can read another label during the session.
        prob = (counts[:, 1] + .5) / (counts.sum(axis=1) + 1)
        base = np.mean((b - prevalence) ** 2)
        skill = 1 - np.mean((b - prob[a]) ** 2) / base if base else np.nan
        lengths = y.groupby((~(contiguous & y.eq(y.shift()))).cumsum()).size()
        definitions.append({"horizon": h, "n": len(y), "up": prevalence,
                            "entropy": entropy([prevalence, 1-prevalence]),
                            "transition_rate": float((a != b).mean()), "markov_skill": skill,
                            "segment_median": lengths.median(), "segment_p90": lengths.quantile(.9),
                            **lag})
        transitions.extend({"horizon": h, "previous": i, "current": j, "n": counts[i,j]}
                           for i,j in itertools.product(range(2),repeat=2))
        runs.extend({"horizon": h, "length": length, "count": count}
                    for length, count in lengths.value_counts().sort_index().items())
    for s, l in itertools.combinations(HORIZONS, 2):
        x,y=(rows[f"y_{h}m"].astype(int) for h in (s,l))
        c=np.bincount(2*x+y,minlength=4).reshape(2,2)
        p=c/c.sum()
        hx,hy,hxy=entropy(p.sum(1)),entropy(p.sum(0)),entropy(p.ravel())
        observed=float(np.trace(p))
        expected=float(p.sum(0)@p.sum(1))
        pairs.append({"short":s,"long":l,"n":len(rows),"mutual_information":hx+hy-hxy,
                      "h_short_given_long":hxy-hy,"h_long_given_short":hxy-hx,
                      "agreement":observed,"kappa":(observed-expected)/(1-expected)
                      if expected<1 else np.nan,
                      **{f"n{i}{j}":c[i,j] for i,j in itertools.product(range(2),repeat=2)}})
    return definitions,pairs,transitions,runs


def run(snapshot, output):
    from ensemble_learning.neural_training import _training_validation_split

    frozen=read(DESIGN)
    require(sha(snapshot)==frozen["snapshot_sha256"],"Unapproved snapshot")
    frame=validate_sequence_frame(pd.read_csv(snapshot))
    require(frame.session_date.astype(str).between("2026-01-01","2026-05-31").all(),
            "Snapshot outside authorized dates")
    cols=list(explicit_feature_matrix(frame,contract_for_snapshot(snapshot)).columns)
    folds=walk_forward_folds(frame,label_availability_policy="prior_session")
    t01=Path("../t01-robustness/results/t01-robustness-v1")
    analysis=read(t01.with_name(t01.name+"-report")/"analysis-manifest.json")
    require(sha(t01/"campaign.json")==analysis["campaign_sha256"],"Artifact source differs")
    scored, expected, priors={}, {}, {}
    all_reports=[[],[],[],[]]
    for fold in folds:
        name=fold["fold"]
        fit,_=_training_validation_split(fold["train"],validation_fraction=.2,
                                         label_availability_policy="prior_session")
        for partition, context in (("fit",fit),("refit",fold["train"]),("retrospective_oof",fold["oof"])):
            pop=population(context,cols)
            require(len(pop)>0,"Empty B0 population")
            for dest,out in zip(all_reports,describe(pop),strict=True):
                dest.extend(row|{"fold":name,"partition":partition} for row in out)
            if partition=="refit":
                priors[name]=pop[LABELS].mean()
            if partition=="retrospective_oof":
                expected[name]=pop
            scored[f"{name}/{partition}"]=len(pop)
    effects, sources = [], {}
    for seed,h in itertools.product(range(42,52),HORIZONS):
        job=f"s{seed}-b{h}-il"
        root=t01/"final"/job
        integrity=root/"integrity.json"
        require(sha(integrity)==analysis["final_integrity"][job],"Wrong IL output")
        meta=read(integrity)
        verify_files(root,{f:meta["files"][f] for f in
                           ("predictions.parquet","training_history.csv","manifest.json")})
        sources[job]=sha(integrity)
        manifest=read(root/"manifest.json")
        require(manifest["label_availability_policy"]=="prior_session"
                and manifest["test_june_accessed"] is False,"Invalid archived IL manifest")
        pred=pd.read_parquet(root/"predictions.parquet")
        pred["decision_time"]=pd.to_datetime(pred.decision_time,utc=True)
        history=pd.read_csv(root/"training_history.csv")
        for fold in folds:
            name=fold["fold"]
            p=pred[pred.fold.eq(name)].sort_values(KEYS,ignore_index=True)
            require(p.scale.eq(f"{h}m").all() and p.seed.eq(seed).all(),"Wrong IL prediction identity")
            gold=expected[name][[*KEYS,f"y_{h}m"]].rename(columns={f"y_{h}m":"y_true"})
            pd.testing.assert_frame_equal(p[[*KEYS,"y_true"]],gold,check_dtype=False)
            y=p.y_true.to_numpy()
            prob=p.p_up.to_numpy()
            clip=np.clip(prob,1e-7,1-1e-7)
            prior=priors[name][f"y_{h}m"]
            by_day=p.assign(score=(prob-y)**2, baseline=(prior-y)**2,
                            ce=-(y*np.log(clip)+(1-y)*np.log1p(-clip))).groupby("session_date")[
                                ["score","baseline","ce"]].mean().mean()
            selected=next(f for f in manifest["folds"] if f["fold"]==name)
            curve=history[history.fold.eq(name)&history.phase.eq("inner_early_stopping")].sort_values("epoch")
            effects.append({"fold":name,"seed":seed,"horizon":h,"brier":by_day.score,
                            "ref_brier":by_day.baseline,"bss":1-by_day.score/by_day.baseline,
                            "ce":by_day.ce,"mcc":matthews_corrcoef(y,prob>=.5),
                            "fit_prior":prior,"best_epoch":selected["best_epoch"],
                            "epochs":selected["epochs_run"],"refit_epochs":selected["refit_epochs"],
                            "initial_inner_ce":curve.validation_loss.iloc[0],
                            "best_inner_ce":curve.validation_loss.min()})
    output.mkdir(parents=True)
    for name, rows in zip(("tasks","pairs","transitions","segments"),all_reports,strict=True):
        pd.DataFrame(rows).to_csv(output/f"{name}.csv",index=False)
    df=pd.DataFrame(effects)
    df.to_csv(output/"il-seed-fold.csv",index=False)
    df.groupby(["fold","horizon"],as_index=False)[
        ["brier","bss","ce","mcc","best_epoch","epochs","initial_inner_ce","best_inner_ce"]
    ].agg(["mean","std"]).to_csv(output/"il-summary.csv")
    write_manifest(output,{"status":"complete","snapshot":frozen["snapshot_sha256"],
                           "il_integrity":sources,"populations":scored,"june_accessed":False,
                           "source":sha(Path(__file__)),"design":sha(DESIGN),"protocol":sha(PROTOCOL)})


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("snapshot",type=Path)
    parser.add_argument("output",type=Path)
    args=parser.parse_args()
    run(args.snapshot,args.output)
