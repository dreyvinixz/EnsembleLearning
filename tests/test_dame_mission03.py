import json

import numpy as np
import pandas as pd
import pytest

from scripts.dame_research_queue import MISSION03, V3_DEPENDENCIES, V3_EXECUTION, validate_v2
from scripts.run_dame_e01_3 import effective_size, evaluate, simulated
from scripts.run_dame_t02_5 import fit
from scripts.run_dame_t04 import replication_plan
from scripts.run_dame_t05 import describe
from scripts.run_dame_t06 import generate, summarize


def test_real_roster_blocked_and_unchanged_except_architecture():
    roster=replication_plan()
    assert len(roster)==360
    assert len({(r["architecture"],r["id"]) for r in roster})==360
    assert {r["architecture"] for r in roster}=={"mlp","lstm","cnn1d"}
    assert {r["seed"] for r in roster}==set(range(42,52))
    assert all(r["status"]=="REQUIRES_HUMAN_REVIEW" and len(r["folds"])==4 for r in roster)
    assert all(r["configuration"]["label_availability_policy"]=="prior_session" for r in roster)
    from pathlib import Path

    queue=json.loads(Path("experiments/dame-autonomous-queue-v3.json").read_text())
    tasks=validate_v2(queue,MISSION03,V3_DEPENDENCIES)
    assert {"T04-real","T03-real","MTL-confirmation"}.isdisjoint(V3_EXECUTION)
    tasks["T04-real"]["status"]="RUNNING"
    with pytest.raises(ValueError,match="gate"):
        validate_v2(queue,MISSION03,V3_DEPENDENCIES)


def test_label_contingency_and_segment_boundaries():
    frame=pd.DataFrame({"instrument":"s", "session_date":"2026-01-05",
                        "decision_time":pd.to_datetime(["2026-01-05T12:00Z","2026-01-05T12:01Z",
                                                       "2026-01-05T12:05Z","2026-01-05T12:06Z"]),
                        "y_5m":[0,0,1,1],"y_10m":[0,0,1,1],"y_15m":[1,1,0,0]})
    task,pair,transitions,segments=describe(frame)
    assert task[0]["entropy"]==1
    assert task[0]["transition_rate"]==0
    assert task[0]["n_lag1"]==2
    assert sum(r["n"] for r in transitions if r["horizon"]==5)==2
    assert pair[0]["kappa"]==1
    assert pair[1]["kappa"]==-1
    assert pair[0]["mutual_information"]==1
    assert segments[0]["length"]==2


def test_noise_changes_training_supervision_without_changing_truth_or_inputs():
    x,y,clean,eta=generate(222,400,{"shared":1.2},split=1,flip=True)
    a,b,c,q=generate(222,400,{"shared":1.2,"short_flip":.25},split=1,flip=True)
    np.testing.assert_array_equal(x,a)
    np.testing.assert_array_equal(clean,c)
    np.testing.assert_array_equal(eta,q)
    np.testing.assert_array_equal(y[:,1],b[:,1])
    assert (y[:,0]!=b[:,0]).any()
    e,observed,true,_=generate(222,400,{"shared":1.2,"short_flip":.25},split=2,flip=False)
    np.testing.assert_array_equal(observed,true)
    assert not np.array_equal(x,e)


def test_asymmetry_sign_and_pair_manifest():
    rows=[{"seed": 42,"scenario": "toy","horizon": 2,"mode": "IL_short","brier": .2,"latent_brier": .2},
          {"seed": 42,"scenario": "toy","horizon": 6,"mode": "IL_long","brier": .3,"latent_brier": .3},
          {"seed": 42,"scenario": "toy","horizon": 2,"mode": "MTL","brier": .19,"latent_brier": .19},
          {"seed": 42,"scenario": "toy","horizon": 6,"mode": "MTL","brier": .26,"latent_brier": .26}]
    pair,_=summarize(pd.DataFrame(rows).assign(batch_sha256="same"))
    assert pair.A.iloc[0]==pytest.approx(.03)


def test_diagnostic_fit_uses_only_fit_scaling_and_exposes_complexity():
    x=np.arange(8).reshape(4,2)
    y=np.array([0,1,0,2])
    a,edf=fit(x,y,x[:1],.5)
    b,_=fit(x,y,np.vstack([x[:1],[1e9,1e9]]),.5)
    assert a[0]==pytest.approx(b[0])
    assert 1<edf<2


def test_temporal_effective_size_and_inference_shape():
    assert effective_size(59,0)==59
    assert 15<effective_size(59,.6)<20
    p,hac,var=simulated(17,.3,.6,.003,32,111)
    assert p.shape==hac.shape==(32,4)
    assert np.all(var>0)
    row=evaluate(p,np.sqrt(hac),np.array([.001,-.001,0]),{},.05)
    assert row["global_effect"]==pytest.approx(0,abs=1e-15)
    assert 0<=row["pair_family_null_fwer"]<=1
