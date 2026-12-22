from __future__ import annotations

import pandas as pd
import pytest

pytest.importorskip("torch")

from scripts.report_dame_t02_dynamics import write_transfer_analysis


def test_transfer_analysis_aggregates_folds_within_seed_and_keeps_directions(tmp_path):
    directed = ["b5<-b10", "b10<-b5", "b5<-b15", "b15<-b5", "b10<-b15", "b15<-b10"]
    asymmetries = ["asym_b5_b10", "asym_b5_b15", "asym_b10_b15"]
    records, effects = [], []
    for seed in (42, 43):
        for period in ("feb_apr_oof", "may_dev"):
            for phase in ("fit", "refit"):
                for fold in (("fold01", "fold02", "fold03")
                             if period == "feb_apr_oof" else ("fold04",)):
                    for index, contrast in enumerate(directed):
                        records.append({
                            "job": f"s{seed}-{contrast}", "seed": seed, "fold": fold,
                            "phase": phase, "period": period, "contrast": contrast,
                            "mean_cosine": index / 10, "mean_conflict": index / 20,
                            "persistence": index / 30, "mean_cancellation": index / 40,
                            "relative_projection": index / 50, "final_epoch": 5,
                            "delta_brier_day": -.001 if seed == 42 else .001,
                        })
            for contrast in [*directed, *asymmetries]:
                effects.append({"seed": seed, "period": period, "contrast": contrast,
                                "delta_brier_day": -.001 if seed == 42 else .001})
    pd.DataFrame(records).to_csv(tmp_path / "transfer-gradient-by-seed-fold.csv", index=False)
    effect_path = tmp_path / "effects.csv"
    pd.DataFrame(effects).to_csv(effect_path, index=False)

    write_transfer_analysis(tmp_path, effect_path)

    seed_rows = pd.read_csv(tmp_path / "seed-level-transfer-gradients.csv")
    assert len(seed_rows) == 2 * 2 * 2 * len(directed)
    assert seed_rows.groupby(["period", "phase"]).nunique().contrast.eq(6).all()
    asym = pd.read_csv(tmp_path / "directional-asymmetry-by-seed.csv")
    selected = asym[(asym.seed == 42) & (asym.asymmetry == "asym_b5_b10")
                    & (asym.metric == "mean_cosine")]
    assert selected.gradient_difference.eq(-0.1).all()
    summary = pd.read_csv(tmp_path / "directional-asymmetry-summary.csv")
    assert summary.n_seeds.eq(2).all()
