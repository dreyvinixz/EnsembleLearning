"""Compare the frozen T02.5 blocks at matched effective degrees of freedom."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import brentq

from scripts.audit_dame_mission02 import sha, write_manifest
from scripts.run_dame_t02_4 import evaluate, splits
from scripts.run_dame_t02_5 import DESIGN, feature_matrix, fit


def matching(logpenalty, x, z, ref_df):
    return fit(x, np.zeros(len(x)), z, np.exp(logpenalty))[1] - ref_df


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, nargs="?", default=Path("results/dame-m03-t025-edf-v1"))
    root = parser.parse_args().output
    data, inputs = feature_matrix()
    base = ["direction", "gap", "target_scale"]
    groups = {
        "M0": [],
        "difficulty": ["entropy_gap", "markov_skill_gap"],
        "labels": ["mutual_information", "kappa"],
        "gradients": ["grad_norm_ratio", "grad_conflict", "grad_projection"],
    }
    groups["joint"] = [name for block in groups.values() for name in block]
    rows = []
    for train, test in splits(data, "forward"):
        a, b = data[train], data[test]
        _, ref_df = fit(a[base].to_numpy(), np.zeros(len(a)), b[base].to_numpy(), .5)
        for block, features in groups.items():
            columns = base + features
            x, z = a[columns].to_numpy(), b[columns].to_numpy()
            penalty = np.exp(brentq(matching, -15, 15, args=(x, z, ref_df)))
            prediction, edf = fit(x, a.equal_day.to_numpy(), z, penalty)
            rows.append(b[["seed", "fold", "contrast"]].assign(
                family=block, penalty=penalty, edf=edf, prediction=prediction,
                y=b.equal_day, baseline=a.equal_day.mean(), period=np.where(
                    b.fold.eq("fold04"), "may_dev", "feb_apr_oof")))
    pred = pd.concat(rows, ignore_index=True)
    summary = [{"family": family, "period": period, "edf": d.edf.mean()} | evaluate(d)
               for (family, period), d in pred.groupby(["family", "period"])]
    root.mkdir(parents=True)
    pred.to_csv(root/"predictions.csv", index=False)
    pd.DataFrame(summary).to_csv(root/"scores.csv", index=False)
    write_manifest(root, {"status": "complete", "design": sha(DESIGN), "inputs": inputs,
                          "source": sha(Path(__file__)), "exploratory_sensitivity": True})
