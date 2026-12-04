# B01 — Implementation only; real-data analysis pending

The committed A04 manifest was inspected, but the private OOF files were not accessible in the implementation environment. No empirical metrics, figures or scientific findings are claimed.

Run from the original worktree with the private A04 tensors available:

```bash
python -m pip install -e '.[dev,plots]'
PYTHONPATH=src python -m ensemble_learning.complementarity \
  --tensor-root results/dame-a04-predictive-tensor \
  --manifest reports/dame-a04-predictive-tensor/manifest.json \
  --output reports/dame-b01-complementarity
```

The report generator replaces this placeholder and writes RESUMO.md, metrics.json, complementarity.csv, session_advantage.csv, month_advantage.csv, cross_horizon_dependence.csv, oracle_comparison.csv, manifest.json, and five figures in both PNG and PDF. No observation-level artifacts are written. It verifies the committed manifest and only the five approved OOF files; it does not load May, June, classical, or legacy probability files. No training or gate is performed. Historical B0 availability remains NOT_EVALUATED.

Pending: actual archive execution, results-based interpretation, verification of generated artifacts, and final CI at the report commit.
