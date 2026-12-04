# A02.1 Decision Tree protocol

Use the corrected January–May monthly WIN F0 snapshot and the existing four expanding session folds, joint anchor eligibility and simulated B0 release. Fit one tree per fold and horizon (5m, 10m, 15m), with median imputation fitted on eligible training anchors. Fix seed 42, max_depth 5 and min_samples_leaf 50 before the run. The settings cap the tree at 32 terminal nodes and require at least 50 training anchors in each leaf of a split. Use the scikit-learn defaults for other parameters.

The monthly baseline protocol specifies fixed configurations without search. These complexity limits are a design choice set before fitting, with no selection using OOF or May results. Report February–April OOF and May validation separately. Compare with saved predictions from six classical models and 16 corrected neural runs. Historical B0 availability stays NOT_EVALUATED. June is reserved.
