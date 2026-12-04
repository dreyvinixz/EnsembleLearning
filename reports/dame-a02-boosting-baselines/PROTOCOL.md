# A02.2–A02.3 fixed configurations

Base commit `ed7fd44344d92457979755464f6bfd9c9be69d67`. The corrected F0 snapshot has SHA-256 `f9910726925950433c87ec8599f63ca5fa8726620aa28d2580b9dc7ade4069ff`. Use the existing joint eligibility, expanding session folds and simulated post-session B0 release. Fit median imputation and independent classifiers for 5m, 10m and 15m using eligible training anchors. Fit CatBoost then LightGBM, each on one CPU thread with seed 42. The development results use the existing threshold and metric implementation. Evaluate February–April OOF and May separately. Report an unweighted mean of the three per-horizon metrics within each period.

| Classifier and version | Fixed settings |
|---|---|
| CatBoost 1.2.8 | 100 iterations, depth 4, learning rate 0.05, L2 3.0, Logloss, CPU, one thread, verbose off, auxiliary files off, use_best_model off |
| LightGBM 4.6.0 | 100 estimators, 15 leaves, max depth 4, min child samples 50, learning rate 0.05, L1 0.1, L2 1.0, binary objective, CPU, one thread, deterministic column-wise training, verbosity -1 |

Other settings use the pinned versions' defaults. The settings were chosen before training, without a search or early stopping. May is evaluation only. Summary timings sum the model calls recorded by the runner. Checkpoint sizes are the on-disk sizes of the serialized fitted pipelines. Prior models are compared from their saved artifacts. June is reserved. The historical B0 availability audit remains NOT_EVALUATED.
