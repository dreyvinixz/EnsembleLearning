import numpy as np

from scripts.run_dame_e01_2 import features


def test_synthetic_features_cannot_see_truth():
    from ensemble_learning.synthetic_regimes import GateInputs

    x = GateInputs(np.full((4, 8), .5), np.full((4, 8, 2), .5))
    assert features(x, "RAW_target").shape == (4, 8)
    assert features(x, "RAW").shape == (4, 24)
    assert np.isfinite(features(x, "STRUCTURED")).all()
