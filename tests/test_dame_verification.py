from ensemble_learning import dame_verification as verify


def test_optimal_weight_matches_independent_numerical_minimization():
    result = verify.math_audit()
    assert result["optimizer_cases"] == 1024
    assert result["near_zero_weights"] == [0.5, 0.75, 0.25, 1.0]
    assert result["squared_subnormal_underflows_to_zero"]


def test_architecture_and_horizon_permutation_preserves_feature_meanings():
    evidence = verify.permutation_audit()
    assert evidence["signed_differences"] == evidence["cross_horizon_contrasts"] == 0


def test_models_respect_reordered_architecture_and_horizon_axes():
    import numpy as np

    from ensemble_learning import dame_linear as dl
    from ensemble_learning import dame_shared as ds
    from ensemble_learning.structured_disagreement import extract_features

    rng = np.random.default_rng(108)
    p = rng.uniform(size=(36, 4, 2, 3))
    y = rng.uniform(-0.5, 0.5, size=(len(p), 3))
    order = [2, 0, 1]
    original = extract_features(p)
    permuted = extract_features(p[:, [2, 0, 3, 1], :, :][:, :, :, order])
    _, x = original.matrix("FULL_RAW_STRUCTURED", "5m")
    _, x_permuted = permuted.matrix("FULL_RAW_STRUCTURED", "5m")
    # Full-view contrasts can change sign as well as position when horizons are reordered.
    original_l = dl._ridge(x[:24], y[:24], 10).predict(x[24:])
    permuted_l = dl._ridge(x_permuted[:24], y[:24, order], 10).predict(x_permuted[24:])
    original_s = ds.SharedDesign.from_training(x[:24], y[:24]).solve(10, 100).predict(x[24:])
    permuted_s = ds.SharedDesign.from_training(x_permuted[:24], y[:24, order]).solve(10, 100).predict(
        x_permuted[24:]
    )
    np.testing.assert_allclose(permuted_l, original_l[:, order], atol=1e-12, rtol=0)
    np.testing.assert_allclose(permuted_s, original_s[:, order], atol=1e-12, rtol=0)
