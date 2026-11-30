from ensemble_learning.baselines import make_classical_model, run_independent_logreg
from ensemble_learning.contracts import validate_frame
from ensemble_learning.splits import chronological_holdout


def test_independent_runs_validation_only(sample_frame):
    split = chronological_holdout(validate_frame(sample_frame), validation_sessions=3, test_sessions=3)
    result = run_independent_logreg(split, seed=13)
    assert result["method"] == "independent_logreg"
    assert set(result["horizons"]) == {"5", "10", "15"}
    for task in result["horizons"].values():
        assert "test" not in task
        assert -1 <= task["validation"]["mcc"] <= 1
        assert 0 <= task["validation"]["brier"] <= 1


def test_majority_class_is_fitted_only_on_training_labels():
    model = make_classical_model("majority", seed=42)
    model.fit([[0], [1], [2], [3]], [1, 1, 1, 0])
    assert model.predict([[8], [9]]).tolist() == [1, 1]
    assert model.predict_proba([[8]]).tolist() == [[0.0, 1.0]]
