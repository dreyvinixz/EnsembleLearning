"""C02 logistic meta-classifiers using purged chronological OOF predictions."""

import warnings

import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression

from ensemble_learning.predictive_tensor import require
from ensemble_learning.static_aggregation import binary_labels, validated_experts


def fit_logistic(features, labels, strength, seed, config):
    features = validated_experts(features)
    labels = binary_labels(labels, len(features))
    require(np.unique(labels).size == 2, "Logistic training needs both classes")
    # lbfgs uses deterministic optimization and L2 is the sklearn default.
    model = LogisticRegression(
        C=strength, solver=config["solver"], max_iter=config["max_iter"],
        tol=config["tolerance"], random_state=seed,
    )
    with warnings.catch_warnings():
        warnings.simplefilter("error", ConvergenceWarning)
        model.fit(features, labels)
    require(np.isfinite(model.coef_).all() and np.isfinite(model.intercept_).all(),
            "Non-finite logistic parameters")
    return model


def predict(model, evaluation):
    probability = model.predict_proba(validated_experts(evaluation))[:, 1]
    require(np.isfinite(probability).all() and ((probability >= 0) & (probability <= 1)).all(),
            "Invalid predicted probability")
    return probability


def choose_regularization(features, labels, inner, seed, config):
    rows, models = [], []
    for strength in config["inverse_regularization"]:
        for index, split in enumerate(inner):
            model = fit_logistic(features[split.train], labels[split.train], strength, seed, config)
            p = predict(model, features[split.evaluate])
            rows.append({"C": strength, "inner_fold": index + 1,
                         "validation_brier": float(np.mean((labels[split.evaluate] - p) ** 2))})
            models.append(model)
    averages = {
        strength: np.mean([row["validation_brier"] for row in rows if row["C"] == strength])
        for strength in config["inverse_regularization"]
    }
    selected = min(averages, key=lambda strength: (averages[strength], strength))
    return selected, rows, models


def session_blocks(session_dates, eligible_indices):
    eligible_dates = session_dates[eligible_indices]
    dates = np.unique(eligible_dates)
    blocks = [np.flatnonzero(session_dates == date) for date in dates]
    require(len(blocks) >= 2 and np.array_equal(np.sort(np.concatenate(blocks)),
                                               np.sort(eligible_indices)),
            "Bootstrap eligibility must contain complete sessions")
    return dates, blocks


def draw_sessions(blocks, seed):
    draws = np.random.default_rng(seed).integers(len(blocks), size=len(blocks))
    return draws, np.concatenate([blocks[index] for index in draws])


def model_parameters(model, samples):
    return {"n_train": len(samples), "intercept": float(model.intercept_[0]),
            "coefficients": model.coef_[0].tolist(), "iterations": int(model.n_iter_[0])}
