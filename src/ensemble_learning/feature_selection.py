"""Train-only selectors and PCA extraction. Call fit on permitted training anchors only."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import RFE, mutual_info_classif
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from ensemble_learning.feature_contract import FeatureContract


class Selector:
    """Deterministic selectors with frozen imputation and selected columns."""

    def __init__(self, method: str, *, seed: int = 42, top_k: int | None = None,
                 C: float = 1.0, step: int = 1, max_iter: int = 100,
                 n_components: int | None = None, tol: float = 1e-8,
                 contract: FeatureContract | None = None):
        if method not in {"mutual_information", "mrmr", "l1", "rfe", "boruta", "pca"}:
            raise ValueError("Unsupported feature method")
        if max_iter < 1 or C <= 0 or not isinstance(step, int) or step < 1 or tol < 0:
            raise ValueError("max_iter, C, step and tol must be positive; step must be an integer")
        self.method, self.seed, self.top_k = method, seed, top_k
        self.C, self.step, self.max_iter = C, step, max_iter
        self.n_components, self.tol = n_components, tol
        self.contract = contract
        self.fitted = False

    def fit(self, frame: pd.DataFrame, y: pd.Series | None = None) -> Selector:
        names = tuple(frame.columns)
        if self.contract is None:
            raise ValueError("A trusted snapshot feature contract is required")
        self.contract.validate(names, names)
        if not names or len(names) != len(set(names)) or not all(n.startswith("x_") for n in names):
            raise ValueError("Fit requires unique authorized feature columns")
        if (self.method != "pca" and
                (y is None or len(y) != len(frame) or y.isna().any() or set(pd.unique(y)) != {0, 1})):
            raise ValueError("Supervised fit requires aligned binary training labels with both classes")
        self.features_in = names
        self.imputer = SimpleImputer(strategy="median", keep_empty_features=True)
        x = self.imputer.fit_transform(frame)
        self.relevance_ = None
        self.ranking_ = None
        self.support_ = None
        self.coefficients_ = None
        self.confirmed_ = self.rejected_ = self.tentative_ = ()
        if self.method == "mutual_information":
            scores = mutual_info_classif(x, y, discrete_features=False, n_neighbors=3,
                                         random_state=self.seed)
            scores[np.std(x, axis=0) == 0] = 0.0
            order = np.lexsort((np.arange(len(names)), -scores))
            chosen = self._top(order, len(names))
            self.relevance_ = dict(zip(names, scores.tolist(), strict=True))
            self.ranking_ = tuple(names[i] for i in order)
        elif self.method == "mrmr":
            relevance = mutual_info_classif(x, y, discrete_features=False, n_neighbors=3,
                                            random_state=self.seed)
            relevance[np.std(x, axis=0) == 0] = 0.0
            maximum = float(np.max(relevance)) if len(relevance) else 0.0
            normalized = relevance / maximum if maximum > 0 else np.zeros_like(relevance)
            chosen = self._mrmr(x, normalized)
            self.relevance_ = dict(zip(names, relevance.tolist(), strict=True))
            self.normalized_relevance_ = dict(zip(names, normalized.tolist(), strict=True))
        elif self.method == "l1":
            scaler = StandardScaler().fit(x)
            model = LogisticRegression(penalty="l1", solver="liblinear", C=self.C,
                                       random_state=self.seed, max_iter=self.max_iter)
            model.fit(scaler.transform(x), y)
            coef = np.max(np.abs(model.coef_), axis=0)
            self.coefficients_ = dict(zip(names, coef.tolist(), strict=True))
            chosen = tuple(i for i, v in enumerate(coef) if v > self.tol)
            self.scaler_, self.model_, self.converged_ = scaler, model, bool(np.all(model.n_iter_ < self.max_iter))
        elif self.method == "rfe":
            k = self._validate_k(len(names))
            estimator = LogisticRegression(penalty="l2", solver="liblinear", C=self.C,
                                           random_state=self.seed, max_iter=self.max_iter)
            selector = RFE(estimator, n_features_to_select=k, step=self.step).fit(
                StandardScaler().fit_transform(x), y
            )
            self.ranking_, self.support_ = selector.ranking_.copy(), selector.support_.copy()
            chosen = tuple(np.flatnonzero(selector.support_))
            self.estimator_ = selector
            self.converged_ = bool(np.all(selector.estimator_.n_iter_ < self.max_iter))
        elif self.method == "boruta":
            chosen = self._boruta(x, np.asarray(y))
        else:
            k = self.n_components
            if k is None or not 1 <= k <= min(x.shape):
                raise ValueError("PCA n_components must be in [1, min(n_samples, n_features)]")
            self.scaler_ = StandardScaler().fit(x)
            self.pca_ = PCA(n_components=k, whiten=False, svd_solver="full").fit(
                self.scaler_.transform(x)
            )
            chosen = ()
            self.features_out_ = tuple(f"pc_{i + 1:02d}" for i in range(k))
        if self.method != "pca":
            if not chosen and self.method != "boruta":
                raise ValueError("Selector selected no nonzero/relevant features")
            self.features_out_ = tuple(names[i] for i in chosen)
        self.support_features_ = self.features_out_
        self.parameters_ = {"method": self.method, "seed": self.seed, "top_k": self.top_k, "C": self.C,
                            "solver": "liblinear", "step": self.step, "max_iter": self.max_iter,
                            "tol": self.tol, "n_components": self.n_components,
                            "whiten": False if self.method == "pca" else None,
                            "n_features_selected": len(self.features_out_),
                            "converged": getattr(self, "converged_", None)}
        if self.method in {"mutual_information", "mrmr"}:
            self.parameters_.update(discrete_features=False, n_neighbors=3)
        if self.method == "mrmr":
            self.parameters_.update(
                implementation_variant="MI-Pearson mRMR",
                relevance_normalization="MI / max(MI_train); all-zero MI maps to zero",
                redundancy="mean absolute Pearson correlation with selected features",
            )
        if self.method == "boruta":
            self.parameters_.update(
                n_estimators=100, class_weight="balanced", n_jobs=1,
                iterations_run=self.iterations_run_, bonferroni_alpha=0.05 / len(names),
                implementation_variant="simplified shadow-forest binomial; not BorutaPy",
            )
        if self.method == "pca":
            self.explained_variance_ratio_ = self.pca_.explained_variance_ratio_.copy()
            self.cumulative_explained_variance_ = np.cumsum(self.explained_variance_ratio_)
            self.loadings_ = self.pca_.components_.copy()
            self.imputation_medians_ = self.imputer.statistics_.copy()
            self.scale_mean_, self.scale_std_ = self.scaler_.mean_.copy(), self.scaler_.scale_.copy()
        self.fitted = True
        return self

    def _validate_k(self, n):
        if self.top_k is None or not 1 <= self.top_k <= n:
            raise ValueError("top_k must be in [1, n_features]")
        return self.top_k

    def _top(self, order, n):
        return tuple(int(i) for i in order[:self._validate_k(n)])

    def _mrmr(self, x, relevance):
        remaining = list(range(x.shape[1])); selected = []
        count = self._validate_k(len(remaining))
        # Redundancy is absolute Pearson correlation on median-imputed training data.
        corr = np.nan_to_num(pd.DataFrame(x).corr().to_numpy(), nan=0.0)
        while remaining and len(selected) < count:
            scores = [(float(relevance[i] - (np.mean(np.abs(corr[i, selected])) if selected else 0.0)), i)
                      for i in remaining]
            best = max(scores, key=lambda item: (item[0], -item[1]))[1]
            selected.append(best); remaining.remove(best)
        self.ranking_ = tuple(self.features_in[i] for i in selected)
        return tuple(selected)

    def _boruta(self, x, y):
        rng = np.random.default_rng(self.seed)
        hits = np.zeros(x.shape[1], dtype=int)
        for _ in range(self.max_iter):
            shadow = np.column_stack([rng.permutation(x[:, j]) for j in range(x.shape[1])])
            model = RandomForestClassifier(n_estimators=100, class_weight="balanced",
                                           random_state=int(rng.integers(2**31)), n_jobs=1)
            model.fit(np.column_stack([x, shadow]), y)
            importance = model.feature_importances_
            threshold = np.max(importance[x.shape[1]:])
            hits += importance[:x.shape[1]] > threshold
        # One-sided exact binomial test against 0.5, Bonferroni over features.
        from scipy.stats import binom
        p = binom.sf(hits - 1, self.max_iter, 0.5)
        alpha = 0.05 / x.shape[1]
        self.confirmed_ = tuple(n for n, v in zip(self.features_in, p, strict=True) if v < alpha)
        lower_p = binom.cdf(hits, self.max_iter, .5)
        self.rejected_ = tuple(n for n, v in zip(self.features_in, lower_p, strict=True) if v < alpha)
        decided = set(self.confirmed_) | set(self.rejected_)
        self.tentative_ = tuple(n for n in self.features_in if n not in decided)
        self.iterations_run_ = self.max_iter
        self.converged_ = not self.tentative_
        return tuple(self.features_in.index(n) for n in self.confirmed_)

    def transform(self, frame: pd.DataFrame) -> pd.DataFrame:
        if not self.fitted:
            raise ValueError("Selector must be fit before transform")
        if tuple(frame.columns) != self.features_in:
            raise ValueError("Transform input columns/order differ from fitted contract")
        x = self.imputer.transform(frame)
        if self.method == "pca":
            result = self.pca_.transform(self.scaler_.transform(x))
        else:
            indices = [self.features_in.index(name) for name in self.features_out_]
            result = x[:, indices]
        return pd.DataFrame(result, index=frame.index, columns=self.features_out_)

    def transform_sequences(self, tensor):
        """PCA per candle feature axis; preserve [batch,time] and mask channel."""
        if not self.fitted or self.method != "pca":
            raise ValueError("Sequence transform is available only for fitted PCA")
        import torch
        if tensor.ndim != 3 or tensor.shape[-1] != len(self.features_in) + 1:
            raise ValueError("Expected [batch,time,authorized_features+mask]")
        values = tensor[..., :-1].detach().cpu().numpy()
        mask = tensor[..., -1:]
        n, t, f = values.shape
        flat = self.imputer.transform(values.reshape(-1, f))
        projected = self.pca_.transform(self.scaler_.transform(flat)).reshape(n, t, -1)
        projected[mask[..., 0].detach().cpu().numpy() == 0] = 0
        return torch.cat([torch.as_tensor(projected, dtype=tensor.dtype, device=tensor.device), mask], dim=-1)
