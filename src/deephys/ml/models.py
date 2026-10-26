"""Estimator factory with the DeePhys settings.

Random forests follow the MATLAB pipeline (500 trees, MinLeafSize 5, MinParentSize 10,
Breiman's number of sampled predictors); SVM and kNN keep the MATLAB defaults (linear
kernel, k = 1 for classification, k = 5 inverse-distance weighted for regression).
Missing values are handled natively by the forest; every other algorithm gets a
median imputer in front.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin, RegressorMixin, clone
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC, SVR

CLASSIFIERS = ("rf", "svm", "knn", "nb", "linear")
REGRESSORS = ("rf", "svm", "linear", "knn")


@dataclass(frozen=True)
class RFParams:
    """Random forest settings (MLPipeline.returnDefaultParams().RF)."""

    n_estimators: int = 500
    min_leaf_size: int = 5
    min_parent_size: int | None = None  # None: 10, the MATLAB tree default
    num_variables: int | str = "auto"  # "auto", "all" or a count


def resolve_num_variables(spec, n_features: int, task: str) -> int | None:
    """Predictors sampled per split; MATLAB round() is half away from zero."""
    if isinstance(spec, str):
        if spec == "all":
            return None
        if spec != "auto":
            raise ValueError(f"num_variables must be 'auto', 'all' or a count, got {spec!r}")
        v = math.sqrt(n_features) if task == "classification" else n_features / 3
        return max(1, int(math.floor(v + 0.5)))
    n = int(spec)
    if n < 1:
        raise ValueError("num_variables must be at least 1")
    return min(n, n_features)


def _split_size(rf: RFParams) -> int:
    return 10 if rf.min_parent_size is None else max(2, int(rf.min_parent_size))


class _ResolvedMaxFeatures:
    """Fit-time settings that depend on the data.

    max_features follows the feature count after normalisation. MATLAB bags by
    duplicating rows, so MinLeafSize counts a row once per draw; scikit-learn draws
    weights instead and min_samples_leaf counts distinct rows. Without class weights the
    leaf size is therefore applied as a minimum bootstrap weight (fraction of the n draws).
    """

    _task = "classification"

    def _resolve(self, X):
        self.max_features = resolve_num_variables(self.num_variables, X.shape[1], self._task)

    def _fit_with_leaf_weight(self, parent_fit, X, y, sample_weight):
        leaf = self.min_samples_leaf
        if getattr(self, "class_weight", None) is None and sample_weight is None and leaf > 1:
            self.min_samples_leaf = 1
            self.min_weight_fraction_leaf = min(leaf / len(X), 0.5)
        try:
            return parent_fit(X, y, sample_weight)
        finally:
            self.min_samples_leaf = leaf
            self.min_weight_fraction_leaf = 0.0


class DeePhysRFClassifier(_ResolvedMaxFeatures, RandomForestClassifier):
    _task = "classification"

    def __init__(self, n_estimators=500, *, min_samples_leaf=5, min_samples_split=10,
                 num_variables="auto", class_weight=None, oob_score=True, n_jobs=None,
                 random_state=None):
        super().__init__(
            n_estimators=n_estimators, min_samples_leaf=min_samples_leaf,
            min_samples_split=min_samples_split, class_weight=class_weight,
            oob_score=oob_score, n_jobs=n_jobs, random_state=random_state,
        )
        self.num_variables = num_variables

    def fit(self, X, y, sample_weight=None):
        self._resolve(np.asarray(X))
        return self._fit_with_leaf_weight(super().fit, X, y, sample_weight)


class DeePhysRFRegressor(_ResolvedMaxFeatures, RandomForestRegressor):
    _task = "regression"

    def __init__(self, n_estimators=500, *, min_samples_leaf=5, min_samples_split=10,
                 num_variables="auto", oob_score=True, n_jobs=None, random_state=None):
        super().__init__(
            n_estimators=n_estimators, min_samples_leaf=min_samples_leaf,
            min_samples_split=min_samples_split, oob_score=oob_score, n_jobs=n_jobs,
            random_state=random_state,
        )
        self.num_variables = num_variables

    def fit(self, X, y, sample_weight=None):
        self._resolve(np.asarray(X))
        return self._fit_with_leaf_weight(super().fit, X, y, sample_weight)


class PriorRescaled(ClassifierMixin, BaseEstimator):
    """Uniform class prior for estimators without one: posteriors are rescaled by
    prior / empirical frequency and renormalised, then the label is their argmax."""

    def __init__(self, estimator):
        self.estimator = estimator

    def fit(self, X, y):
        self.estimator_ = clone(self.estimator).fit(X, y)
        self.classes_ = self.estimator_.classes_
        _, counts = np.unique(y, return_counts=True)
        self.empirical_ = counts / counts.sum()
        return self

    def predict_proba(self, X):
        p = self.estimator_.predict_proba(X) / (len(self.classes_) * self.empirical_)
        s = p.sum(axis=1, keepdims=True)
        return np.divide(p, s, out=np.full_like(p, 1 / len(self.classes_)), where=s > 0)

    def predict(self, X):
        return self.classes_[np.argmax(self.predict_proba(X), axis=1)]


class MatlabSVR(RegressorMixin, BaseEstimator):
    """fitrsvm defaults: linear kernel, BoxConstraint = iqr(y)/1.349, Epsilon = iqr(y)/13.49
    (1 and 0.1 for a constant-spread target)."""

    def __init__(self, kernel="linear"):
        self.kernel = kernel

    def fit(self, X, y):
        iqr = float(np.subtract(*np.percentile(y, [75, 25])))
        c, eps = (iqr / 1.349, iqr / 13.49) if iqr > 0 else (1.0, 0.1)
        gamma = 1.0 if self.kernel == "rbf" else "scale"  # KernelScale 1
        self.estimator_ = SVR(kernel=self.kernel, C=c, epsilon=eps, gamma=gamma).fit(X, y)
        return self

    def predict(self, X):
        return self.estimator_.predict(X)


def _imputed(model) -> Pipeline:
    return Pipeline([("impute", SimpleImputer(strategy="median", keep_empty_features=True)),
                     ("model", model)])


def _check_prior(prior: str):
    if prior not in ("empirical", "uniform"):
        raise ValueError("prior must be 'empirical' or 'uniform'")


def make_classifier(algorithm: str = "rf", *, prior: str = "empirical",
                    rf: RFParams | None = None, k: int = 1, kernel: str = "linear",
                    random_state=None, n_jobs=None):
    """Classifier with the DeePhys settings (see module docstring).

    prior="uniform" weights every class equally: class weights for forest, SVM and
    logistic regression (as the MATLAB Prior does while fitting) and rescaled posteriors
    for naive Bayes and kNN.
    """
    _check_prior(prior)
    weight = "balanced" if prior == "uniform" else None
    rf = rf or RFParams()
    if algorithm == "rf":
        return DeePhysRFClassifier(
            rf.n_estimators, min_samples_leaf=rf.min_leaf_size,
            min_samples_split=_split_size(rf), num_variables=rf.num_variables,
            class_weight=weight, n_jobs=n_jobs, random_state=random_state)
    if algorithm == "svm":
        gamma = 1.0 if kernel == "rbf" else "scale"
        return _imputed(SVC(kernel=kernel, C=1.0, gamma=gamma, class_weight=weight,
                            random_state=random_state))
    if algorithm == "linear":
        return _imputed(LogisticRegression(max_iter=2000, class_weight=weight))
    if algorithm in ("knn", "nb"):
        base = KNeighborsClassifier(n_neighbors=k) if algorithm == "knn" else GaussianNB()
        return _imputed(PriorRescaled(base) if prior == "uniform" else base)
    raise ValueError(f"Unknown classifier {algorithm!r}; use one of {CLASSIFIERS}")


def make_regressor(algorithm: str = "rf", *, rf: RFParams | None = None, k: int = 5,
                   kernel: str = "linear", random_state=None, n_jobs=None):
    """Regressor with the DeePhys settings: forest, MATLAB-style SVR, OLS, or
    inverse-distance weighted kNN."""
    rf = rf or RFParams()
    if algorithm == "rf":
        return DeePhysRFRegressor(
            rf.n_estimators, min_samples_leaf=rf.min_leaf_size,
            min_samples_split=_split_size(rf), num_variables=rf.num_variables,
            n_jobs=n_jobs, random_state=random_state)
    if algorithm == "svm":
        return _imputed(MatlabSVR(kernel))
    if algorithm == "linear":
        return _imputed(LinearRegression())
    if algorithm == "knn":
        return _imputed(KNeighborsRegressor(n_neighbors=k, weights="distance"))
    raise ValueError(f"Unknown regressor {algorithm!r}; use one of {REGRESSORS}")
