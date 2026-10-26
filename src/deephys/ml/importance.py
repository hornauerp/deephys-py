"""Predictor importance: out-of-bag permutation (forests) and held-out permutation."""

from __future__ import annotations

import numpy as np
from joblib import Parallel, delayed


def _is_classifier(model) -> bool:
    return hasattr(model, "classes_")


def oob_permutation_importance(forest, X, y, *, seed=None, n_jobs=1) -> np.ndarray:
    """Out-of-bag permuted predictor importance of a fitted random forest.

    Per tree, one feature at a time is permuted among the tree's out-of-bag rows and the
    increase in error (misclassification rate, or MSE) is recorded. The importance is the
    mean of these increases over trees divided by their standard deviation (N-1), as in
    MATLAB's oobPermutedPredictorImportance; a feature whose increases are all zero gets 0.
    X and y must be the training data the forest was fitted on.
    """
    X = np.ascontiguousarray(X, dtype=np.float32)
    y = np.asarray(y)
    n, n_features = X.shape
    classifier = _is_classifier(forest)
    if classifier:
        y = np.searchsorted(forest.classes_, y)
    in_bag = forest.estimators_samples_
    seeds = np.random.SeedSequence(seed).spawn(len(forest.estimators_))

    def one_tree(tree, bag, ss):
        mask = np.ones(n, bool)
        mask[bag] = False
        oob = np.flatnonzero(mask)
        if oob.size == 0:
            return np.full(n_features, np.nan)
        rng = np.random.default_rng(ss)
        Xo, yo = X[oob], y[oob]

        def err(Z):
            p = tree.predict(Z, check_input=False)
            return np.mean(p != yo) if classifier else np.mean((p - yo) ** 2)

        base = err(Xo)
        delta = np.empty(n_features)
        for j in range(n_features):
            col = Xo[:, j].copy()
            Xo[:, j] = col[rng.permutation(oob.size)]
            delta[j] = err(Xo) - base
            Xo[:, j] = col
        return delta

    deltas = np.array(Parallel(n_jobs=n_jobs, prefer="threads")(
        delayed(one_tree)(t, b, s) for t, b, s in zip(forest.estimators_, in_bag, seeds)))
    mean = np.nanmean(deltas, axis=0)
    sd = np.nanstd(deltas, axis=0, ddof=1)
    return np.divide(mean, sd, out=np.zeros(n_features), where=sd > 0)


def heldout_permutation_importance(model, X_test, y_test, *, seed=None, n_repeats=1) -> np.ndarray:
    """Model-agnostic permutation importance on a held-out fold.

    Increase of the test loss (misclassification rate for classifiers, MSE for regressors)
    when one feature is shuffled across the test rows, averaged over n_repeats shuffles
    (MATLAB uses one). `model` is anything with predict, e.g. the fitted final estimator
    with the test data already normalised.
    """
    X_test = np.asarray(X_test, dtype=float)
    y_test = np.asarray(y_test)
    rng = np.random.default_rng(seed)
    if _is_classifier(model):
        def loss(p):
            return np.mean(p != y_test)
    else:
        def loss(p):
            return np.mean((p - y_test) ** 2)

    base = loss(model.predict(X_test))
    imp = np.zeros(X_test.shape[1])
    for j in range(X_test.shape[1]):
        Xp = X_test.copy()
        for _ in range(n_repeats):
            Xp[:, j] = X_test[rng.permutation(len(X_test)), j]
            imp[j] += loss(model.predict(Xp)) - base
    return imp / n_repeats
