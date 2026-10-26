"""Synthetic data sets shared by the tests and the MATLAB reference script."""

import numpy as np


def clf3_grouped(seed=0):
    """Three classes, 30 cultures x 5 rows, one class per culture, 4 informative of 8 features."""
    rng = np.random.default_rng(seed)
    n_groups, per = 30, 5
    groups = np.repeat(np.arange(n_groups), per)
    cls = (np.arange(n_groups) % 3)[groups]
    X = rng.normal(size=(n_groups * per, 8))
    X += rng.normal(scale=0.5, size=(n_groups, 8))[groups]  # culture offsets
    shift = np.array([[0, 0, 0], [1.2, 0, -1.2], [0, 1.0, 0], [0.8, -0.8, 0.8]])
    X[:, :4] += shift[:, cls].T
    return X, cls, groups


def clf2_imbalanced(seed=1):
    """Two classes (about 2:1), 24 cultures x 6 rows, 3 informative of 10 features."""
    rng = np.random.default_rng(seed)
    n_groups, per = 24, 6
    groups = np.repeat(np.arange(n_groups), per)
    cls = (np.arange(n_groups) % 3 == 0).astype(int)[groups]
    X = rng.normal(size=(n_groups * per, 10))
    X += rng.normal(scale=0.4, size=(n_groups, 10))[groups]
    X[:, :3] += 0.9 * cls[:, None]
    return X, cls, groups


def reg_grouped(seed=2):
    """Regression, 24 cultures x 5 rows, nonlinear in two of 9 features."""
    rng = np.random.default_rng(seed)
    n_groups, per = 24, 5
    groups = np.repeat(np.arange(n_groups), per)
    X = rng.normal(size=(n_groups * per, 9))
    X += rng.normal(scale=0.3, size=(n_groups, 9))[groups]
    y = 2 * X[:, 0] + X[:, 1] ** 2 + 0.5 * X[:, 2] + rng.normal(scale=0.8, size=len(X))
    return X, y, groups


def clf3_ungrouped(seed=3):
    """Three classes, 150 independent rows, 3 informative of 8 features."""
    rng = np.random.default_rng(seed)
    cls = np.arange(150) % 3
    X = rng.normal(size=(150, 8))
    X[:, 0] += 1.5 * (cls == 1) - 1.5 * (cls == 2)
    X[:, 1] += 1.2 * (cls == 2)
    X[:, 2] += 0.8 * (cls == 0)
    return X, cls
