import numpy as np
import pytest

from deephys.ml.importance import heldout_permutation_importance, oob_permutation_importance
from deephys.ml.models import RFParams, make_classifier, make_regressor

SMALL = RFParams(n_estimators=100, min_leaf_size=1, min_parent_size=2)


def _clf_data(n=200, seed=0):
    rng = np.random.default_rng(seed)
    y = rng.integers(0, 2, n)
    X = rng.normal(size=(n, 5))
    X[:, 1] += 2.5 * y
    X[:, 3] += 1.0 * y
    return X, y


def test_oob_importance_ranks_informative_features_classification():
    X, y = _clf_data()
    forest = make_classifier("rf", rf=SMALL, random_state=0).fit(X, y)
    imp = oob_permutation_importance(forest, X, y, seed=0)
    assert imp.shape == (5,)
    assert imp.argmax() == 1
    assert imp[1] > imp[3] > max(imp[[0, 2, 4]])
    assert np.abs(imp[[0, 2, 4]]).max() < 1.5


def test_oob_importance_regression():
    rng = np.random.default_rng(1)
    X = rng.normal(size=(200, 4))
    y = 3 * X[:, 2] + 0.2 * rng.normal(size=200)
    forest = make_regressor("rf", rf=SMALL, random_state=0).fit(X, y)
    imp = oob_permutation_importance(forest, X, y, seed=0)
    assert imp.argmax() == 2 and imp[2] > 3 * np.abs(np.delete(imp, 2)).max()


def test_oob_importance_perfectly_predictive_feature():
    # a perfectly predictive binary feature: every tree loses accuracy when it is permuted
    rng = np.random.default_rng(2)
    y = np.tile([0, 1], 60)
    X = np.column_stack([y + 0.01 * rng.normal(size=120), rng.normal(size=120)])
    forest = make_classifier("rf", rf=RFParams(n_estimators=30, min_leaf_size=1,
                                               min_parent_size=2, num_variables="all"),
                             random_state=0).fit(X, y)
    imp = oob_permutation_importance(forest, X, y, seed=3)
    assert imp[0] > 3 and abs(imp[1]) < 1.5


def test_oob_importance_deterministic_with_seed_and_threads():
    X, y = _clf_data()
    forest = make_classifier("rf", rf=SMALL, random_state=0).fit(X, y)
    a = oob_permutation_importance(forest, X, y, seed=5)
    b = oob_permutation_importance(forest, X, y, seed=5, n_jobs=2)
    np.testing.assert_allclose(a, b)
    assert not np.allclose(a, oob_permutation_importance(forest, X, y, seed=6))


def test_oob_importance_zero_when_error_never_changes():
    X, _ = _clf_data()
    y = np.zeros(len(X), int)
    y[0] = 1
    forest = make_classifier("rf", rf=RFParams(n_estimators=20), random_state=0).fit(X, y)
    imp = oob_permutation_importance(forest, X, y, seed=0)
    assert np.isfinite(imp).all() and np.abs(imp).max() < 3


def test_oob_importance_string_labels():
    X, y = _clf_data()
    labels = np.where(y == 1, "mut", "wt")
    forest = make_classifier("rf", rf=SMALL, random_state=0).fit(X, labels)
    assert oob_permutation_importance(forest, X, labels, seed=0).argmax() == 1


def test_heldout_importance_any_model_and_loss_definition():
    X, y = _clf_data(400)
    tr, te = slice(0, 300), slice(300, 400)
    model = make_classifier("svm").fit(X[tr], y[tr])
    imp = heldout_permutation_importance(model, X[te], y[te], seed=0, n_repeats=5)
    assert imp.argmax() == 1 and imp[1] > 0.15

    class Const:
        classes_ = np.array([0, 1])

        def predict(self, X):
            return (X[:, 0] > 0).astype(int)

    # only feature 0 matters to the model; the loss increase is a misclassification rate
    yy = (X[te][:, 0] > 0).astype(int)
    imp = heldout_permutation_importance(Const(), X[te], yy, seed=1)
    assert imp[0] > 0.2 and (imp[1:] == 0).all()


def test_heldout_importance_regression_uses_mse():
    rng = np.random.default_rng(3)
    X = rng.normal(size=(100, 3))
    y = 2 * X[:, 0]

    class Linear:
        def predict(self, X):
            return 2 * X[:, 0]

    imp = heldout_permutation_importance(Linear(), X, y, seed=0, n_repeats=20)
    # E[(2 x_i - 2 x_j)^2] = 8 var for a permuted copy
    assert imp[0] == pytest.approx(8, rel=0.4)
    assert (imp[1:] == 0).all()


def test_heldout_importance_deterministic():
    X, y = _clf_data()
    model = make_classifier("linear").fit(X, y)
    np.testing.assert_allclose(heldout_permutation_importance(model, X, y, seed=2),
                               heldout_permutation_importance(model, X, y, seed=2))
