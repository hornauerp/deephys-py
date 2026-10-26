import numpy as np
import pytest
from sklearn.pipeline import Pipeline

from deephys.ml.models import (
    CLASSIFIERS,
    REGRESSORS,
    MatlabSVR,
    PriorRescaled,
    RFParams,
    make_classifier,
    make_regressor,
    resolve_num_variables,
)

# MATLAB: max(1, round(sqrt(F))) / max(1, round(F/3)), round half away from zero
SQRT_TABLE = {1: 1, 2: 1, 3: 2, 6: 2, 7: 3, 10: 3, 12: 3, 13: 4, 20: 4, 30: 5, 50: 7, 100: 10,
              200: 14, 400: 20}
THIRD_TABLE = {1: 1, 2: 1, 4: 1, 5: 2, 7: 2, 8: 3, 10: 3, 11: 4, 30: 10, 100: 33, 101: 34}


@pytest.mark.parametrize("f,expected", SQRT_TABLE.items())
def test_num_variables_classification(f, expected):
    assert resolve_num_variables("auto", f, "classification") == expected


@pytest.mark.parametrize("f,expected", THIRD_TABLE.items())
def test_num_variables_regression(f, expected):
    assert resolve_num_variables("auto", f, "regression") == expected


def test_num_variables_explicit():
    assert resolve_num_variables("all", 9, "classification") is None
    assert resolve_num_variables(4, 9, "regression") == 4
    assert resolve_num_variables(20, 9, "regression") == 9
    with pytest.raises(ValueError):
        resolve_num_variables("half", 9, "classification")
    with pytest.raises(ValueError):
        resolve_num_variables(0, 9, "classification")


def _toy(n=90, f=9, seed=0):
    rng = np.random.default_rng(seed)
    y = np.arange(n) % 3
    X = rng.normal(size=(n, f))
    X[:, 0] += 2 * y
    return X, y


def test_forest_defaults_follow_deephys():
    rf = make_classifier("rf")
    assert rf.n_estimators == 500
    assert rf.min_samples_leaf == 5
    assert rf.min_samples_split == 10
    assert rf.class_weight is None
    assert make_regressor("rf").n_estimators == 500


def test_forest_fit_resolves_features_after_the_fact():
    X, y = _toy(f=9)
    clf = make_classifier("rf", rf=RFParams(n_estimators=20)).fit(X, y)
    assert clf.max_features == 3  # sqrt(9)
    reg = make_regressor("rf", rf=RFParams(n_estimators=20)).fit(X, X[:, 0])
    assert reg.max_features == 3  # 9 / 3
    X2 = X[:, :4]
    assert make_classifier("rf", rf=RFParams(n_estimators=5)).fit(X2, y).max_features == 2
    # parameters are not changed by fitting, so clones start fresh
    assert clf.min_samples_leaf == 5 and clf.min_weight_fraction_leaf == 0.0


def test_forest_parameter_overrides():
    est = make_classifier("rf", rf=RFParams(n_estimators=7, min_leaf_size=1, min_parent_size=2,
                                            num_variables="all"))
    assert (est.n_estimators, est.min_samples_leaf, est.min_samples_split) == (7, 1, 2)
    X, y = _toy()
    assert est.fit(X, y).max_features is None


def test_leaf_size_counts_bootstrap_draws():
    X, y = _toy(n=60)
    est = make_regressor("rf", rf=RFParams(n_estimators=10)).fit(X, X[:, 0])
    tree = est.estimators_[0].tree_
    leaves = tree.children_left == -1
    # every leaf holds at least MinLeafSize bootstrap draws (weighted count)
    assert tree.weighted_n_node_samples[leaves].min() >= 5 - 1e-9


def test_uniform_prior_settings():
    assert make_classifier("rf", prior="uniform").class_weight == "balanced"
    assert make_classifier("svm", prior="uniform")[-1].class_weight == "balanced"
    assert isinstance(make_classifier("knn", prior="uniform")[-1], PriorRescaled)
    assert isinstance(make_classifier("nb", prior="uniform")[-1], PriorRescaled)
    with pytest.raises(ValueError):
        make_classifier("rf", prior="flat")


def test_prior_rescaled_posteriors():
    class Stub:
        def predict_proba(self, X):
            return np.tile([0.6, 0.4], (len(X), 1))

    m = PriorRescaled(None)
    m.estimator_, m.classes_, m.empirical_ = Stub(), np.array([0, 1]), np.array([0.75, 0.25])
    X = np.zeros((4, 1))
    # 0.6 / 0.75 = 0.8 and 0.4 / 0.25 = 1.6, renormalised
    np.testing.assert_allclose(m.predict_proba(X), np.tile([1 / 3, 2 / 3], (4, 1)))
    assert (m.predict(X) == 1).all()


def test_prior_rescaled_fit_on_real_estimator():
    from sklearn.naive_bayes import GaussianNB
    rng = np.random.default_rng(0)
    y = np.r_[np.zeros(90, int), np.ones(10, int)]
    X = rng.normal(size=(100, 2)) + y[:, None] * 0.5
    emp = GaussianNB().fit(X, y).predict_proba(X)[:, 1]
    uni = PriorRescaled(GaussianNB()).fit(X, y).predict_proba(X)[:, 1]
    assert (uni > emp).all()
    np.testing.assert_allclose(PriorRescaled(GaussianNB()).fit(X, y).predict_proba(X).sum(1), 1)


def test_matlab_svr_uses_iqr_scaling():
    rng = np.random.default_rng(1)
    X = rng.normal(size=(60, 3))
    y = 5 * X[:, 0] + rng.normal(size=60)
    iqr = np.subtract(*np.percentile(y, [75, 25]))
    m = MatlabSVR().fit(X, y)
    assert m.estimator_.kernel == "linear"
    assert m.estimator_.C == pytest.approx(iqr / 1.349)
    assert m.estimator_.epsilon == pytest.approx(iqr / 13.49)
    const = MatlabSVR().fit(X, np.full(60, 3.0))
    assert (const.estimator_.C, const.estimator_.epsilon) == (1.0, 0.1)


def test_matlab_defaults_for_svm_and_knn():
    svm = make_classifier("svm")[-1]
    assert (svm.kernel, svm.C) == ("linear", 1.0)
    assert make_classifier("svm", kernel="rbf")[-1].gamma == 1.0  # KernelScale 1
    assert make_classifier("knn")[-1].n_neighbors == 1
    knn = make_regressor("knn")[-1]
    assert (knn.n_neighbors, knn.weights) == (5, "distance")


@pytest.mark.parametrize("alg", CLASSIFIERS)
def test_every_classifier_fits_and_tolerates_nan(alg):
    X, y = _toy()
    X = X.copy()
    X[::7, 1] = np.nan
    est = make_classifier(alg, rf=RFParams(n_estimators=20))
    est.fit(X, y)
    assert (est.predict(X) == y).mean() > 0.6
    assert np.isfinite(est.predict(X)).all()


@pytest.mark.parametrize("alg", REGRESSORS)
def test_every_regressor_fits_and_tolerates_nan(alg):
    X, y = _toy()
    t = X[:, 0] * 2.0
    X = X.copy()
    X[::7, 1] = np.nan
    est = make_regressor(alg, rf=RFParams(n_estimators=20))
    est.fit(X, t)
    assert np.corrcoef(est.predict(X), t)[0, 1] > 0.8


def test_non_forest_models_start_with_an_imputer():
    for alg in ("svm", "knn", "nb", "linear"):
        est = make_classifier(alg)
        assert isinstance(est, Pipeline) and est.steps[0][0] == "impute"
    assert not isinstance(make_classifier("rf"), Pipeline)


def test_unknown_algorithm():
    with pytest.raises(ValueError):
        make_classifier("cnn")
    with pytest.raises(ValueError):
        make_regressor("nb")
