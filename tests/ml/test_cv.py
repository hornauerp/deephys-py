import json
from pathlib import Path

import ml_data
import numpy as np
import pytest
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.preprocessing import StandardScaler

from deephys.ml.cv import (
    GroupedCV,
    assign_folds,
    auc_score,
    balanced_accuracy,
    classification_metrics,
    cross_validate_model,
    label_permuter,
    macro_scores,
    permutation_test,
    regression_metrics,
)
from deephys.ml.models import RFParams, make_classifier, make_regressor

SMALL = RFParams(n_estimators=40)
REFERENCE = json.loads((Path(__file__).parent / "data" / "matlab_reference.json").read_text())


class GroupCenter(TransformerMixin, BaseEstimator):
    """Group-aware stand-in normaliser: subtract the group mean (own mean for new groups)."""

    fit_rows: list = []

    def fit(self, X, y=None, groups=None):
        g = np.asarray(groups)
        GroupCenter.fit_rows.append(len(X))
        self.means_ = {k: X[g == k].mean(0) for k in np.unique(g)}
        return self

    def fit_transform(self, X, y=None, groups=None):
        return self.fit(X, y, groups).transform(X, groups)

    def transform(self, X, groups=None):
        g = np.asarray(groups)
        out = np.array(X, float)
        for k in np.unique(g):
            out[g == k] -= self.means_.get(k, X[g == k].mean(0))
        return out


# --- fold assignment ---------------------------------------------------------


def test_assign_folds_balances_strata_and_folds():
    strata = np.repeat([0, 1, 2], [23, 14, 8])
    f = assign_folds(strata, 5, np.random.default_rng(0))
    counts = np.array([[np.sum((f == k) & (strata == s)) for k in range(5)] for s in range(3)])
    assert (counts.max(1) - counts.min(1) <= 1).all()
    assert np.ptp(counts.sum(0)) <= 1


def test_grouped_cv_keeps_groups_together_and_covers_all():
    groups = np.repeat(np.arange(17), 4)
    cv = GroupedCV(groups, 5, seed=3)
    seen = np.zeros(len(groups), int)
    for tr, te in cv.split():
        assert not set(groups[tr]) & set(groups[te])
        seen[te] += 1
    assert (seen == 1).all()
    sizes = np.bincount(cv.group_fold)
    assert np.ptp(sizes) <= 1


def test_grouped_cv_stratifies_on_dominant_class():
    groups = np.repeat(np.arange(20), 3)
    cls = np.repeat(np.r_[np.zeros(12, int), np.ones(8, int)], 3)
    cv = GroupedCV(groups, 4, y=cls, seed=1)
    ones = [np.unique(groups[te][cls[te] == 1]).size for _, te in cv.split()]
    assert ones == [2, 2, 2, 2]
    # a minority of rows in a group does not change its stratum
    mixed = cls.copy()
    mixed[0] = 1  # group 0 stays class 0 (2 of 3 rows)
    f1 = GroupedCV(groups, 4, y=mixed, seed=1).group_fold
    f0 = GroupedCV(groups, 4, y=cls, seed=1).group_fold
    np.testing.assert_array_equal(f0, f1)


def test_grouped_cv_seed_and_reductions():
    groups = np.repeat(np.arange(10), 2)
    a = GroupedCV(groups, 5, seed=4).group_fold
    np.testing.assert_array_equal(a, GroupedCV(groups, 5, seed=4).group_fold)
    assert not np.array_equal(a, GroupedCV(groups, 5, seed=5).group_fold)
    assert GroupedCV(groups, -1).n_splits == 10
    with pytest.warns(UserWarning, match="reducing to 10"):
        assert GroupedCV(groups, 25).n_splits == 10
    d = GroupedCV(groups, 5).describe()
    assert d["NumGroups"] == 10 and d["NumObjects"] == 20 and d["MinGroupSize"] == 2


def test_group_labels_may_be_strings():
    groups = np.repeat(["a", "b", "c", "d"], 3)
    tr, te = next(iter(GroupedCV(groups, 2, seed=0).split()))
    assert not set(groups[tr]) & set(groups[te])


# --- metric formulas (exact) -------------------------------------------------


def test_classification_metrics_exact():
    y = np.array([0, 0, 1, 1, 2])
    p = np.array([0, 1, 1, 1, 0])
    m = classification_metrics(y, p, 3)
    assert m["Accuracy"] == pytest.approx(3 / 5)
    assert m["Precision"] == pytest.approx((0.5 + 2 / 3 + 0) / 3)
    assert m["Recall"] == pytest.approx((0.5 + 1 + 0) / 3)
    assert m["F1_score"] == pytest.approx((0.5 + 0.8 + 0) / 3)
    np.testing.assert_array_equal(m["ConfusionMatrix"], [[1, 1, 0], [0, 2, 0], [1, 0, 0]])
    assert balanced_accuracy(y, p) == pytest.approx(0.5)
    assert macro_scores(p, y)[2] == pytest.approx(m["F1_score"])


def test_balanced_accuracy_ignores_absent_classes():
    assert balanced_accuracy([0, 0, 1], [0, 1, 1]) == pytest.approx(0.75)
    assert balanced_accuracy([0, 0, 1], [0, 0, 2]) == pytest.approx(0.5)


def test_regression_metrics_exact():
    y = np.array([1.0, 2, 3, 4])
    p = np.array([1.5, 2, 2, 5])
    m = regression_metrics(y, p)
    assert m["MSE"] == pytest.approx(0.5625)
    assert m["RMSE"] == pytest.approx(0.75)
    assert m["MAE"] == pytest.approx(0.625)
    assert m["R2"] == pytest.approx(0.55)
    assert m["Correlation"] == pytest.approx(np.corrcoef(p, y)[0, 1])
    assert np.isnan(regression_metrics(np.ones(4), p)["R2"])


def test_auc_binary_and_multiclass():
    y = np.array([0, 0, 1, 1])
    s = np.column_stack([1 - np.array([0.1, 0.4, 0.35, 0.8]), [0.1, 0.4, 0.35, 0.8]])
    assert auc_score(y, s) == pytest.approx(0.75)
    y3 = np.array([0, 1, 2, 0, 1, 2])
    perfect = np.eye(3)[y3]
    assert auc_score(y3, perfect) == pytest.approx(1.0)
    assert auc_score(y3, 1 - perfect) == pytest.approx(0.0)


# --- engine ------------------------------------------------------------------


def test_engine_group_integrity_and_summary_consistency():
    X, y, g = ml_data.clf3_grouped()
    res = cross_validate_model(X, y.astype(str), g, make_classifier("rf", rf=SMALL), seed=1,
                               n_repeats=2)
    assert res.task == "classification" and list(res.classes) == ["0", "1", "2"]
    assert len(res.folds) == 10
    for r in range(2):
        folds = [f for f in res.folds if f.repeat == r]
        rows = np.concatenate([f.test_index for f in folds])
        assert sorted(rows) == list(range(len(y)))
        owner = {}
        for f in folds:
            for gid in np.unique(g[f.test_index]):
                assert owner.setdefault(gid, f.fold) == f.fold  # culture in one test fold
    assert res.folds[0].test_index.tolist() != res.folds[5].test_index.tolist()  # new partition
    pred = res.predictions()
    assert set(pred.columns) >= {"Repeat", "Fold", "Row", "y_true", "y_pred", "Score_1", "Score_3"}
    r0 = pred[pred.Repeat == 0]
    s = res.repeat_summaries()[0]
    assert s["balanced_accuracy"] == pytest.approx(
        balanced_accuracy(r0.y_true.astype(int), r0.y_pred.astype(int)))
    fm = res.fold_metrics()
    assert s["mean_accuracy"] == pytest.approx(fm[fm.Repeat == 0].Accuracy.mean())
    assert s["std_accuracy"] == pytest.approx(fm[fm.Repeat == 0].Accuracy.std(ddof=1))
    assert res.summary()["confusion_matrix"].sum() == 2 * len(y)
    assert 0.4 < res.summary()["balanced_accuracy"] <= 1 and 0.5 < res.summary()["AUC"] <= 1


def test_engine_seed_reproducible_and_stratified_folds():
    X, y, g = ml_data.clf3_grouped()
    est = make_classifier("rf", rf=SMALL, random_state=0)
    a = cross_validate_model(X, y, g, est, seed=7, importance=None)
    b = cross_validate_model(X, y, g, est, seed=7, importance=None)
    np.testing.assert_array_equal(a.predictions().y_pred, b.predictions().y_pred)
    classes_per_fold = [np.bincount(y[f.test_index], minlength=3) for f in a.folds]
    # 30 cultures, 10 per class: each of the 5 folds gets 2 cultures of each class
    assert all((c == 10).all() for c in classes_per_fold)


def test_ungrouped_cv_is_stratified_on_labels():
    X, y = ml_data.clf3_ungrouped()
    res = cross_validate_model(X, y, None, make_classifier("svm"), seed=0, importance=None)
    counts = np.array([np.bincount(y[f.test_index], minlength=3) for f in res.folds])
    assert (counts == 10).all()


def test_leave_one_group_out_and_loo():
    X, y, g = ml_data.clf3_grouped()
    keep = g < 6
    res = cross_validate_model(X[keep], y[keep], g[keep], make_classifier("nb"), cv=-1, seed=0)
    assert len(res.folds) == 6
    res = cross_validate_model(X[:30], y[:30], None, make_classifier("nb"), cv=-1, seed=0)
    assert len(res.folds) == 30


def test_regression_needs_groups_for_leave_group_out():
    X, y, g = ml_data.reg_grouped()
    with pytest.raises(ValueError, match="requires groups"):
        cross_validate_model(X, y, None, make_regressor("linear"), cv=-1)


def test_regression_result_fields():
    X, y, g = ml_data.reg_grouped()
    res = cross_validate_model(X, y, g, make_regressor("rf", rf=SMALL), seed=2)
    assert res.task == "regression"
    s = res.summary()
    assert set(s) >= {"mean_MSE", "mean_R2", "mean_Correlation", "R2_pooled", "RMSE", "MAE"}
    yt = res.predictions().y_true.to_numpy()
    yp = res.predictions().y_pred.to_numpy()
    assert s["R2_pooled"] == pytest.approx(1 - np.sum((yp - yt) ** 2) / np.sum((yt - yt.mean()) ** 2))
    assert set(res.fold_metrics().columns) >= {"MSE", "RMSE", "MAE", "R2", "Correlation",
                                               "mse_train", "train_score"}
    assert s["R2_pooled"] > 0.2


def test_missing_targets_are_dropped_with_warning():
    X, y, g = ml_data.reg_grouped()
    y = y.copy()
    y[:3] = np.nan
    with pytest.warns(UserWarning, match="3 of"):
        res = cross_validate_model(X, y, g, make_regressor("linear"), seed=0)
    assert len(res.predictions()) == len(y) - 3


def test_dataframe_input_names_features():
    import pandas as pd
    X, y = ml_data.clf3_ungrouped()
    df = pd.DataFrame(X, columns=[f"f{i}" for i in range(8)])
    res = cross_validate_model(df, y, None, make_classifier("rf", rf=SMALL), seed=0)
    assert set(res.importance_table().Feature) == set(df.columns)


# --- normaliser routing ------------------------------------------------------


def _plate_data(seed=0):
    rng = np.random.default_rng(seed)
    n = 240
    y = np.arange(n) % 2
    cultures = np.repeat(np.arange(24), 10)
    plate = (np.arange(n) // 2) % 4
    X = rng.normal(size=(n, 3))
    X[:, 0] += 3 * y
    X += rng.normal(scale=8, size=(4, 3))[plate]  # plate offsets swamp the signal
    return X, y, cultures, plate


def test_normaliser_is_fitted_inside_each_training_fold_with_routed_groups():
    X, y, cultures, plate = _plate_data()
    GroupCenter.fit_rows = []
    kw = dict(cv=4, seed=0, importance=None)
    res = cross_validate_model(X, y, cultures, make_classifier("linear"),
                               normalizer=GroupCenter(), norm_groups=plate, **kw)
    plain = cross_validate_model(X, y, cultures, make_classifier("linear"), **kw)
    n_train = sorted(len(X) - len(f.test_index) for f in res.folds)
    assert sorted(GroupCenter.fit_rows) == n_train
    assert res.summary()["mean_accuracy"] > 0.85
    assert plain.summary()["mean_accuracy"] < res.summary()["mean_accuracy"] - 0.15


def test_norm_groups_default_to_cv_groups():
    X, y, cultures, plate = _plate_data()
    GroupCenter.fit_rows = []
    cross_validate_model(X, y, cultures, make_classifier("linear"), normalizer=GroupCenter(),
                         cv=3, seed=0, importance=None)
    assert len(GroupCenter.fit_rows) == 3


def test_group_free_normaliser():
    X, y, g = ml_data.clf3_grouped()
    res = cross_validate_model(X, y, g, make_classifier("knn"), normalizer=StandardScaler(),
                               norm_groups=None, seed=0)
    assert res.summary()["mean_accuracy"] > 0.4


def test_routing_config_is_scoped():
    import sklearn
    X, y, g = ml_data.clf3_grouped()
    cross_validate_model(X, y, g, make_classifier("svm"), normalizer=GroupCenter(), seed=0)
    assert sklearn.get_config()["enable_metadata_routing"] is False


# --- permutation test --------------------------------------------------------


def test_label_permuter_schemes():
    rng = np.random.default_rng(0)
    groups = np.repeat(np.arange(8), 3)
    y = np.repeat([0, 1, 0, 1, 1, 0, 2, 2], 3)
    fn, scheme = label_permuter(y, groups, rng)
    assert scheme == "group"
    for _ in range(5):
        yp = fn()
        assert all(len(set(yp[groups == k])) == 1 for k in range(8))
        assert sorted(yp) == sorted(y)
    mixed = np.tile([0, 1, 2], 8)
    fn, scheme = label_permuter(mixed, groups, rng)
    assert scheme == "within-group"
    assert all(sorted(fn()[groups == k]) == [0, 1, 2] for k in range(8))
    fn, scheme = label_permuter(mixed, None, rng)
    assert scheme == "observation" and sorted(fn()) == sorted(mixed)


def test_permutation_p_value_formula_and_null():
    X, y, g = ml_data.clf3_grouped()
    res = cross_validate_model(X, y, g, make_classifier("svm"), seed=3, n_permutations=19,
                               importance=None)
    perm = res.permutation
    assert perm.scheme == "group" and perm.statistic == "balanced_accuracy"
    assert perm.observed == pytest.approx(res.summary()["balanced_accuracy"])
    assert len(perm.null) == 19
    assert perm.p_value == pytest.approx((1 + np.sum(perm.null >= perm.observed)) / 20)
    assert perm.p_value >= 1 / 20
    # grouped null is centred on chance with 3 classes
    assert abs(perm.null.mean() - 1 / 3) < 0.1


def test_permutation_detects_signal_and_not_noise():
    X, y, g = ml_data.clf3_grouped()
    signal = permutation_test(X, y, g, make_classifier("svm"), seed=1, n_permutations=39)
    assert signal.p_value <= 0.05
    rng = np.random.default_rng(5)
    noise = permutation_test(rng.normal(size=X.shape), y, g, make_classifier("svm"), seed=1,
                             n_permutations=39)
    assert noise.p_value > 0.1


def test_permutation_regression_uses_pooled_r2():
    X, y, g = ml_data.reg_grouped()
    perm = permutation_test(X, y, g, make_regressor("linear"), seed=2, n_permutations=19)
    assert perm.statistic == "R2_pooled" and perm.scheme == "within-group"
    assert perm.p_value == pytest.approx(1 / 20)
    assert (perm.null < perm.observed).all()


def test_permutation_is_reproducible_with_seed():
    X, y, g = ml_data.clf3_grouped()
    a = permutation_test(X, y, g, make_classifier("knn"), seed=4, n_permutations=8)
    b = permutation_test(X, y, g, make_classifier("knn"), seed=4, n_permutations=8, n_jobs=2)
    np.testing.assert_allclose(a.null, b.null)


# --- importance wiring -------------------------------------------------------


def test_importance_method_follows_grouping():
    X, y, g = ml_data.clf3_grouped()
    est = make_classifier("rf", rf=SMALL)
    grouped = cross_validate_model(X, y, g, est, seed=0)
    ungrouped = cross_validate_model(X, y, None, est, seed=0)
    for res in (grouped, ungrouped):
        t = res.importance_table()
        assert list(t.columns) == ["Feature", "MeanImportance", "StdImportance",
                                   "MinImportance", "MaxImportance"]
        assert len(t) == 8 and t.MeanImportance.is_monotonic_decreasing
    assert cross_validate_model(X, y, g, make_classifier("svm"), seed=0).importance_table().empty
    with pytest.raises(ValueError, match="random forest"):
        cross_validate_model(X, y, g, make_classifier("svm"), importance="oob")
    held = cross_validate_model(X, y, g, make_classifier("svm"), importance="test", seed=0)
    assert len(held.importance_table()) == 8


def test_oob_importance_rewards_culture_fingerprints_heldout_does_not():
    rng = np.random.default_rng(0)
    n_groups, per = 30, 8
    g = np.repeat(np.arange(n_groups), per)
    y = (rng.random(n_groups) < 0.5).astype(int)[g]  # label is random per culture
    X = rng.normal(size=(len(g), 4))
    X[:, 0] = rng.normal(scale=3, size=n_groups)[g] + 0.1 * rng.normal(size=len(g))
    est = make_classifier("rf", rf=SMALL)
    oob = cross_validate_model(X, y, g, est, seed=0, importance="oob").importance_table()
    held = cross_validate_model(X, y, g, est, seed=0, importance="test").importance_table()
    top_oob = oob.set_index("Feature").MeanImportance
    assert top_oob.idxmax() == "x0" and top_oob["x0"] > 1.0
    assert held.set_index("Feature").MeanImportance["x0"] < 0.5 * top_oob["x0"]


# --- statistical parity with MATLAB Classifier / Regressor ---------------------------


def _z(py, matlab):
    py, matlab = np.asarray(py), np.asarray(matlab)
    se = np.sqrt(py.var(ddof=1) / len(py) + matlab.var(ddof=1) / len(matlab))
    return (py.mean() - matlab.mean()) / se


def _stat(res, kind):
    return res.summary()["balanced_accuracy" if kind == "clf" else "R2_pooled"]


def _runs(key, data, estimator, seeds, kind, scale=False):
    X, y, g = data
    kw = dict(normalizer=StandardScaler(), norm_groups=None) if scale else {}
    return [_stat(cross_validate_model(X, y, g, estimator, seed=s, importance=None, **kw), kind)
            for s in seeds]


# MATLAB standardises features globally before every model; scale-sensitive models need it too
PARITY_FAST = [
    ("A_svm", ml_data.clf3_grouped, lambda: make_classifier("svm"), "clf"),
    ("A_knn", ml_data.clf3_grouped, lambda: make_classifier("knn"), "clf"),
    ("D_svm_uni", ml_data.clf2_imbalanced, lambda: make_classifier("svm", prior="uniform"), "clf"),
    ("C_svm", ml_data.reg_grouped, lambda: make_regressor("svm"), "reg"),
    ("C_knn", ml_data.reg_grouped, lambda: make_regressor("knn"), "reg"),
]
PARITY_RF = [
    ("A_rf", ml_data.clf3_grouped, lambda: make_classifier("rf", n_jobs=-1), "clf"),
    ("D_rf_emp", ml_data.clf2_imbalanced, lambda: make_classifier("rf", n_jobs=-1), "clf"),
    ("D_rf_uni", ml_data.clf2_imbalanced,
     lambda: make_classifier("rf", prior="uniform", n_jobs=-1), "clf"),
    ("C_rf", ml_data.reg_grouped, lambda: make_regressor("rf", n_jobs=-1), "reg"),
]


def _check_parity(key, data_fn, est_fn, kind, n_seeds, scale):
    py = _runs(key, data_fn(), est_fn(), range(1, n_seeds + 1), kind, scale)
    matlab = np.asarray(REFERENCE[key])[:, 0]
    diff = np.mean(py) - matlab.mean()
    assert abs(diff) < 0.04, (key, diff)
    assert abs(_z(py, matlab)) < 3, (key, _z(py, matlab))


@pytest.mark.golden
@pytest.mark.parametrize("key,data_fn,est_fn,kind", PARITY_FAST, ids=[p[0] for p in PARITY_FAST])
def test_matlab_parity_scale_sensitive_models(key, data_fn, est_fn, kind):
    _check_parity(key, data_fn, est_fn, kind, 20, True)


@pytest.mark.golden
@pytest.mark.parametrize("key,data_fn,est_fn,kind", PARITY_RF, ids=[p[0] for p in PARITY_RF])
def test_matlab_parity_random_forest(key, data_fn, est_fn, kind):
    _check_parity(key, data_fn, est_fn, kind, 8, False)


@pytest.mark.golden
def test_matlab_parity_importance_ranks():
    from scipy.stats import spearmanr
    names = [f"x{i}" for i in range(8)]

    def mean_importance(X, y, g, method):
        runs = [cross_validate_model(X, y, g, make_classifier("rf", n_jobs=-1), seed=s,
                                     importance=method)
                .importance_table().set_index("Feature").MeanImportance.reindex(names).to_numpy()
                for s in range(1, 6)]
        return np.mean(runs, axis=0)

    X, y = ml_data.clf3_ungrouped()
    oob = mean_importance(X, y, None, "oob")
    ref = np.mean(REFERENCE["imp_oob"], axis=0)
    assert spearmanr(oob, ref)[0] > 0.8
    assert set(np.argsort(oob)[-3:]) == set(np.argsort(ref)[-3:])

    X, y, g = ml_data.clf3_grouped()
    held = mean_importance(X, y, g, "test")
    ref = np.mean(REFERENCE["imp_test"], axis=0)
    assert spearmanr(held, ref)[0] > 0.8
    assert set(np.argsort(held)[-2:]) == set(np.argsort(ref)[-2:])
