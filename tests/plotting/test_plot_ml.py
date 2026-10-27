"""Plots of the ``deephys.ml`` results on small synthetic data."""

import ml_data
import numpy as np
import pandas as pd
import pytest
from matplotlib.collections import PathCollection
from matplotlib.figure import Figure

from deephys.ml.cluster import cluster, cluster_proportions
from deephys.ml.cv import cross_validate_model
from deephys.ml.models import RFParams, make_classifier, make_regressor
from deephys.ml.reduce import reduce
from deephys.plotting import (plot_cluster_features, plot_cluster_proportions, plot_confusion,
                              plot_embedding, plot_importance, plot_regression)

SMALL = RFParams(n_estimators=30)


@pytest.fixture(scope="module")
def clf():
    X, y, g = ml_data.clf3_grouped()
    names = [f"f{i}" for i in range(X.shape[1])]
    labels = np.array(["a", "b", "c"])[y]
    return cross_validate_model(pd.DataFrame(X, columns=names), labels, g, make_classifier("rf", rf=SMALL),
                                cv=5, seed=0)


@pytest.fixture(scope="module")
def reg():
    X, y, g = ml_data.reg_grouped()
    return cross_validate_model(X, y, g, make_regressor("rf", rf=SMALL), cv=4, seed=0)


@pytest.fixture(scope="module")
def pca():
    X, y = ml_data.clf3_ungrouped()
    return reduce(X, method="PCA"), y


def test_embedding_categorical(pca):
    red, y = pca
    ax = plot_embedding(red, color=y)
    assert len(ax.collections) == 3  # one per level
    assert [t.get_text() for t in ax.get_legend().get_texts()] == ["0", "1", "2"]
    assert ax.get_xlabel().startswith("PCA1 (") and "%" in ax.get_xlabel()
    assert sum(len(c.get_offsets()) for c in ax.collections) == len(y)


def test_embedding_celltype_labels_missing_and_strings(pca):
    red, y = pca
    lab = pd.Series(y % 2 + 1.0)
    lab.iloc[:5] = np.nan
    ax = plot_embedding(red, color=lab)
    texts = [t.get_text() for t in ax.get_legend().get_texts()]
    assert texts == ["Excitatory", "Inhibitory", "NA"]
    assert np.allclose(ax.collections[0].get_facecolor()[0][:3], (0.12, 0.47, 0.71))
    assert plot_embedding(red, color=np.array(["x", "y"])[y % 2]).get_legend() is not None


def test_embedding_continuous_and_existing_ax(pca):
    red, y = pca
    fig = Figure()
    ax = fig.subplots()
    out = plot_embedding(red, color=np.linspace(0, 1, len(y)), ax=ax)
    assert out is ax and len(ax.collections) == 1
    assert len(fig.axes) == 2  # axes + colour bar
    assert ax.get_legend() is None


def test_embedding_no_colour_array_and_errors(pca):
    red, y = pca
    ax = plot_embedding(red.embedding)
    assert len(ax.collections) == 1
    with pytest.raises(ValueError):
        plot_embedding(red, color=y[:-1])
    with pytest.raises(ValueError):
        plot_embedding(red.embedding[:, :1])


def test_confusion(clf):
    ax = plot_confusion(clf)
    assert len(ax.images) == 1 and len(ax.texts) == 9
    assert [t.get_text() for t in ax.get_xticklabels()] == ["a", "b", "c"]
    assert ax.get_title().startswith("Balanced accuracy")
    cm = ax.images[0].get_array()
    assert np.allclose(np.asarray(cm).sum(axis=1), 1.0)
    ax2 = plot_confusion(clf, labels=["x", "y", "z"], normalize=False)
    assert [t.get_text() for t in ax2.get_yticklabels()] == ["x", "y", "z"]
    assert np.asarray(ax2.images[0].get_array()).sum() == len(clf.predictions())
    with pytest.raises(ValueError):
        plot_confusion(clf, labels=["x"])


def test_confusion_existing_ax_and_wrong_task(clf, reg):
    ax = Figure().subplots()
    assert plot_confusion(clf, ax=ax) is ax
    with pytest.raises(ValueError):
        plot_confusion(reg)


def test_importance(clf):
    ax = plot_importance(clf, top=5)
    assert len(ax.patches) == 5
    labels = [t.get_text() for t in ax.get_yticklabels()]
    best = clf.importance_table()["Feature"].iloc[0]
    assert labels[-1] == best  # most important on top
    ax2 = Figure().subplots()
    assert plot_importance(clf, ax=ax2) is ax2


def test_importance_missing():
    X, y, g = ml_data.clf3_grouped()
    res = cross_validate_model(X, y, g, make_classifier("rf", rf=SMALL), cv=3, seed=0, importance=None)
    with pytest.raises(ValueError):
        plot_importance(res)


def test_regression(reg):
    ax = plot_regression(reg)
    assert len(ax.collections) == 1 and len(ax.lines) == 1
    assert len(ax.collections[0].get_offsets()) == len(reg.predictions())
    assert ax.get_title().startswith("R$^2$ = ")
    with pytest.raises(ValueError):
        plot_regression(_clf_result())


def _clf_result():
    X, y = ml_data.clf3_ungrouped()
    return cross_validate_model(X, y, None, make_classifier("rf", rf=SMALL), cv=3, seed=0)


def test_cluster_proportions():
    labels = np.repeat([0, 1, 2], 20)
    rec = np.tile(["r1", "r2", "r3", "r4"], 15)
    prop = cluster_proportions(labels, rec)
    ax = plot_cluster_proportions(prop)
    assert len(ax.patches) == prop.shape[0] * prop.shape[1]
    assert [t.get_text() for t in ax.get_legend().get_texts()] == ["Cluster 0", "Cluster 1",
                                                                   "Cluster 2"]
    ax2 = Figure().subplots()
    out = plot_cluster_proportions(prop, groups=["g1", "g1", "g2", "g2"], ax=ax2)
    assert out is ax2 and len(ax2.patches) == 2 * prop.shape[1]
    tops = {}
    for p in ax2.patches:
        tops[p.get_x()] = tops.get(p.get_x(), 0) + p.get_height()
    assert np.allclose(list(tops.values()), 1.0)
    with pytest.raises(ValueError):
        plot_cluster_proportions(prop, groups=["a"])


def test_cluster_features():
    X, y = ml_data.clf3_ungrouped()
    table = pd.DataFrame(X[:, :5], columns=list("abcde"))
    lab = cluster(X[:, :3], method="kmeans", n_clusters=3).labels
    fig = plot_cluster_features(table, lab, ["a", "b", "c", "d", "e"], ncols=3)
    assert isinstance(fig, Figure)
    shown = [a for a in fig.axes if a.get_visible()]
    assert len(shown) == 5 and len(fig.axes) == 6
    assert all(len(a.patches) == 3 for a in shown)  # three boxes per panel
    assert [a.get_title() for a in shown] == list("abcde")
    own = Figure()
    assert plot_cluster_features(table, lab, ["a"], fig=own) is own
    with pytest.raises(ValueError):
        plot_cluster_features(table, lab, [])
