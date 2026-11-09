"""External transfer, cut-off inference and evaluation (data/composition_reference.mat)."""

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import scipy.io as sio

from deephys.celltype import external as ext

REF = Path(__file__).parent / "data" / "composition_reference.mat"


@pytest.fixture(scope="module")
def ref():
    d = sio.loadmat(REF, squeeze_me=True, struct_as_record=False)
    return SimpleNamespace(**{k: x for k, x in d.items() if not k.startswith('__')})


def v(a):
    return np.atleast_1d(np.asarray(a, float)).ravel()


def test_cutoff_bimodal_matches_matlab(ref):
    # MATLAB uses 20 random replicates; the global optimum agrees to EM tolerance
    r = ref.cut_bi
    t, info = ext.infer_external_cutoff(v(r.p))
    assert info["bimodal"] and bool(r.bimodal)
    np.testing.assert_allclose(info["dBIC"], float(r.dBIC), rtol=1e-4)
    np.testing.assert_allclose(info["inhibitory_share"], float(r.share), atol=1e-3)
    np.testing.assert_allclose(t, float(r.t), atol=2e-3)


def test_cutoff_unimodal_matches_matlab(ref):
    r = ref.cut_uni
    t, info = ext.infer_external_cutoff(v(r.p))
    np.testing.assert_allclose(info["dBIC"], float(r.dBIC), rtol=1e-3, atol=0.05)
    assert info["bimodal"] == bool(r.bimodal) and t == float(r.t) == 0.5


def test_cutoff_separates_shifted_mixture():
    rng = np.random.default_rng(3)
    x = np.r_[rng.normal(-3.5, 0.7, 400), rng.normal(0.2, 0.7, 150)]
    p = 1 / (1 + np.exp(-x))
    t, info = ext.infer_external_cutoff(p)
    assert info["bimodal"] and 0.02 < t < 0.45
    pred = p > t
    assert pred[400:].mean() > 0.95 and pred[:400].mean() < 0.05
    assert info["inhibitory_share"] == pytest.approx(150 / 550, abs=0.05)


def test_cutoff_too_few_units():
    t, info = ext.infer_external_cutoff(np.linspace(0.1, 0.9, 10))
    assert t == 0.5 and info["method"].startswith("fixed")


def test_evaluate_labels_matches_matlab(ref):
    r = ref.eval
    s = ext.evaluate_labels(v(r.yp), v(r.yt))
    assert s["accuracy"] == pytest.approx(float(r.accuracy), rel=1e-12)
    np.testing.assert_array_equal(s["confusionMatrix"], np.asarray(r.cm))
    np.testing.assert_allclose(s["perClassAccuracy"], v(r.per), rtol=1e-12)
    assert s["nValid"] == int(r.nValid) and s["nExcluded"] == int(r.nExcluded)
    assert s["balancedAccuracy"] == pytest.approx(np.mean(v(r.per)))
    with pytest.raises(ValueError):
        ext.evaluate_labels([1, 2], [1])


def _knn_graph(X, k=8):
    d = np.linalg.norm(X[:, None] - X[None], axis=2)
    np.fill_diagonal(d, np.inf)
    G = np.zeros_like(d)
    nn = np.argsort(d, axis=1)[:, :k]
    G[np.arange(len(X))[:, None], nn] = 1.0
    return np.maximum(G, G.T)


def test_classify_external_transfers_labels():
    rng = np.random.default_rng(4)
    y = np.r_[np.ones(150), 2 * np.ones(150)]
    X = rng.normal(size=(300, 4)) + (y[:, None] - 1.5) * [4, 0, 0, 0]
    ye = np.r_[np.ones(60), 2 * np.ones(40)]
    Xe = rng.normal(size=(100, 4)) + (ye[:, None] - 1.5) * [4, 0, 0, 0]
    seeds = np.where(rng.random(300) < 0.3, y, np.nan)
    out = ext.classify_external(X, seeds, Xe, _knn_graph)
    assert ext.evaluate_labels(out["labels"], ye)["accuracy"] > 0.95
    assert out["cutoff"] == 0.5 and out["n_unreached"] == 0
    auto = ext.classify_external(X, seeds, Xe, _knn_graph, cutoff="auto")
    assert 0 < auto["cutoff"] < 1
    assert ext.evaluate_labels(auto["labels"], ye)["accuracy"] > 0.95
    with pytest.raises(ValueError):
        ext.classify_external(X, seeds, Xe, _knn_graph, cutoff=1.5)


def test_unreached_external_units_are_nan():
    G = np.zeros((6, 6))
    G[0, 1] = G[1, 0] = G[1, 2] = G[2, 1] = 1
    G[3, 0] = G[0, 3] = 1
    G[4, 5] = G[5, 4] = 1
    out = ext.classify_external_graph(G, 3, [0, 2], [1, 2])
    assert not np.isnan(out["labels"][0])
    assert np.isnan(out["labels"][1:]).all() and out["n_unreached"] == 2


def test_knn_transfer_weights_by_inverse_distance():
    X = np.array([[0.0], [1.0], [3.0], [10.0]])
    p = np.array([0.0, 1.0, np.nan, 1.0])  # the unclassified unit is left out
    out = ext.classify_external_knn(X, p, np.array([[0.5], [0.25]]), k=2)
    # 0.5: distances 0.5 and 0.5 -> 0.5; 0.25: weights 4 (p 0) and 4/3 (p 1) -> 0.25
    np.testing.assert_allclose(out["probability"][:, 1], [0.5, 0.25])
    np.testing.assert_allclose(out["probability"].sum(axis=1), 1.0)
    assert out["labels"].tolist() == [1.0, 1.0] and out["n_unreached"] == 0
    none = ext.classify_external_knn(X, np.full(4, np.nan), np.array([[0.5]]), cutoff="auto")
    assert np.isnan(none["labels"]).all() and none["n_unreached"] == 1


def test_knn_transfer_is_not_pulled_by_an_external_cluster():
    # external units from another preparation: shifted away from the training data and much
    # closer to each other, so in the joint graph they connect mostly among themselves
    rng = np.random.default_rng(7)
    y = np.r_[np.ones(200), 2 * np.ones(200)]
    X = rng.normal(size=(400, 3)) * [1, 0.3, 0.3] + (y[:, None] - 1.5) * [4, 0, 0]
    p = (y == 2).astype(float)
    ye = np.r_[np.ones(80), 2 * np.ones(20)]
    Xe = rng.normal(size=(100, 3)) * 0.3 + (ye[:, None] - 1.5) * [4, 0, 0] + [0, 3, 0]
    seeds = np.where(rng.random(400) < 0.3, y, np.nan)
    prop = ext.classify_external(X, seeds, Xe, lambda Z: _knn_graph(Z, 10))
    knn = ext.classify_external_knn(X, p, Xe, k=10)
    assert prop["n_unreached"] == 100  # in the joint graph the external cluster is an island
    assert ext.evaluate_labels(knn["labels"], ye)["balancedAccuracy"] > 0.95
    assert np.median(knn["probability"][ye == 2, 1]) > 0.9 > 0.1 > np.median(knn["probability"][ye == 1, 1])


def test_classify_external_units_both_methods():
    rng = np.random.default_rng(3)
    y = np.r_[np.ones(100), 2 * np.ones(100)]
    X = rng.normal(size=(200, 3)) + (y[:, None] - 1.5) * [5, 0, 0]
    X[5] = np.nan  # a training unit without features is ignored
    role = np.where(rng.random(200) < 0.3, np.where(y == 2, "inhibitory_seed", "excitatory_seed"), "")
    import pandas as pd
    result = SimpleNamespace(features=SimpleNamespace(X=X), params=SimpleNamespace(n_neighbors=8),
                             units=pd.DataFrame({"p_inhibitory": (y == 2).astype(float), "seed": role}))
    ye = np.r_[np.ones(30), 2 * np.ones(20)]
    Xe = rng.normal(size=(50, 3)) + (ye[:, None] - 1.5) * [5, 0, 0]
    Xe[0] = np.nan  # an external unit without features stays unclassified
    for method in ("knn", "propagation"):
        out = ext.classify_external_units(result, Xe, method=method)
        assert out["method"] == method and out["k"] == 8
        assert out["labels"].shape == (50,) and out["probability"].shape == (50, 2)
        assert np.isnan(out["labels"][0]) and out["n_unreached"] == 1
        assert ext.evaluate_labels(out["labels"], ye)["accuracy"] > 0.95
    with pytest.raises(ValueError, match="method"):
        ext.classify_external_units(result, Xe, method="umap")
