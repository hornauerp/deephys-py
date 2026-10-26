from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy.io import loadmat
from sklearn.metrics import adjusted_rand_score

from deephys.ml.cluster import (
    cluster,
    cluster_proportions,
    cluster_purity,
    clustered_unit_features,
    resolution_for_n_clusters,
    silhouette_criterion,
)
from deephys.ml.experiment import Experiment
from deephys.ml.reduce import reduce

REF = Path(__file__).parent / "data" / "cluster_reference.mat"


def blobs(n=30, k=4, sep=9.0, seed=0, dim=2):
    rng = np.random.default_rng(seed)
    centres = np.zeros((k, dim))
    centres[:, 0] = sep * (np.arange(k) % 2)
    centres[:, 1] = sep * (np.arange(k) // 2)
    X = np.vstack([c + rng.normal(size=(n, dim)) for c in centres])
    return X, np.repeat(np.arange(k), n)


@pytest.fixture(scope="module")
def ref():
    return loadmat(REF, squeeze_me=True, struct_as_record=False)


# ----------------------------------------------------------- MATLAB reference


def test_silhouette_criterion_matches_evalclusters(ref):
    m = ref["messy"]
    labelings = [m.Y[:, k] for k in range(m.Y.shape[1])]
    crit = silhouette_criterion(m.X, labelings)
    np.testing.assert_allclose(crit, m.crit, atol=1e-10)  # NaN for k = 1 on both sides
    assert int(np.nanargmax(crit)) + 1 == int(m.optimalK)


@pytest.mark.parametrize("k", [2, 3, 4, 5, 6])
def test_hierarchical_matches_clusterdata(ref, k):
    m = ref["messy"]
    res = cluster(m.X, "hierarchical", n_clusters=k)
    assert adjusted_rand_score(res.labels, getattr(m, f"cd{k}")) == pytest.approx(1.0)


def test_cluster_selects_same_k_as_evalclusters(ref):
    m = ref["messy"]
    res = cluster(m.X, "hierarchical")
    assert res.n_clusters == int(m.optimalK)
    np.testing.assert_allclose(res.criterion[1:], m.crit[1:], atol=1e-10)
    assert np.isnan(res.criterion[0]) and res.k_list == list(range(1, 11))


@pytest.mark.parametrize("method", ["kmeans", "hierarchical", "spectral", "gmm"])
def test_methods_agree_with_matlab_on_separated_blobs(ref, method):
    b = ref["blobs"]
    res = cluster(b.X, method, n_clusters=4, seed=0)
    assert adjusted_rand_score(res.labels, b.truth) == pytest.approx(1.0)
    assert adjusted_rand_score(res.labels, getattr(b, "hier" if method == "hierarchical" else method)) == pytest.approx(1.0)


def test_purity_matches_confusionmat(ref):
    p = ref["purity"]
    assert cluster_purity(p.pred, p.gt) == pytest.approx(float(p.value))
    assert float(p.value) == pytest.approx(9 / 12)


# ----------------------------------------------------------------- synthetic


@pytest.mark.parametrize("method", ["kmeans", "hierarchical", "spectral", "gmm"])
def test_methods_recover_blobs_with_fixed_k(method):
    X, y = blobs()
    res = cluster(X, method, n_clusters=4, seed=1)
    assert cluster_purity(res.labels, y) == pytest.approx(1.0)
    assert res.n_clusters == 4 and set(res.labels) == {0, 1, 2, 3}
    assert res.labels[0] == 0  # numbered by first appearance


@pytest.mark.parametrize("method", ["kmeans", "hierarchical", "spectral", "gmm"])
def test_silhouette_picks_the_right_k(method):
    X, y = blobs(k=3, sep=12.0)
    X = X[:, :2]
    res = cluster(X, method, seed=0)
    assert res.n_clusters == 3
    assert cluster_purity(res.labels, y) == pytest.approx(1.0)
    assert int(np.nanargmax(res.criterion)) + 1 == 3


def test_seed_reproducibility():
    X, _ = blobs(sep=3.0)
    for method in ("kmeans", "spectral", "gmm"):
        a = cluster(X, method, n_clusters=4, seed=7).labels
        b = cluster(X, method, n_clusters=4, seed=7).labels
        np.testing.assert_array_equal(a, b)


def test_gmm_needs_more_samples_than_variables():
    with pytest.raises(ValueError, match="more samples"):
        cluster(np.random.default_rng(0).normal(size=(4, 6)), "gmm", n_clusters=2)


def test_nonfinite_input_rejected():
    with pytest.raises(ValueError, match="NaN"):
        cluster(np.array([[0.0, np.nan], [1, 1], [2, 2.0]]), "kmeans", n_clusters=2)


@pytest.mark.parametrize("method", ["louvain", "leiden"])
def test_graph_methods_on_umap_graph(method):
    pytest.importorskip("umap")
    X, y = blobs(n=40, k=3, sep=14.0, dim=5)
    red = reduce(X, "UMAP", seed=0)
    res = cluster(red, method, seed=0)
    assert cluster_purity(res.labels, y) == pytest.approx(1.0)
    assert res.resolution == 1.0 and res.modularity > 0.3
    # a target number of clusters triggers the resolution scan of calculateClusterPurity: it
    # starts at 0.9, so the count found there is reached at once, a smaller one is overshot
    k0 = cluster(red, method, resolution=0.9, seed=0).n_clusters
    res0 = cluster(red, method, n_clusters=k0, seed=0)
    assert res0.n_clusters == k0 and res0.resolution == pytest.approx(0.9)
    labels, r = resolution_for_n_clusters(red.graph, k0, method, seed=0)
    assert labels.max() + 1 == k0 and r >= 0.9
    with pytest.raises(ValueError, match="Could not find"):
        cluster(red, method, n_clusters=1, seed=0)


def test_graph_methods_need_graph_and_exclusive_args():
    with pytest.raises(ValueError, match="graph"):
        cluster(np.zeros((5, 2)), "louvain")
    G = np.ones((6, 6)) - np.eye(6)
    with pytest.raises(ValueError, match="either"):
        cluster(None, "leiden", n_clusters=2, resolution=1.0, graph=G)


# ------------------------------------------------------------------ summaries


def test_purity_edge_cases():
    assert cluster_purity([0, 0, 1, 1], ["a", "a", "b", "b"]) == 1.0
    assert cluster_purity([0, 0, 0, 0], ["a", "a", "b", "b"]) == 0.5
    assert cluster_purity([0, 1, 2, 3], ["a", "a", "b", "b"]) == 1.0  # singletons are pure


def test_proportions_sum_to_one_and_fill_empty_clusters():
    labels = np.array([0, 0, 1, 2, 2, 2, 0, 1])
    rec = np.array(["r1", "r1", "r1", "r2", "r2", "r2", "r2", "r1"])
    p = cluster_proportions(labels, rec, n_clusters=4)
    assert list(p.index) == ["r1", "r2"] and list(p.columns) == [0, 1, 2, 3]
    np.testing.assert_allclose(p.sum(axis=1), 1.0)
    assert p.loc["r1", 0] == 0.5 and p.loc["r1", 1] == 0.5 and p.loc["r2", 0] == 0.25
    assert (p[3] == 0).all()
    assert list(cluster_proportions(labels, rec).columns) == [0, 1, 2]


def test_proportions_ignore_unclustered_units():
    p = cluster_proportions([0, 1, -1, 1], ["a", "a", "a", "b"])
    np.testing.assert_allclose(p.loc["a"], [0.5, 0.5])
    np.testing.assert_allclose(p.loc["b"], [0.0, 1.0])


def _unit_table():
    return pd.DataFrame({
        "recording_id": ["r1", "r1", "r1", "r2", "r2", "r3"],
        "FiringRate": [1.0, 3.0, 10.0, 2.0, 4.0, 7.0],
        "HalfWidth": [0.1, 0.3, np.nan, 0.2, 0.4, 0.5],
    })


def test_clustered_unit_features_shape_naming_and_fill():
    ut = _unit_table()
    labels = np.array([0, 0, 2, 0, 0, 2])  # cluster 1 empty everywhere; r2 has no cluster 2
    cf = clustered_unit_features(ut, labels, ["FiringRate", "HalfWidth"])
    assert list(cf.index) == ["r1", "r2", "r3"]
    assert list(cf.columns) == ["FiringRate_C0", "HalfWidth_C0", "FiringRate_C1", "HalfWidth_C1",
                                "FiringRate_C2", "HalfWidth_C2", "NumUnitClusters"]
    assert cf.loc["r1", "FiringRate_C0"] == 2.0 and cf.loc["r1", "HalfWidth_C0"] == pytest.approx(0.2)
    assert cf.loc["r1", "FiringRate_C2"] == 10.0
    assert np.isnan(cf.loc["r1", "HalfWidth_C2"])  # all values missing stays missing
    assert (cf[["FiringRate_C1", "HalfWidth_C1"]] == 0).all().all()  # empty cluster -> zeros
    assert cf.loc["r2", "FiringRate_C2"] == 0.0 and cf.loc["r3", "FiringRate_C0"] == 0.0
    assert (cf["NumUnitClusters"] == 3).all()


def test_clustered_unit_features_median_n_clusters_and_extra_groups():
    ut = _unit_table()
    cf = clustered_unit_features(ut, [0, 0, 0, 1, 1, 1], ["FiringRate"], agg="median",
                                 n_clusters=4, group_ids=["r3", "r1", "r2", "r9"])
    assert list(cf.index) == ["r3", "r1", "r2", "r9"]
    assert cf.loc["r1", "FiringRate_C0"] == 3.0 and cf.loc["r2", "FiringRate_C1"] == 3.0
    assert (cf.loc["r9"].drop("NumUnitClusters") == 0).all()  # recording without units
    assert (cf["NumUnitClusters"] == 4).all()
    with pytest.raises(ValueError):
        clustered_unit_features(ut, [0, 1], ["FiringRate"])


# ----------------------------------------------------------------- Experiment


def _experiment(seed=0, n_cult=12, n_units=24):
    """Units fall into two types; recordings of class B contain more type-2 units."""
    rng = np.random.default_rng(seed)
    units, recs = [], []
    for c in range(n_cult):
        cls = c % 2
        for seg in range(2):
            rid = f"w{c}/s{seg:02d}w00"
            p2 = 0.75 if cls else 0.25
            typ = rng.random(n_units) < p2
            for u in range(n_units):
                t = int(typ[u])
                units.append({"recording_id": rid, "well_id": f"w{c}", "segment_index": seg,
                              "window_index": 0, "unit_id": u, "chip_id": f"c{c}",
                              "plating_date": "d1", "cls": cls,
                              "FiringRate": rng.normal(2 + 6 * t, 0.5),
                              "HalfWidth": rng.normal(0.3 + 0.4 * t, 0.05),
                              "Noise": rng.normal()})
            recs.append({"recording_id": rid, "well_id": f"w{c}", "segment_index": seg,
                         "window_index": 0, "chip_id": f"c{c}", "plating_date": "d1",
                         "cls": cls, "duration_s": 600.0, "PeakFR": rng.normal()})
    meta = ["chip_id", "plating_date", "cls"]
    return Experiment(pd.DataFrame(units), pd.DataFrame(recs), meta)


def test_experiment_reduce_levels():
    exp = _experiment()
    u = exp.reduce("unit", "PCA", features=["FiringRate", "HalfWidth"], norm_groups="plating_date")
    assert u.embedding.shape == (len(exp.units), 2) and len(u.row_ids) == len(exp.units)
    r = exp.reduce("recording", "PCA", features=["PeakFR", "duration_s"])
    assert list(r.row_ids) == list(exp.recordings["recording_id"])
    c = exp.reduce("culture", "PCA", features=["PeakFR", "duration_s"], n_dims=1)
    assert c.embedding.shape == (12, 1) and len(set(c.row_ids)) == 12
    with pytest.raises(ValueError):
        exp.reduce("well", "PCA")


def test_experiment_cluster_units_recovers_types():
    exp = _experiment()
    typ = (exp.units["FiringRate"] > 5).astype(int)
    feats = ["FiringRate", "HalfWidth", "Noise"]
    for inp in ("pca", "raw"):
        labels = exp.cluster_units("kmeans", inp, n_clusters=2, features=feats, seed=0)
        assert labels.index.equals(exp.units.index) and labels.name == "unit_cluster"
        assert cluster_purity(labels, typ) > 0.98
    labels, res = exp.cluster_units("kmeans", "pca", features=feats, return_result=True)
    assert res.n_clusters == 2 and res.criterion is not None


def test_experiment_cluster_units_umap_graph_and_reuse():
    pytest.importorskip("umap")
    exp = _experiment(n_units=16)
    typ = (exp.units["FiringRate"] > 5).astype(int)
    red = exp.reduce("unit", "UMAP", features=["FiringRate", "HalfWidth"], seed=0)
    labels = exp.cluster_units("leiden", reduction=red, seed=0)
    assert cluster_purity(labels, typ) > 0.95
    with pytest.raises(ValueError, match="input"):
        exp.cluster_units(input="tsne")


def test_clustered_units_feed_recording_level_classification():
    exp = _experiment()
    feats = ["FiringRate", "HalfWidth"]
    labels = exp.cluster_units("kmeans", "pca", n_clusters=2, features=feats, seed=0)
    X, y, groups = exp.matrix("recording", "cls", features=None, clustered_units=labels,
                              unit_features=feats)
    assert "NumUnitClusters" not in X.columns
    assert [c for c in X.columns if "_C" in c] == [
        "FiringRate_C0", "HalfWidth_C0", "FiringRate_C1", "HalfWidth_C1"]
    assert X.shape[0] == len(exp.recordings) and not X.isna().any().any()
    with pytest.raises(ValueError, match="recording"):
        exp.matrix("unit", "cls", clustered_units=labels)
    cols = [c for c in X.columns if "_C" in c]
    # the clustered columns run through the grouped cross-validation like any other features
    res = exp.classify("cls", level="recording", features=cols, clustered_units=labels,
                       unit_features=feats, cv=4, seed=0)
    assert res is not None
    # a wrong-length label vector is rejected
    with pytest.raises(ValueError, match="one label per row"):
        exp.matrix("recording", "cls", clustered_units=labels.iloc[:5])
