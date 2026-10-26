from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy.io import loadmat

from deephys.ml.reduce import (
    normalize_features,
    pca_scores,
    reduce,
    resolve_n_neighbors,
    resolve_perplexity,
)

REF = Path(__file__).parent / "data" / "cluster_reference.mat"


def blobs(n=40, seed=0):
    rng = np.random.default_rng(seed)
    centres = np.array([[0, 0, 0, 0, 0], [6, 0, 0, 0, 0], [0, 6, 0, 0, 0]], float)
    X = np.vstack([c + rng.normal(size=(n, 5)) for c in centres])
    return X, np.repeat(np.arange(3), n)


@pytest.fixture(scope="module")
def ref():
    return loadmat(REF, squeeze_me=True, struct_as_record=False)


# ------------------------------------------------------------- MATLAB reference


def test_pca_matches_matlab(ref):
    score, coeff, latent = pca_scores(ref["pca"].X)
    np.testing.assert_allclose(score, ref["pca"].score, atol=1e-10)
    np.testing.assert_allclose(coeff, ref["pca"].coeff, atol=1e-10)
    np.testing.assert_allclose(latent / latent.sum() * 100, ref["pca"].explained, atol=1e-9)


def test_pca_wide_matrix_has_n_minus_1_components(ref):
    score, _, latent = pca_scores(ref["pcaw"].X)
    assert score.shape == (8, 7)
    np.testing.assert_allclose(score, ref["pcaw"].score[:, :7], atol=1e-10)
    np.testing.assert_allclose(latent / latent.sum() * 100, ref["pcaw"].explained[:7], atol=1e-9)


# ------------------------------------------------------------------ resolution


def test_auto_parameters():
    assert resolve_n_neighbors("auto", 400) == 20
    assert resolve_n_neighbors("auto", 10) == 5  # lower clamp
    assert resolve_n_neighbors("auto", 100000) == 200
    assert resolve_n_neighbors(50, 20) == 19  # N - 1 applied last
    assert resolve_perplexity("auto", 9) == 5
    assert resolve_perplexity("auto", 60) == 19  # (N - 1) / 3 bound
    assert resolve_perplexity("auto", 90) == 29
    assert resolve_perplexity("auto", 1000) == 50
    assert resolve_perplexity(100, 40) == 13


# ----------------------------------------------------------------- normalisation


def test_normalize_features_median_imputation_and_bad_columns():
    X = np.array([[1.0, np.nan, 5.0], [2.0, 4.0, 5.0], [np.nan, 6.0, 5.0], [10.0, 8.0, 5.0]])
    out, names = normalize_features(X, names=["a", "b", "c"])
    assert out.shape == (4, 3) and np.isfinite(out).all()
    assert np.abs(out).max() <= 1.0 + 1e-12  # max-abs scaled
    assert (out[:, 2] == 0).all()  # constant column
    # the imputed entry sits at the column median, which is the standardised median
    med = np.median([1.0, 2.0, 10.0])
    z = (np.array([1, 2, med, 10.0]) - np.mean([1, 2, med, 10.0])) / np.std([1, 2, med, 10.0], ddof=1)
    np.testing.assert_allclose(out[:, 0], np.clip(z, -5, 5) / np.abs(np.clip(z, -5, 5)).max())


def test_normalize_features_groups_remove_offsets():
    rng = np.random.default_rng(0)
    g = np.repeat(["p1", "p2"], 30)
    X = rng.normal(size=(60, 3)) + np.where(g == "p2", 50.0, 0.0)[:, None]
    out, _ = normalize_features(X, g)
    assert abs(out[g == "p1"].mean()) < 0.05 and abs(out[g == "p2"].mean()) < 0.05
    out_global, _ = normalize_features(X)
    assert abs(out_global[g == "p2"].mean()) > 0.3


# -------------------------------------------------------------------------- PCA


def test_pca_reduce_variance_and_signs():
    X, _ = blobs()
    r = reduce(X, "PCA", n_dims=3, norm_groups=None)
    assert r.embedding.shape == (len(X), 3) and r.method == "PCA"
    evr = r.explained_variance_ratio
    assert np.all(np.diff(evr) <= 1e-12) and evr.sum() == pytest.approx(1.0)
    # deterministic signs: largest |loading| positive
    comp = r.components
    assert (comp[np.argmax(np.abs(comp), axis=0), np.arange(comp.shape[1])] > 0).all()
    again = reduce(X * 1.0, "pca", n_dims=3)
    np.testing.assert_array_equal(r.embedding, again.embedding)
    # scores are uncorrelated with variance equal to the eigenvalues
    cov = np.cov(r.normalized @ comp[:, :3], rowvar=False)
    assert abs(cov[0, 1]) < 1e-10 and cov[0, 0] > cov[1, 1] > cov[2, 2]


def test_pca_clamps_dimensions_with_warning():
    X = np.random.default_rng(1).normal(size=(5, 10))
    with pytest.warns(UserWarning, match="Clamping"):
        r = reduce(X, "PCA", n_dims=8)
    assert r.embedding.shape == (5, 4)
    assert r.params["n_dims"] == 4


def test_dataframe_row_ids_and_to_frame():
    X, _ = blobs(10)
    df = pd.DataFrame(X, columns=list("abcde"), index=[f"u{i}" for i in range(len(X))])
    r = reduce(df, "PCA")
    assert list(r.row_ids) == list(df.index) and r.feature_names == list("abcde")
    f = r.to_frame()
    assert list(f.columns) == ["PCA1", "PCA2"] and list(f.index) == list(df.index)


# ------------------------------------------------------------------ UMAP / tSNE


def test_umap_shape_graph_and_reproducibility():
    pytest.importorskip("umap")
    X, y = blobs(30)
    a = reduce(X, "UMAP", seed=3)
    b = reduce(X, "umap", seed=3)
    c = reduce(X, "UMAP", seed=4)
    assert a.embedding.shape == (90, 2)
    np.testing.assert_array_equal(a.embedding, b.embedding)
    assert not np.allclose(a.embedding, c.embedding)
    assert a.graph.shape == (90, 90) and a.graph.nnz > 0
    assert a.params["n_neighbors"] == 9  # round(sqrt(90))
    # separated blobs stay separated: nearest-centroid accuracy in the embedding
    cent = np.array([a.embedding[y == k].mean(axis=0) for k in range(3)])
    pred = np.argmin(((a.embedding[:, None] - cent[None]) ** 2).sum(-1), axis=1)
    assert (pred == y).mean() > 0.95


def test_umap_three_dims():
    pytest.importorskip("umap")
    X, _ = blobs(20)
    assert reduce(X, "UMAP", n_dims=3, seed=0).embedding.shape == (60, 3)


def test_tsne_shape_and_reproducibility():
    X, y = blobs(25)
    a = reduce(X, "tSNE", seed=5, n_jobs=1)
    b = reduce(X, "tsne", seed=5, n_jobs=1)
    assert a.embedding.shape == (75, 2) and a.graph is None
    np.testing.assert_array_equal(a.embedding, b.embedding)
    assert a.params["perplexity"] == 24  # floor((75 - 1) / 3)
    cent = np.array([a.embedding[y == k].mean(axis=0) for k in range(3)])
    pred = np.argmin(((a.embedding[:, None] - cent[None]) ** 2).sum(-1), axis=1)
    assert (pred == y).mean() > 0.95


def test_unknown_method_and_tiny_input():
    with pytest.raises(ValueError, match="Unknown method"):
        reduce(np.zeros((10, 3)), "isomap")
    with pytest.raises(ValueError):
        reduce(np.zeros((1, 3)), "PCA")
