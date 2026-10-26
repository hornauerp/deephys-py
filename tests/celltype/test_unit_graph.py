import numpy as np
import pytest
from golden_io import list_cases, load_case

from deephys.celltype.graph import exact_knn, knn_graph, wnn_graph

pytestmark = pytest.mark.golden


@pytest.mark.parametrize("case", list_cases("buildKNNGraph"))
def test_knn_graph_golden(case):
    g = load_case("buildKNNGraph", case)
    W = knn_graph(g.inputs["X"], g.options["k"]).toarray()
    ref = g.outputs["W"]
    assert np.array_equal(W != 0, ref != 0)
    np.testing.assert_allclose(W, ref, atol=1e-12, rtol=0)


def test_knn_graph_properties():
    X = np.random.default_rng(0).normal(size=(200, 8))
    W = knn_graph(X, 10)
    assert abs(W - W.T).max() == 0
    assert W.diagonal().max() == 0
    assert W.min() >= 0 and W.max() <= 1
    assert knn_graph(X[:1], 5).nnz == 0


def test_exact_knn_matches_brute_force():
    rng = np.random.default_rng(1)
    X = rng.normal(size=(300, 40)) * 1e3 + 1e5
    idx, d = exact_knn(X, X, 7, chunk=64)
    D = np.linalg.norm(X[:, None] - X[None], axis=2)
    assert np.array_equal(idx, np.argsort(D, axis=1, kind="stable")[:, :7])
    np.testing.assert_allclose(d, np.sort(D, axis=1)[:, :7], rtol=1e-12)


def test_wnn_graph_basic():
    rng = np.random.default_rng(2)
    X = np.vstack([rng.normal(0, 1, (60, 12)), rng.normal(4, 1, (60, 12))])
    is_acg = np.arange(12) < 6
    W, info = wnn_graph(X, is_acg, 8)
    assert abs(W - W.T).max() < 1e-15
    assert W.diagonal().max() == 0
    np.testing.assert_allclose(info["weights"].sum(axis=1), 1.0)
    comp = W[:60, 60:]
    assert comp.sum() < 0.05 * W[:60, :60].sum()


def test_wnn_graph_vs_matlab():
    import scipy.sparse as sp

    ref = np.load(__import__("pathlib").Path(__file__).parent / "data" / "leiden_ref.npz")
    W, info = wnn_graph(ref["wnn_X"], ref["wnn_is_acg"].astype(bool), 8)
    Wm = sp.csr_matrix((ref["wnn_w"], (ref["wnn_i"].astype(int), ref["wnn_j"].astype(int))), shape=W.shape)
    assert W.nnz == Wm.nnz
    assert abs(W - Wm).max() < 1e-12
    np.testing.assert_allclose(info["weights"], ref["wnn_weights"], atol=1e-12)
