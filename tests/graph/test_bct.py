import numpy as np
import pytest

from deephys.graph import bct
from golden_io import list_cases, load_case

pytestmark = pytest.mark.golden


def _cases(fn):
    return list_cases(fn) or [None]


def _arr(x):
    return np.asarray(x, dtype=float)


def _same(got, want):
    got, want = _arr(got).ravel(), _arr(want).ravel()
    assert got.shape == want.shape
    assert np.array_equal(np.isnan(got), np.isnan(want))
    assert np.array_equal(np.isinf(got), np.isinf(want))
    fin = np.isfinite(want)
    np.testing.assert_array_equal(np.sign(got[~fin & ~np.isnan(want)]), np.sign(want[~fin & ~np.isnan(want)]))
    np.testing.assert_allclose(got[fin], want[fin], atol=1e-12, rtol=0)


def _run(fn, call, outputs):
    for case in _cases(fn):
        if case is None:
            pytest.skip("not exported")
        g = load_case(fn, case)
        got = call(g)
        for name, val in zip(outputs, got if isinstance(got, tuple) else (got,)):
            _same(val, g.outputs[name])


def test_density():
    _run("density_dir", lambda g: bct.density_dir(g.inputs["A"]), ["kden", "N", "K"])
    _run("density_und", lambda g: bct.density_und(g.inputs["A"]), ["kden", "N", "K"])


@pytest.mark.parametrize("fn,inp", [("clustering_coef_bd", "A"), ("clustering_coef_bu", "A"),
                                    ("clustering_coef_wd", "W"), ("clustering_coef_wu", "W")])
def test_clustering(fn, inp):
    _run(fn, lambda g: getattr(bct, fn)(g.inputs[inp]), ["C"])


@pytest.mark.parametrize("fn,inp", [("assortativity_bin", "A"), ("assortativity_wei", "W")])
def test_assortativity(fn, inp):
    _run(fn, lambda g: getattr(bct, fn)(g.inputs[inp], g.options["flag"]), ["r"])


@pytest.mark.parametrize("fn", ["rich_club_bd", "rich_club_bu"])
def test_rich_club(fn):
    _run(fn, lambda g: getattr(bct, fn)(g.inputs["A"], g.options["k_level"]), ["R", "Nk", "Ek"])


def test_efficiency():
    _run("efficiency_bin", lambda g: bct.efficiency_bin(g.inputs["A"], g.options["local"]), ["E"])
    _run("efficiency_wei", lambda g: bct.efficiency_wei(g.inputs["W"], g.options["local"]), ["E"])


def test_eigenvector_centrality():
    _run("eigenvector_centrality_dir", lambda g: bct.eigenvector_centrality_dir(g.inputs["A"]), ["v"])
    _run("eigenvector_centrality_und", lambda g: bct.eigenvector_centrality_und(g.inputs["A"]), ["v"])


def test_betweenness():
    _run("betweenness_bin", lambda g: bct.betweenness_bin(g.inputs["A"]), ["BC"])
    _run("betweenness_wei", lambda g: bct.betweenness_wei(g.inputs["L"]), ["BC"])


def test_conversion_strengths_distance_charpath():
    _run("weight_conversion_lengths", lambda g: bct.weight_conversion(g.inputs["W"], "lengths"), ["L"])
    _run("strengths_dir", lambda g: bct.strengths_dir(g.inputs["W"]), ["is", "os", "str"])
    _run("strengths_und", lambda g: bct.strengths_und(g.inputs["W"]), ["str"])
    _run("distance_bin", lambda g: bct.distance_bin(g.inputs["A"]), ["D"])
    _run("charpath", lambda g: bct.charpath(g.inputs["D"], g.options["diagonal_dist"],
                                            g.options["infinite_dist"]),
         ["lambda", "efficiency", "ecc", "radius", "diameter"])


def _planted(sizes, p_in, p_out, seed, directed=False):
    rng = np.random.default_rng(seed)
    lab = np.repeat(np.arange(len(sizes)), sizes)
    P = np.where(lab[:, None] == lab[None, :], p_in, p_out)
    A = (rng.random(P.shape) < P).astype(float)
    np.fill_diagonal(A, 0)
    if not directed:
        A = np.triu(A, 1)
        A = A + A.T
    return A, lab


def test_louvain_recovers_planted_partition():
    A, lab = _planted([25, 25, 25, 25], 0.5, 0.02, 1)
    M, Q = bct.community_louvain(A, rng=3)
    # modularity of the planted labels is the lower bound of what Louvain should find
    s = A.sum()
    Qp = sum(A[np.ix_(lab == c, lab == c)].sum() / s -
             (A[lab == c].sum() / s) ** 2 for c in range(4))
    assert Q >= Qp - 1e-9 and Q > 0.6
    assert len(np.unique(M)) == 4
    # labels group the planted blocks
    assert all(len(np.unique(M[lab == c])) == 1 for c in range(4))


def test_louvain_degenerate_and_seeds():
    M, Q = bct.community_louvain(np.zeros((6, 6)), rng=0)
    assert np.isnan(Q)
    A, _ = _planted([20, 20], 0.4, 0.05, 2)
    q = [bct.community_louvain(A, rng=s)[1] for s in range(5)]
    assert max(q) - min(q) < 0.05
    assert bct.community_louvain(A, rng=7)[1] == bct.community_louvain(A, rng=7)[1]


@pytest.mark.parametrize("directed", [False, True])
def test_randmio_preserves_degrees(directed):
    A, _ = _planted([30, 30], 0.3, 0.05, 4, directed)
    fn = bct.randmio_dir if directed else bct.randmio_und
    R, eff = fn(A, 5, rng=1)
    assert eff > 0 and not np.array_equal(R, A)
    assert np.array_equal(R.sum(axis=0), A.sum(axis=0)) and np.array_equal(R.sum(axis=1), A.sum(axis=1))
    if not directed:
        assert np.array_equal(R, R.T)


def test_randmio_without_disjoint_links_raises():
    A = np.zeros((4, 4))
    A[0, 1] = A[1, 0] = 1
    with pytest.raises(ValueError):
        bct.randmio_und(A, 1, rng=0)


def test_autofix_and_binarize_normalize():
    W = np.array([[0, 2.0], [4.0, 0]])
    assert bct.weight_conversion(W, "binarize").tolist() == [[0, 1], [1, 0]]
    assert bct.weight_conversion(W, "normalize")[1, 0] == 1
    with pytest.raises(ValueError):
        bct.weight_conversion(W, "nope")


def test_eigenvector_large_uses_sparse_path():
    A, _ = _planted([500, 500], 0.02, 0.005, 5)
    v = bct.eigenvector_centrality_und(A)
    w, V = np.linalg.eigh(A)
    np.testing.assert_allclose(v, np.abs(V[:, -1]), atol=1e-6)
