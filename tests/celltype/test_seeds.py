from pathlib import Path

import numpy as np
import pytest
import scipy.sparse as sp
from golden_io import list_cases, load_case

from deephys.celltype.seeds import (
    NoEnrichedCommunityError, adjusted_rand, community_enrichment, leiden_communities,
    modularity, select_enrichment_seeds,
)


@pytest.mark.golden
@pytest.mark.parametrize("case", list_cases("communityEnrichmentTest"))
def test_enrichment_golden(case):
    g = load_case("communityEnrichmentTest", case)
    T, inh, exc = community_enrichment(
        g.inputs["M"].ravel().astype(int), g.inputs["eligible"].ravel(),
        g.inputs["responsive"].ravel(), g.options["fdr"], g.inputs.get("strata"),
    )
    ref = g.outputs["T"]
    assert list(T.columns) == list(ref.columns)
    for c in ref.columns:
        np.testing.assert_allclose(T[c].to_numpy(float), ref[c].to_numpy(float), atol=1e-12, rtol=0)
    assert np.array_equal(inh, np.asarray(g.outputs["inh_comm"]).ravel().astype(int))
    assert np.array_equal(exc, np.asarray(g.outputs["exc_comm"]).ravel().astype(int))


def planted(sizes, p_in, p_out, seed=0):
    rng = np.random.default_rng(seed)
    lab = np.repeat(np.arange(len(sizes)), sizes)
    n = lab.size
    P = np.where(lab[:, None] == lab[None], p_in, p_out)
    U = np.triu(rng.random((n, n)) < P, 1)
    A = sp.csr_matrix(U.astype(float))
    return A + A.T, lab


def test_leiden_recovers_planted_partition():
    A, lab = planted([40, 40, 40, 40], 0.4, 0.02)
    A = A + sp.eye(A.shape[0]) * 5  # self-loops must be ignored
    res = leiden_communities(A, 1.0, 5, seed=3)
    assert adjusted_rand(res.labels, lab) > 0.99
    assert res.n_comm == 4
    assert res.modularity == pytest.approx(modularity(A, lab), abs=1e-9)
    assert (np.bincount(res.labels)[:-1] >= np.bincount(res.labels)[1:]).all()


def test_leiden_reproducible_and_restarts():
    A, _ = planted([30, 30, 30], 0.3, 0.05, seed=1)
    a = leiden_communities(A, 1.0, 4, seed=7)
    b = leiden_communities(A, 1.0, 4, seed=7)
    assert np.array_equal(a.labels, b.labels) and len(a.partitions) == 4
    assert a.modularity == a.q_all.max()


def test_adjusted_rand_identity_and_modularity_empty():
    p = np.array([0, 0, 1, 1, 2])
    assert adjusted_rand(p, p[::-1] * 0 + np.array([5, 5, 3, 3, 9])) == 1.0
    assert modularity(sp.csr_matrix((3, 3)), np.zeros(3, int)) == 0.0


def _scenario(seed=0):
    A, lab = planted([60, 60, 60], 0.3, 0.01, seed=seed)
    n = lab.size
    rng = np.random.default_rng(seed)
    resp = np.zeros(n, bool)
    cand = np.flatnonzero(lab == 0)
    resp[rng.choice(cand, 30, replace=False)] = True
    resp[rng.choice(np.flatnonzero(lab != 0), 2, replace=False)] = True  # contaminants
    return A, lab, resp


def test_seed_selection_planted():
    A, lab, resp = _scenario()
    sel = select_enrichment_seeds(A, resp, np.ones(lab.size, bool), restarts=8, seed=5)
    assert (lab[sel.inhibitory_global] == 0).all()
    assert resp[sel.inhibitory_global].all()
    assert not resp[sel.excitatory_global].any()
    assert (lab[sel.excitatory_global] != 0).all()
    assert sel.excitatory_global.size == sel.inhibitory_global.size
    assert np.array_equal(sel.inhibitory_local, sel.inhibitory_global)
    # contaminant responders outside the planted community are not seeds
    assert set(np.flatnonzero(resp & (lab != 0))).isdisjoint(sel.inhibitory_global)


def test_seed_selection_subset_and_strata():
    A, lab, resp = _scenario(1)
    n = lab.size
    subset = np.arange(n)[::-1][: n - 10][::-1]
    strata = np.arange(n) % 2
    sel = select_enrichment_seeds(
        A, resp, np.ones(n, bool), subset=subset, strata=strata, restarts=6, seed=2
    )
    assert np.array_equal(subset[sel.inhibitory_local], sel.inhibitory_global)
    assert set(sel.inhibitory_global) <= set(subset)


def test_seed_selection_errors_without_enrichment():
    A, lab, _ = _scenario()
    resp = np.zeros(lab.size, bool)
    resp[::20] = True
    with pytest.raises(NoEnrichedCommunityError):
        select_enrichment_seeds(A, resp, np.ones(lab.size, bool), restarts=5, seed=1)


# -- statistical comparison with the MATLAB implementation (committed reference) ----------
REF = Path(__file__).parent / "data" / "leiden_ref.npz"


def _ref_graph(ref, g):
    n = int(ref[f"{g}_n"])
    return sp.csr_matrix(
        (ref[f"{g}_w"].astype(float), (ref[f"{g}_i"].astype(int), ref[f"{g}_j"].astype(int))),
        shape=(n, n),
    )


@pytest.fixture(scope="module")
def ref():
    return np.load(REF)


def test_leiden_vs_matlab_planted(ref):
    A = _ref_graph(ref, "planted")
    res = leiden_communities(A, 1.0, 10, seed=1)
    assert res.modularity == pytest.approx(ref["planted_Q"].max(), rel=1e-6)
    assert adjusted_rand(res.labels, ref["truth"]) == 1.0
    assert adjusted_rand(res.labels, ref["planted_parts"][:, 0]) == 1.0


def test_leiden_vs_matlab_knn(ref):
    A = _ref_graph(ref, "knn")
    res = leiden_communities(A, 1.0, 20, seed=1)
    assert res.modularity >= 0.99 * ref["knn_Q"].max()
    best = ref["knn_parts"][:, ref["knn_Q"].argmax()]
    assert adjusted_rand(res.labels, best) > 0.8
    assert res.n_comm == len(np.unique(best))


def test_seeds_vs_matlab_planted(ref):
    A = _ref_graph(ref, "planted")
    resp = ref["seeds_resp"].astype(bool)
    sel = select_enrichment_seeds(A, resp, np.ones(resp.size, bool), restarts=10, seed=3)
    assert np.array_equal(sel.inhibitory_global, np.sort(ref["seeds_inh"].astype(int)))
    exc = set(ref["seeds_exc"].astype(int))
    assert sel.excitatory_global.size == len(exc)
    assert len(exc & set(sel.excitatory_global)) >= 0.8 * len(exc)
