import numpy as np
import pytest
import scipy.sparse as sp
from golden_io import list_cases, load_case

from deephys.celltype.propagate import classify_graph, propagate_labels


@pytest.mark.golden
@pytest.mark.parametrize("case", list_cases("propagateLabels"))
def test_propagate_golden(case):
    g = load_case("propagateLabels", case)
    F, unreached, conv, n_iter = propagate_labels(
        sp.csr_matrix(g.inputs["G"]), g.inputs["seed_idx"].astype(int), g.inputs["seed_y"],
        g.options["max_iter"], g.options["tol"],
    )
    np.testing.assert_allclose(F, g.outputs["F"], atol=1e-12, rtol=0)
    assert np.array_equal(unreached, g.outputs["unreached"].ravel().astype(bool))
    assert conv == bool(g.outputs["converged"].item())
    assert n_iter == int(g.outputs["n_iter"].item())


def _two_components():
    A = sp.lil_matrix((7, 7))
    for i, j in [(0, 1), (1, 2), (2, 3), (4, 5)]:
        A[i, j] = A[j, i] = 1.0
    return A.tocsr()  # node 6 isolated, 4-5 have no seed


def test_unreached_and_classification():
    G = _two_components()
    with pytest.warns(RuntimeWarning):
        r = classify_graph(G, [0, 3], [1, 2])
    assert list(r.unreached) == [False] * 4 + [True] * 3
    assert np.isnan(r.labels[4:]).all() and np.isnan(r.confidence[4:]).all()
    assert r.labels[0] == 1 and r.labels[3] == 2 and r.confidence[0] == 1.0
    assert r.labels[1] == 1 and r.labels[2] == 2
    assert r.p_inhibitory[3] == 1.0 and r.p_inhibitory[0] == 0.0
    assert r.connectivity[1] == 1 and r.connectivity[2] == 1 and r.connectivity[6] == 0
    assert r.converged


def test_confidence_threshold():
    G = _two_components()
    with pytest.warns(RuntimeWarning):
        r = classify_graph(G, [0, 3], [1, 2], confidence_threshold=0.99)
    assert np.isnan(r.labels[1]) and r.labels[0] == 1
