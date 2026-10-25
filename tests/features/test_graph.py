import time
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy.io import loadmat

from deephys.features import registry as reg
from deephys.features.graph import GraphParams, graph, graph_feature_names
from deephys.features.registry import (FamilyParams, FamilyResult, FeatureContext,
                                       compute_families, register)

REF = Path(__file__).parent / "data" / "graph_reference.mat"
STOCHASTIC = ("Modularity", "SmallWorldness")


def _ctx(n, **conn):
    ctx = FeatureContext(unit_ids=np.arange(100, 100 + n), spike_times={}, duration=1.0,
                         sampling_frequency=1e4, seed=3)
    for key, c in conn.items():
        ctx.results[key] = FamilyResult(extra={"connectivity": c})
    return ctx


def _case_ctx(s):
    n = s["ccg_bd"].shape[0]
    return _ctx(n, ccg={"bd": s["ccg_bd"] != 0, "signed": s["ccg_bd"], "weights": None,
                        "directed": True},
                sttc={"wu": s["sttc_wu"], "bu": s["sttc_bu"] != 0, "directed": False},
                ddc={"wd": s["ddc_wd"], "wd_sig": s["ddc_wd_sig"], "bd": s["ddc_bd"] != 0,
                     "directed": True})


@pytest.mark.parametrize("case", ["case1", "case2"])
def test_matches_matlab(case):
    s = loadmat(REF, simplify_cells=True)[case]
    res = graph(_case_ctx(s), GraphParams(small_worldness_iterations=20,
                                          types=("binary", "weighted")))
    net = dict(zip(s["nw_names"], np.atleast_1d(s["nw_vals"])))
    assert list(res.network) == list(net)
    assert list(res.unit.columns) == list(s["unit_names"])
    ref_unit = pd.DataFrame(s["unit_vals"], columns=s["unit_names"])
    np.testing.assert_array_equal(res.unit.index, np.arange(100, 100 + ref_unit.shape[0]))
    for name, want in net.items():
        got = res.network[name]
        if name.startswith(STOCHASTIC):
            # best of 20 Louvain runs / rewired-graph ratio: close, not identical to MATLAB
            if np.isnan(want):
                assert np.isnan(got), name
            elif name.startswith("Modularity"):
                assert abs(got - want) < 0.05, (name, got, want)
            else:
                assert abs(got - want) < 0.3 * abs(want) + 0.1, (name, got, want)
        else:
            assert (np.isnan(got) and np.isnan(want)) or abs(got - want) < 1e-9, (name, got, want)
    for name in ref_unit:
        if case == "case2" and name.startswith("EigenCentrality"):
            # sparse graph with tied leading eigenvalues: the eigenvector is not unique
            assert abs(np.linalg.norm(res.unit[name]) - 1) < 1e-9
            continue
        np.testing.assert_allclose(res.unit[name].to_numpy(), ref_unit[name].to_numpy(),
                                   atol=1e-9, rtol=0, err_msg=name)


def test_names_and_types():
    s = loadmat(REF, simplify_cells=True)["case1"]
    ctx = _case_ctx(s)
    res = graph(ctx, GraphParams(small_worldness_iterations=3))
    nets, units = graph_feature_names(("binary",))
    assert set(res.network) == set(nets) and set(res.unit.columns) == set(units)
    assert all(not c.endswith("_w") for c in res.unit.columns)
    res_w = graph(ctx, GraphParams(types="weighted"))
    assert all(c.endswith("_w") for c in res_w.unit.columns)
    assert not any(c.endswith("CCG_w") for c in res_w.unit.columns)  # CCG has no weights
    with pytest.raises(ValueError):
        GraphParams(types=("binary", "bogus"))


def test_ccg_signed_links_count_as_links():
    rng = np.random.default_rng(0)
    n = 20
    union = rng.random((n, n)) < 0.2
    np.fill_diagonal(union, False)
    signed = union * np.where(rng.random((n, n)) < 0.3, -1.0, 1.0)
    base = dict(sttc=None)
    a = graph(_ctx(n, ccg={"bd": union, "signed": signed}), GraphParams(small_worldness_iterations=2))
    b = graph(_ctx(n, ccg={"bd": union}), GraphParams(small_worldness_iterations=2))
    for k in a.network:
        if not k.startswith(STOCHASTIC):
            assert a.network[k] == b.network[k] or (np.isnan(a.network[k]) and np.isnan(b.network[k]))
    del base


def test_missing_connectivity_gives_nan_and_reproducible():
    ctx = _ctx(5)
    ctx.results["ccg"] = FamilyResult(extra={})
    res = graph(ctx, GraphParams())
    assert res.unit.shape[0] == 5 and res.unit.isna().all().all()
    assert all(np.isnan(v) for v in res.network.values()) and "Density_CCG" in res.network
    assert graph(_ctx(5), GraphParams()).unit.shape == (5, 0)

    s = loadmat(REF, simplify_cells=True)["case1"]
    p = GraphParams(small_worldness_iterations=5)
    r1, r2 = graph(_case_ctx(s), p), graph(_case_ctx(s), p)
    assert r1.network == r2.network or all(
        a == b or (np.isnan(a) and np.isnan(b)) for a, b in zip(r1.network.values(), r2.network.values()))


def test_empty_and_wrong_size():
    n = 10
    res = graph(_ctx(n, ccg={"bd": np.zeros((n, n), bool)}), GraphParams())
    assert res.network["Density_CCG"] == 0 and np.isnan(res.network["SmallWorldness_CCG"])
    assert np.isnan(res.network["Modularity_CCG"])
    with pytest.raises(ValueError):
        graph(_ctx(n + 1, ccg={"bd": np.zeros((n, n), bool)}), GraphParams())
    res = graph(_ctx(n, sttc={"wu": np.zeros((n, n)), "bu": np.zeros((n, n), bool)}),
                GraphParams(types=("binary", "weighted")))
    assert np.isnan(res.network["MeanStrength_STTC_w"]) and res.unit["Strength_STTC_w"].isna().all()


def _lattice(n, k):
    A = np.zeros((n, n))
    for d in range(1, k + 1):
        idx = np.arange(n)
        A[idx, (idx + d) % n] = A[(idx + d) % n, idx] = 1
    return A


def test_small_worldness_lattice_vs_random():
    n = 60
    lat = _lattice(n, 4)
    rng = np.random.default_rng(1)
    r = np.triu(rng.random((n, n)) < lat.sum() / (n * (n - 1)), 1)
    rand = (r | r.T).astype(float)
    p = GraphParams(small_worldness_iterations=20)
    sw_lat = graph(_ctx(n, sttc={"bu": lat, "wu": lat}), p).network["SmallWorldness_STTC"]
    sw_rand = graph(_ctx(n, sttc={"bu": rand, "wu": rand}), p).network["SmallWorldness_STTC"]
    assert sw_lat > 1.5 and 0.5 < sw_rand < 1.6 and sw_lat > 2 * sw_rand * 0.9


def test_modularity_of_planted_graph():
    rng = np.random.default_rng(2)
    n = 60
    lab = np.repeat([0, 1, 2], 20)
    P = np.where(lab[:, None] == lab[None, :], 0.5, 0.02)
    A = np.triu(rng.random((n, n)) < P, 1)
    A = (A | A.T).astype(float)
    q = graph(_ctx(n, sttc={"bu": A, "wu": A}), GraphParams(small_worldness_iterations=2)
              ).network["Modularity_STTC"]
    assert 0.55 < q < 0.67


def test_runtime_150_nodes():
    rng = np.random.default_rng(3)
    n = 150
    bd = rng.random((n, n)) < 0.1
    np.fill_diagonal(bd, False)
    wd = rng.random((n, n)) * bd
    ctx = _ctx(n, ddc={"bd": bd, "wd": wd, "wd_sig": wd})
    graph(_ctx(10, ccg={"bd": np.eye(10, k=1, dtype=bool) + np.eye(10, k=3, dtype=bool)}),
          GraphParams(types=("binary", "weighted"), small_worldness_iterations=2))  # compile
    t = time.time()
    res = graph(ctx, GraphParams(types=("binary", "weighted")))
    assert time.time() - t < 30
    assert res.unit.shape == (n, 9) and np.isfinite(res.network["SmallWorldness_DDC"])


def test_registered_and_runs_through_registry(monkeypatch):
    # the real graph family with stand-in connectivity families
    fam = reg.REGISTRY["graph"] if "graph" in reg.REGISTRY else None
    if fam is None:
        import deephys.features.graph  # noqa: F401
        fam = reg.REGISTRY["graph"]
    assert fam.depends_on == ("ccg", "sttc") and fam.level == ("unit", "network")
    n = 12
    rng = np.random.default_rng(4)
    bd = rng.random((n, n)) < 0.3
    np.fill_diagonal(bd, False)
    bu = np.triu(bd, 1) | np.triu(bd, 1).T

    saved = dict(reg.REGISTRY)
    monkeypatch.setattr(reg, "load_builtin_families", lambda: None)
    monkeypatch.setattr(reg, "REGISTRY", {"graph": saved["graph"]})

    class _P(FamilyParams):
        pass

    @register("ccg", "1", _P, ["network"])
    def ccg(ctx, p):
        return FamilyResult(extra={"connectivity": {"bd": bd, "signed": bd * 1.0}})

    @register("sttc", "1", _P, ["network"])
    def sttc(ctx, p):
        return FamilyResult(extra={"connectivity": {"bu": bu, "wu": bu * 0.5}})

    ctx = FeatureContext(unit_ids=np.arange(n), spike_times={}, duration=1.0, sampling_frequency=1e4)
    out = compute_families(ctx, ["graph"], {"graph": {"small_worldness_iterations": 3}})
    assert list(out) == ["ccg", "sttc", "graph"]
    assert "Density_CCG" in out["graph"].network and "Density_STTC" in out["graph"].network
    assert out["graph"].unit.index.name == "unit_id"
