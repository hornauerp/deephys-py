import sys
import time
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parents[1]))
from golden_io import list_cases, load_case  # noqa: E402

from deephys.features.ccg import CCGParams, ccg_counts, cch_conv, connectivity_ccg  # noqa: E402
from deephys.features.registry import FeatureContext, compute_families  # noqa: E402


def _ctx(trains, fs=30000.0, dur=600.0, ids=None):
    ids = np.arange(len(trains)) if ids is None else np.asarray(ids)
    return FeatureContext(unit_ids=ids, spike_times={int(u): t for u, t in zip(ids, trains)},
                          duration=dur, sampling_frequency=fs)


@pytest.mark.parametrize("case", list_cases("CCG"))
def test_golden_ccg(case):
    g = load_case("CCG", case)
    o = g.options
    c, t = ccg_counts(g.inputs["spike_times"], g.inputs["spike_units"], None, o["binSize"],
                      o["duration"], o["Fs"], o["norm"])
    assert c.shape == g.outputs["ccg"].shape
    if o["norm"] == "counts":
        np.testing.assert_array_equal(c, g.outputs["ccg"])
    else:
        np.testing.assert_allclose(c, g.outputs["ccg"], rtol=1e-12)
    np.testing.assert_allclose(t, g.outputs["t"].ravel(), atol=1e-12)


@pytest.mark.parametrize("case", list_cases("bz_cch_conv"))
def test_golden_bz_cch_conv(case):
    g = load_case("bz_cch_conv", case)
    o = g.options
    wt = o.get("WINTYPE") or "gaussian"
    hf = o.get("HF")
    hf = None if hf in (None, [], "") else hf
    pv, pred, qv = cch_conv(g.inputs["CCH"], o["W"], wt, hf)
    np.testing.assert_allclose(pred, g.outputs["pred"], rtol=1e-9, atol=1e-12)
    np.testing.assert_allclose(pv, g.outputs["pvals"], rtol=1e-9, atol=1e-12)
    np.testing.assert_allclose(qv, g.outputs["qvals"], rtol=1e-9, atol=1e-12)


@pytest.mark.parametrize("case", list_cases("computeConnectivityCCG"))
def test_golden_connectivity(case):
    g = load_case("computeConnectivityCCG", case)
    o = g.options
    p = CCGParams(bin_size_s=o["BinSize"], duration_s=o["Duration"], conv_w_bins=o["Conv_w"],
                  alpha=o["Alpha"], inhibitory_criterion=o["InhibitoryCriterion"])
    r = connectivity_ccg(g.inputs["spike_times"].ravel(), g.inputs["spike_units"].ravel(),
                         o["n_units"], o["sampling_rate"], p)
    np.testing.assert_array_equal(r["CCGs"], g.outputs["CCGs"])
    np.testing.assert_array_equal(r["ExcitatoryConnection"],
                                  g.outputs["ExcitatoryConnection"].reshape(-1, 2).astype(int))
    np.testing.assert_array_equal(r["InhibitoryConnection"],
                                  g.outputs["InhibitoryConnection"].reshape(-1, 2).astype(int))
    np.testing.assert_array_equal(r["signed"], g.outputs["bd"])
    np.testing.assert_array_equal(r["bd"], g.outputs["bd"] != 0)


def test_golden_cases_exported():
    assert (len(list_cases("CCG")), len(list_cases("bz_cch_conv")),
            len(list_cases("computeConnectivityCCG"))) == (3, 5, 3)


def test_fewer_than_two_units():
    trains = [np.sort(np.random.default_rng(0).uniform(0, 10, 100))]
    res = compute_families(_ctx(trains), ["ccg"])["ccg"]
    c = res.extra["connectivity"]
    assert c["bd"].shape == (1, 1) and c["ExcitatoryConnection"].shape == (0, 2)
    assert res.arrays["ccg_bd"].values.shape == (1, 1)
    c0 = connectivity_ccg(np.empty(0), np.empty(0, int), 0, 30000.0)
    assert c0["bd"].shape == (0, 0) and c0["InhibitoryConnection"].shape == (0, 2)


def _poisson_trains(rng, n, rate=1.0, dur=600.0):
    return [np.sort(rng.uniform(0, dur, rng.poisson(rate * dur))) for _ in range(n)]


def test_excitatory_pair_detected_and_null_not():
    rng = np.random.default_rng(3)
    dur = 600.0
    a = np.sort(rng.uniform(0, dur, 3000))
    keep = rng.random(a.size) < 0.4
    b = np.sort(np.concatenate([a[keep] + 0.002 + rng.normal(0, 0.0003, keep.sum()),
                                rng.uniform(0, dur, 1500)]))
    others = _poisson_trains(rng, 6, 3.0, dur)
    res = compute_families(_ctx([a, b] + others), ["ccg"])["ccg"]
    c = res.extra["connectivity"]
    exc = {tuple(x) for x in c["ExcitatoryConnection"]}
    assert (0, 1) in exc and (1, 0) not in exc
    assert all(i in (0, 1) and j in (0, 1) for i, j in exc)
    assert len(c["InhibitoryConnection"]) == 0
    assert c["bd"][0, 1] and c["directed"] and c["weights"] is None


def test_arrays_follow_unit_ids_order():
    rng = np.random.default_rng(4)
    a = np.sort(rng.uniform(0, 600, 3000))
    b = np.sort(np.concatenate([a[:1500] + 0.002, rng.uniform(0, 600, 1000)]))
    ids = np.array([42, 7])
    res = compute_families(_ctx([a, b], ids=ids), ["ccg"])["ccg"]
    arr = res.arrays["ccg_bd"]
    np.testing.assert_array_equal(arr.coords, ids)
    np.testing.assert_array_equal(arr.values, res.extra["connectivity"]["bd"].astype(float))
    assert arr.values[0, 1] == 1  # row/column 0 is unit 42


def test_performance_150_units():
    rng = np.random.default_rng(5)
    ctx = _ctx(_poisson_trains(rng, 150))
    compute_families(_ctx(_poisson_trains(rng, 3, dur=10), dur=10), ["ccg"])  # compile
    t0 = time.time()
    res = compute_families(ctx, ["ccg"])["ccg"]
    assert time.time() - t0 < 30
    assert res.extra["connectivity"]["CCGs"].shape == (101, 150, 150)
