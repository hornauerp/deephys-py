from pathlib import Path

import numpy as np
import pytest
import scipy.io as sio

from deephys.features.ddc import (DDCParams, _bin_activity, _ddc_core, _surrogate_threshold,
                                  ddc_connectivity)
from deephys.features.registry import FeatureContext, compute_families

REF = Path(__file__).parent / "data" / "ddc_reference.mat"


def _ctx(trains, duration, seed=0):
    ids = np.arange(len(trains)) + 10
    return FeatureContext(unit_ids=ids, spike_times={int(i): np.asarray(t, float) for i, t in zip(ids, trains)},
                          duration=duration, sampling_frequency=30000.0, seed=seed)


def _poisson(rng, n, dur, rate=5.0):
    return [np.sort(rng.uniform(0, dur, rng.poisson(rate * dur))) for _ in range(n)]


@pytest.fixture(scope="module")
def ref():
    return sio.loadmat(REF)


@pytest.mark.parametrize("k", [1, 2, 3])
def test_matlab_reference(ref, k):
    thr = float(ref["thresholds"].ravel()[k - 1])
    n, dur = int(ref["n_units"].item()), float(ref["duration"].item())
    t = ref["spike_times"].ravel()
    u = ref["spike_units"].ravel().astype(int) - 1
    rows, cols, nb = _bin_activity(t, u, dur, 0.001, n)
    wd = _ddc_core(rows, cols, nb, n, thr)
    np.fill_diagonal(wd, 0)
    np.testing.assert_allclose(wd, ref[f"wd_{k}"], rtol=1e-9, atol=1e-12)
    # MATLAB's shifts, so that the surrogate part is deterministic too
    shifts = ref[f"shifts_{k}"].astype(np.int64)
    th = _surrogate_threshold(rows, cols, nb, n, thr, shifts, float(ref["percentile"].item()))
    np.testing.assert_allclose(th, ref[f"thr_{k}"], rtol=1e-9, atol=1e-12)
    bd = (np.abs(wd) > th).astype(float)
    np.fill_diagonal(bd, 0)
    np.testing.assert_array_equal(bd, ref[f"bd_{k}"])
    np.testing.assert_allclose(wd * bd, ref[f"wdsig_{k}"], rtol=1e-9, atol=1e-12)


def _driven(rng, dur=120.0):
    t1 = np.sort(rng.uniform(0, dur, 1500))
    t2 = np.sort(np.concatenate([t1[rng.random(1500) < 0.7] + 0.001, rng.uniform(0, dur, 300)]))
    t3 = np.sort(rng.uniform(0, dur, 1200))
    return [t1, t2, t3]


def test_coupled_pair_found_with_correct_sign():
    rng = np.random.default_rng(3)
    trains = _driven(rng)
    c = compute_families(_ctx(trains, 120.0), ["ddc"], {"ddc": {"n_surrogates": 30}})["ddc"]
    conn = c.extra["connectivity"]
    assert conn["directed"] is True
    # W[i, j]: influence of j on i; unit 1 (column 0) drives unit 2 (row 1) excitatorily
    assert conn["bd"][1, 0] == 1
    assert conn["wd_sig"][1, 0] > 0.1
    assert conn["bd"][0, 2] == 0 and conn["bd"][2, 0] == 0
    np.testing.assert_array_equal(conn["wd_sig"], conn["wd"] * conn["bd"])
    assert np.all(np.diag(conn["wd"]) == 0) and np.all(np.diag(conn["bd"]) == 0)
    assert c.arrays["ddc_bd"].values.shape == (3, 3)
    np.testing.assert_array_equal(c.arrays["ddc_bd"].coords, [10, 11, 12])


def test_null_data_few_false_links():
    rng = np.random.default_rng(11)
    n = 10
    ctx = _ctx(_poisson(rng, n, 120.0), 120.0, seed=2)
    conn = compute_families(ctx, ["ddc"], {"ddc": {"n_surrogates": 100}})["ddc"].extra["connectivity"]
    links = conn["bd"].sum() / (n * (n - 1))
    assert links < 0.15  # nominal 5-10%, allow sampling noise


def test_inhibition_gives_negative_coefficient():
    rng = np.random.default_rng(4)
    dur = 120.0
    t1 = np.sort(rng.uniform(0, dur, 3000))
    # unit 2 fires at base rate but is silenced for 10 ms after most unit-1 spikes
    t2 = np.sort(rng.uniform(0, dur, 3000))
    keep = np.ones(t2.size, bool)
    for s in t1[rng.random(t1.size) < 0.8]:
        i = np.searchsorted(t2, s)
        keep[i:np.searchsorted(t2, s + 0.01)] = False
    conn = compute_families(_ctx([t1, t2[keep]], dur), ["ddc"], {"ddc": {"n_surrogates": 20}})["ddc"]
    w = conn.extra["connectivity"]["wd"]
    assert w[0, 1] < 0 or w[1, 0] < 0


def test_reproducible_and_seed_dependent():
    rng = np.random.default_rng(1)
    trains = _poisson(rng, 6, 60.0)
    p = {"ddc": {"n_surrogates": 10}}
    a = compute_families(_ctx(trains, 60.0, seed=1), ["ddc"], p)["ddc"].extra["connectivity"]
    b = compute_families(_ctx(trains, 60.0, seed=1), ["ddc"], p)["ddc"].extra["connectivity"]
    c = compute_families(_ctx(trains, 60.0, seed=2), ["ddc"], p)["ddc"].extra["connectivity"]
    np.testing.assert_array_equal(a["threshold"], b["threshold"])
    np.testing.assert_array_equal(a["wd"], c["wd"])  # wd does not depend on the seed
    assert not np.array_equal(a["threshold"], c["threshold"])


@pytest.mark.parametrize("n", [1, 2])
def test_few_units(n):
    rng = np.random.default_rng(0)
    r = compute_families(_ctx(_poisson(rng, n, 20.0), 20.0), ["ddc"])["ddc"].extra["connectivity"]
    assert r["wd"].shape == (n, n) and r["bd"].sum() == 0 or n == 2
    assert not np.any(np.isnan(r["bd"]))


def test_silent_unit_gives_nan_wd_and_no_links():
    rng = np.random.default_rng(0)
    trains = _poisson(rng, 3, 20.0) + [np.empty(0)]
    r = compute_families(_ctx(trains, 20.0), ["ddc"])["ddc"].extra["connectivity"]
    off = ~np.eye(4, dtype=bool)
    assert np.all(np.isnan(r["wd"][off]))
    assert r["bd"].sum() == 0 and r["wd_sig"].sum() == 0
    assert np.all(np.isnan(r["threshold"]))


def test_no_spikes_does_not_raise():
    r = ddc_connectivity(np.empty(0), np.empty(0, int), 3, 10.0, DDCParams(), np.random.default_rng(0))
    assert r["bd"].sum() == 0


def test_params_reject_unknown():
    with pytest.raises(Exception):
        DDCParams(foo=1)
