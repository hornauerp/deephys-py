import sys
import time
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parents[1]))
from golden_io import list_cases, load_case  # noqa: E402

from deephys.features.registry import FeatureContext, compute_families  # noqa: E402
from deephys.features.sttc import bh_fdr, sttc_matrix, sttc_pair  # noqa: E402

PAIR_CASES = [c for c in list_cases("sttc") if not c.startswith("all_pairs")]
MATRIX_CASES = [c for c in list_cases("sttc") if c.startswith("all_pairs")]


def _ctx(trains, duration=60.0, fs=30000.0, seed=0):
    ids = np.arange(len(trains))
    return FeatureContext(unit_ids=ids, spike_times={int(i): np.asarray(t) for i, t in zip(ids, trains)},
                          duration=duration, sampling_frequency=fs, seed=seed)


def _poisson(rng, n, rate, dur):
    return [np.sort(rng.uniform(0, dur, rng.poisson(rate * dur))) for _ in range(n)]


@pytest.mark.parametrize("case", PAIR_CASES)
def test_golden_pairs(case):
    g = load_case("sttc", case)
    i = g.inputs
    v = sttc_pair(i["spike_times_1"].ravel(), i["spike_times_2"].ravel(), i["dt"].item(), i["Time"].ravel())
    np.testing.assert_allclose(v, g.outputs["tileCoef"].item(), atol=1e-12, rtol=0)  # NaN equal


@pytest.mark.parametrize("case", MATRIX_CASES)
def test_golden_matrices(case):
    g = load_case("sttc", case)
    i = g.inputs
    su = i["spike_units"].ravel().astype(int)
    st = i["spike_times"].ravel()
    n = int(i["n_units"].item())
    m = sttc_matrix([st[su == k] for k in range(n)], i["dt"].item(), i["duration"].item())
    np.testing.assert_allclose(m, g.outputs["sttc_matrix"], atol=1e-12, rtol=0, equal_nan=True)


def test_golden_cases_exported():
    assert len(PAIR_CASES) == 6 and len(MATRIX_CASES) == 2


def test_bh_matches_matlab_rule():
    p = np.array([0.01, 0.04, 0.03, np.nan, 0.005, 0.5])
    q = bh_fdr(p)
    # n = 5 tests: sorted 0.005 0.01 0.03 0.04 0.5 -> x5/rank 0.025 0.025 0.05 0.05 0.5
    np.testing.assert_allclose(q, [0.025, 0.05, 0.05, np.nan, 0.025, 0.5], equal_nan=True)
    q2 = bh_fdr([0.9, 0.001, 0.2])
    np.testing.assert_allclose(q2, [0.9, 0.003, 0.3])
    assert bh_fdr([np.nan]).shape == (1,) and np.isnan(bh_fdr([np.nan])[0])


def test_null_surrogates_centred_and_false_links_controlled():
    rng = np.random.default_rng(3)
    trains = _poisson(rng, 30, 1.0, 300.0)
    r = compute_families(_ctx(trains, 300.0, seed=1), ["sttc"], {"sttc": {"n_surrogates": 60}})["sttc"]
    c = r.extra["connectivity"]
    n = 30
    ut = np.triu(np.ones((n, n), dtype=bool), 1)
    assert abs(np.nanmean(c["z"][ut])) < 0.3
    assert np.nanstd(c["z"][ut]) < 1.5
    assert c["bu"][ut].mean() <= 0.05 + 0.03
    assert (c["bu"] == c["bu"].T).all() and not c["bu"].diagonal().any()
    assert c["directed"] is False


def test_coupled_pairs_detected_and_deterministic():
    rng = np.random.default_rng(5)
    trains = _poisson(rng, 12, 1.0, 300.0)
    # unit 1 fires within 3 ms of 70 % of unit 0's spikes
    src = trains[0]
    trains[1] = np.sort(np.concatenate([src[rng.random(src.size) < 0.7] + 0.002, rng.uniform(0, 300.0, 40)]))
    kw = dict(duration=300.0, seed=7)
    out = [compute_families(_ctx(trains, **kw), ["sttc"], {"sttc": {"n_surrogates": 50}})["sttc"] for _ in range(2)]
    c = out[0].extra["connectivity"]
    assert c["bu"][0, 1] and c["bu"][1, 0]
    assert c["wu"][0, 1] > 0.3 and c["q"][0, 1] < 1e-3
    np.testing.assert_array_equal(c["q"], out[1].extra["connectivity"]["q"])
    assert out[0].arrays["sttc_wu"].values.shape == (12, 12)
    np.testing.assert_array_equal(out[0].arrays["sttc_bu"].values, c["bu"].astype(float))


def test_empty_and_single_spike_units():
    trains = [np.array([]), np.array([1.0]), np.array([1.001, 5.0, 9.0]), np.array([2.0, 3.0, 4.0, 9.001])]
    r = compute_families(_ctx(trains, 10.0, seed=2), ["sttc"], {"sttc": {"n_surrogates": 20}})["sttc"]
    c = r.extra["connectivity"]
    assert np.isnan(c["wu"][0, 1:]).all() and np.isnan(c["wu"][1:, 0]).all()
    assert np.isfinite(c["wu"][1, 2]) and not c["bu"][0].any()
    assert np.isnan(c["q"][0, 1])
    # all units silent: zero matrices as in MATLAB
    r0 = compute_families(_ctx([np.array([]), np.array([])], 10.0), ["sttc"])["sttc"]
    assert not r0.extra["connectivity"]["wu"].any() and not r0.extra["connectivity"]["bu"].any()


def test_percentile_and_other_surrogate_methods():
    rng = np.random.default_rng(9)
    trains = _poisson(rng, 8, 2.0, 100.0)
    for method in ("wrap", "Poisson"):
        r = compute_families(_ctx(trains, 100.0), ["sttc"],
                             {"sttc": {"n_surrogates": 20, "surrogate_method": method}})["sttc"]
        assert r.extra["connectivity"]["bu"].shape == (8, 8)
    r = compute_families(_ctx(trains, 100.0), ["sttc"],
                         {"sttc": {"n_surrogates": 40, "edge_test": "percentile"}})["sttc"]
    c = r.extra["connectivity"]
    assert "q" not in c and c["threshold"].shape == (8, 8)
    assert c["bu"][np.triu_indices(8, 1)].mean() < 0.2


def test_jitter_surrogate_properties():
    from deephys.features.sttc import _jitter
    rng = np.random.default_rng(0)
    bins = np.sort(rng.choice(100000, 3000, replace=False) + 1).astype(float)
    unit = np.zeros(bins.size)
    jit = _jitter(bins, unit, 100000, 60.0, rng)
    assert jit.min() >= 1 and jit.max() <= 100000
    assert np.unique(jit).size == bins.size  # spikes never merge
    assert 30 < np.std(jit - bins) < 70


def test_performance_150_units():
    rng = np.random.default_rng(11)
    trains = _poisson(rng, 150, 1.0, 600.0)
    ctx = _ctx(trains, 600.0, seed=3)
    compute_families(_ctx(trains[:5], 600.0), ["sttc"], {"sttc": {"n_surrogates": 2}})  # compile
    t0 = time.time()
    r = compute_families(ctx, ["sttc"])["sttc"]
    assert time.time() - t0 < 60
    assert r.extra["connectivity"]["wu"].shape == (150, 150)
