"""Burst-event E/I metrics against the MATLAB reference (``data/make_ei_reference.m``) and invariants.

Deterministic outputs (metric values, epoch rates, aligned traces, unit timing, rhythm) are
compared to ~1e-9. Random-null columns cannot reproduce MATLAB's streams: they are compared in
distribution (medians and tails within a fraction of the null spread, P values within sampling
error of 1000 draws).
"""

from pathlib import Path

import numpy as np
import pytest
from scipy.io import loadmat

from deephys.ei import (BURST_EI_METRICS, BurstEIParams, RhythmParams, UnitTimingParams,
                        burst_ei_metrics, burst_rhythm, burst_unit_timing,
                        cell_type_burst_feature_names, compute_cell_type_burst_ei, movmean,
                        timing_null_differences)

REF = loadmat(Path(__file__).parent / "data" / "ei_reference.mat", simplify_cells=True)
TOL = dict(rtol=1e-9, atol=1e-9)


def _case(name):
    d = REF[name]
    bursts = {"Onset": np.atleast_1d(d["on"]), "Offset": np.atleast_1d(d["off"]),
              "T_peak": np.atleast_1d(d["pk"]),
              "Superburst": np.atleast_1d(d["sb"]).astype(int) - 1}  # MATLAB 0 = none -> -1
    return (np.atleast_1d(d["st"]), np.atleast_1d(d["su"]).astype(int) - 1,
            np.atleast_1d(d["labels"]).astype(float), bursts, float(d["dur"]), d)


def _same(a, b, **kw):
    a, b = np.asarray(a, float), np.asarray(b, float)
    assert np.array_equal(np.isnan(a), np.isnan(b))
    np.testing.assert_allclose(a, b, **{**TOL, **kw}, equal_nan=True)


def _check_null_in_distribution(res, ref):
    """Python null (own random draws) against the MATLAB null of the same recording."""
    m = res.metrics
    nm, lo, hi = (ref[k] for k in ("null_median", "null_low", "null_high"))
    assert np.array_equal(np.isnan(m["NullMedian"]), np.isnan(nm))
    width = hi - lo
    sd = width / 3.92
    for col, val in (("NullMedian", nm), ("NullLow", lo), ("NullHigh", hi)):
        diff = np.abs(m[col].to_numpy() - val)
        tol = (0.5 * sd if col == "NullMedian" else 0.5 * width) + 1e-9
        bad = diff > tol
        assert not bad.any(), (col, m["Metric"][bad].tolist(), diff[bad], tol[bad])
    for col, key in (("PLower", "p_lower"), ("PUpper", "p_upper")):
        _same(m[col], ref[key], atol=0.1, rtol=0)


@pytest.mark.parametrize("case,n_null", [("main", 1000), ("freq", 500)])
def test_burst_ei_matches_matlab(case, n_null):
    st, su, lab, bursts, dur, d = _case(case)
    res = burst_ei_metrics(st, su, lab, bursts, dur, BurstEIParams(n_null=n_null), rng=1)
    ref = d["ei"]
    assert res.valid and bool(ref["valid"])
    assert list(res.metrics["Metric"]) == list(ref["names"]) == list(BURST_EI_METRICS)
    _same(res.metrics["Value"], ref["value"])
    assert (res.n_bursts, res.n_i, res.n_e, res.n_inner_bursts) == (
        ref["n_bursts"], ref["n_i"], ref["n_e"], ref["n_inner"])
    _same(res.rates.to_numpy(), ref["rates"])
    for f in ("Onset", "Peak", "Offset"):
        t, r = res.traces[f], ref["tr_" + f]
        for k, row in enumerate(("Time", "I", "E", "IE")):
            _same(t[row], r[k])
        assert t["IENullLow"].shape == t["Time"].shape
    _same(res.units.to_numpy()[:, 1:], ref["units"][:, 1:])
    _check_null_in_distribution(res, ref)


def test_burst_ei_options_match_matlab():
    st, su, lab, bursts, dur, d = _case("main")
    p = BurstEIParams(pre_window=0.2, post_window=0.25, margin=0.3, bin_size=0.02,
                      window=(-1.0, 1.2), smooth_bins=4, lead_window=(-0.4, 0.1),
                      min_window=(-0.1, 0.2), terminal_window=(-0.1, 0.3),
                      after_window=(0.05, 0.25), min_between=5, n_null=20, null_strata=3,
                      min_inner_bursts=4, min_units=2, min_bursts=4)
    res = burst_ei_metrics(st, su, lab, bursts, dur, p, rng=0)
    ref = d["ei_opts"]
    _same(res.metrics["Value"], ref["value"])
    _same(res.rates.to_numpy(), ref["rates"])
    assert res.n_inner_bursts == ref["n_inner"]


def test_burst_ei_invalid_and_nan_folds():
    st, su, lab, bursts, dur, d = _case("main")
    few = {k: v[:3] for k, v in bursts.items()}
    res = burst_ei_metrics(st, su, lab, few, dur, BurstEIParams(n_null=10))
    ref = d["ei_invalid"]
    assert not res.valid and not bool(ref["valid"])
    assert res.metrics["Value"].isna().all() and res.metrics["NullMedian"].isna().all()
    assert (res.n_bursts, res.n_i, res.n_e) == (ref["n_bursts"], ref["n_i"], ref["n_e"])
    # frequent bursts leave no interburst reference: folds undefined, timing measures not
    st, su, lab, bursts, dur, d = _case("freq")
    v = burst_ei_metrics(st, su, lab, bursts, dur, BurstEIParams(n_null=5), rng=0).metrics
    v = v.set_index("Metric")["Value"]
    assert v[[m for m in BURST_EI_METRICS if "Fold" in m]].isna().all()
    assert np.isfinite(v["IEMaxTime"]) and np.isnan(v["AntiPhase"])


@pytest.mark.parametrize("case", ["main", "freq"])
def test_unit_timing_matches_matlab(case):
    st, su, lab, bursts, dur, d = _case(case)
    t = burst_unit_timing(st, su, bursts, dur, n_units=lab.size)
    ref = d["timing"]
    assert list(t.columns) == list(ref["names"])
    _same(t.to_numpy()[:, 1:], ref["values"][:, 1:])
    assert (t["Unit"] == np.arange(lab.size)).all()


def test_unit_timing_options_and_extra_units():
    st, su, lab, bursts, dur, d = _case("main")
    t = burst_unit_timing(st, su, bursts, dur, UnitTimingParams(pre_window=0.5, post_window=0.2),
                          n_units=lab.size + 3)
    _same(t.to_numpy()[:, 1:], d["timing_opts"]["values"][:, 1:])
    assert t.iloc[-3:][["NSpikes", "Latency", "PreRatio"]].isna().sum().tolist() == [0, 3, 3]
    # default number of units: highest index + 1
    assert len(burst_unit_timing(st, su, bursts, dur)) == su.max() + 1


def _rhythm_check(res, ref):
    assert list(res.locked["Group"]) == list(np.atleast_1d(ref["locked_group"]))
    _same(res.locked.iloc[:, 1:].to_numpy(), np.atleast_2d(ref["locked"]))
    assert list(res.shared["Pair"]) == list(np.atleast_1d(ref["shared_pair"]))
    _same(res.shared.iloc[:, 1:].to_numpy(), np.atleast_2d(ref["shared"]))
    for g, tr in res.traces.items():
        r = ref["trace_" + g]
        for k, row in enumerate(("Time", "Mean", "Fast")):
            _same(tr[row], r[k])
    _same(res.spectra["Freq"], ref["freq"])
    for name, d in res.spectra.items():
        if name != "Freq":
            r = ref["spec_" + name.replace("-", "_")]
            _same(d.real, r[0])
            _same(d.imag, r[1])


def test_rhythm_matches_matlab():
    st, su, lab, bursts, dur, d = _case("main")
    groups = {"All": np.ones(lab.size, bool), "E": lab == 1, "I": lab == 2}
    res = burst_rhythm(st, su, groups, bursts, pairs=[("E", "I"), ("I", "E")])
    _rhythm_check(res, d["rhythm"])
    assert (res.shared["Lag"].to_numpy()[0] == pytest.approx(-res.shared["Lag"].to_numpy()[1],
                                                             abs=2e-2))
    p = RhythmParams(bin_size=0.004, smooth_sigma=0.04, locked_window=(-0.2, 0.4),
                     freq_lags=(0.03, 0.25), shared_window=0.3, n_shift=10, band=(4, 40),
                     nfft=512, min_bursts=8)
    _rhythm_check(burst_rhythm(st, su, groups, bursts, p, pairs=[("E", "I")]), d["rhythm_opts"])


def test_rhythm_too_few_units_is_nan():
    st, su, lab, bursts, dur, d = _case("main")
    groups = {"E": lab == 1, "I": np.isin(np.arange(lab.size), [20, 21])}
    res = burst_rhythm(st, su, groups, bursts, pairs=[("E", "I")])
    _rhythm_check(res, d["rhythm_few"])
    assert res.locked.set_index("Group").loc["I", ["Reliability", "Freq"]].isna().all()


def test_rhythm_halves_use_rng_only():
    st, su, lab, bursts, dur, d = _case("main")
    groups = {"E": lab == 1}
    a = burst_rhythm(st, su, groups, bursts, rng=3)
    b = burst_rhythm(st, su, groups, bursts, rng=3)
    c = burst_rhythm(st, su, groups, bursts, rng=4)
    assert a.shared.iloc[0]["Pair"] == "E halves"
    np.testing.assert_array_equal(a.shared.iloc[:, 1:].to_numpy(), b.shared.iloc[:, 1:].to_numpy())
    assert not np.array_equal(a.spectra["E halves"], c.spectra["E halves"])
    # locked structure does not depend on the draws
    _same(a.locked.iloc[:, 1:].to_numpy(), c.locked.iloc[:, 1:].to_numpy())


@pytest.mark.parametrize("case,n_null", [("main", 1000), ("freq", 500)])
def test_cell_type_burst_ei_matches_matlab(case, n_null):
    st, su, lab, bursts, dur, d = _case(case)
    ref = d["ct"]
    net, unit = compute_cell_type_burst_ei(st, su, lab, bursts, dur, BurstEIParams(n_null=n_null),
                                           seed=1)
    names, unit_names, metric_names = cell_type_burst_feature_names()
    assert list(net.columns) == names == list(ref["net_names"])
    assert list(unit.columns) == unit_names == list(ref["unit_names"])
    assert unit.shape == (lab.size, 5)
    _same(unit.to_numpy(), ref["unit"])
    # null-free columns exactly; _Excess columns (value minus a null median) statistically
    rn, pn = np.asarray(ref["net"], float).ravel(), net.iloc[0].to_numpy(float)
    exact = np.array([not n.endswith("_Excess") for n in names])
    _same(pn[exact], rn[exact])
    ex = ~exact
    assert np.array_equal(np.isnan(pn[ex]), np.isnan(rn[ex]))
    # spread of the null of each excess column from the Python draws
    nd = timing_null_differences(burst_unit_timing(st, su, bursts, dur, n_units=lab.size), lab,
                                 n_null, 5, np.random.default_rng(5))
    ei_sd = (REF[case]["ei"]["null_high"] - REF[case]["ei"]["null_low"]) / 3.92
    sd = {}
    for k, m in enumerate(metric_names):
        sd[f"BurstEI_{m}_Excess"] = ei_sd[k]
    for k, x in enumerate(["Latency", "Participation", "PreRatio", "InRatio", "PostRatio"]):
        sd[f"BurstUnit{x}_IminusE_Excess"] = np.nanstd(nd[:, k])
    for n, a, b in zip(np.array(names)[ex], pn[ex], rn[ex]):
        if np.isfinite(a):
            assert abs(a - b) <= 0.5 * sd[n] + 1e-9, (n, a, b, sd[n])


def test_degenerate_null_reproduces_the_value():
    """Each firing-rate stratum holds one population only: the null is the real split."""
    rng = np.random.default_rng(0)
    dur, n_e, n_i = 60.0, 6, 6
    on = np.arange(6.0, 54.0, 4.0)
    bursts = {"Onset": on, "Offset": on + 0.4, "T_peak": on + 0.2}
    trains, labels = [], []
    for u in range(n_e + n_i):
        base = (0.2 if u < n_e else 6.0) * (1 + 0.1 * u)  # every I unit fires faster than every E
        t = list(rng.uniform(0, dur, int(base * dur)))
        for b in on:
            t += list(b + rng.uniform(0, 0.4, 3 if u < n_e else 1))
        trains.append(np.sort(t))
        labels.append(1 if u < n_e else 2)
    su = np.repeat(np.arange(len(trains)), [t.size for t in trains])
    st = np.concatenate(trains)
    res = burst_ei_metrics(st, su, labels, bursts, dur, BurstEIParams(n_null=30, null_strata=2),
                           rng=0)
    m = res.metrics
    ok = m["Value"].notna()
    np.testing.assert_allclose(m.loc[ok, "NullMedian"], m.loc[ok, "Value"], rtol=1e-12)
    np.testing.assert_allclose(m.loc[ok, "NullLow"], m.loc[ok, "NullHigh"], rtol=1e-12)
    assert (m.loc[ok, "PLower"] == 1).all() and (m.loc[ok, "PUpper"] == 1).all()
    net, _ = compute_cell_type_burst_ei(st, su, labels, bursts, dur,
                                        BurstEIParams(n_null=10, null_strata=2), seed=0)
    excess = net[[c for c in net.columns if c.endswith("_Excess")]].to_numpy(float)
    assert np.nanmax(np.abs(excess)) < 1e-12 and np.isfinite(excess).any()


def test_rng_streams():
    st, su, lab, bursts, dur, _ = _case("main")
    p = BurstEIParams(n_null=40)
    a = burst_ei_metrics(st, su, lab, bursts, dur, p, rng=7).metrics
    b = burst_ei_metrics(st, su, lab, bursts, dur, p, rng=np.random.default_rng(7)).metrics
    c = burst_ei_metrics(st, su, lab, bursts, dur, p, rng=8).metrics
    np.testing.assert_array_equal(a["NullMedian"].to_numpy(), b["NullMedian"].to_numpy())
    assert not np.array_equal(a["NullMedian"].to_numpy(), c["NullMedian"].to_numpy())
    np.testing.assert_array_equal(a["Value"].to_numpy(), c["Value"].to_numpy())


def test_labels_swap_metrics():
    """Swapping E and I swaps the population quantities; contrasts invert."""
    st, su, lab, bursts, dur, _ = _case("main")
    swapped = np.where(lab == 1, 2.0, np.where(lab == 2, 1.0, np.nan))
    p = BurstEIParams(n_null=0)
    a = burst_ei_metrics(st, su, lab, bursts, dur, p).metrics.set_index("Metric")["Value"]
    b = burst_ei_metrics(st, su, swapped, bursts, dur, p).metrics.set_index("Metric")["Value"]
    for x in ("FoldIn", "FoldPre", "FoldPost"):
        np.testing.assert_allclose(a["I" + x], b["E" + x], rtol=1e-12)
        np.testing.assert_allclose(a["E" + x], b["I" + x], rtol=1e-12)
    for x in ("In", "Pre", "Post"):
        np.testing.assert_allclose(a["IEContrast" + x] * b["IEContrast" + x], 1.0, rtol=1e-12)
    np.testing.assert_allclose(a["IAfterRel"], b["EAfterRel"], rtol=1e-12)


def test_unlabelled_units_are_left_out():
    st, su, lab, bursts, dur, _ = _case("main")
    lab2 = lab.copy()
    lab2[[0, 1]] = np.nan  # two E units dropped from both populations
    p = BurstEIParams(n_null=0)
    a = burst_ei_metrics(st, su, lab, bursts, dur, p)
    b = burst_ei_metrics(st, su, lab2, bursts, dur, p)
    assert b.n_e == a.n_e - 2 and b.n_i == a.n_i
    np.testing.assert_allclose(a.rates.loc["I"], b.rates.loc["I"])
    assert not np.allclose(a.rates.loc["E"], b.rates.loc["E"])
    assert b.units["Label"].isna().sum() == a.units["Label"].isna().sum() + 2


def test_movmean_matches_matlab_windows():
    x = np.array([1.0, 2.0, 4.0, 8.0, 16.0])
    np.testing.assert_allclose(movmean(x, 3), [1.5, 7 / 3, 14 / 3, 28 / 3, 12.0])
    # even window: w / 2 points before, w / 2 - 1 after (MATLAB)
    y = movmean(x, 4)
    np.testing.assert_allclose(y, [(1 + 2) / 2, (1 + 2 + 4) / 3, (1 + 2 + 4 + 8) / 4,
                                   (2 + 4 + 8 + 16) / 4, (4 + 8 + 16) / 3])
    np.testing.assert_allclose(movmean(np.array([1.0, np.nan, 3.0]), 3, omitnan=True),
                               [1.0, 2.0, 3.0])
