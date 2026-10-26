"""Tests of the ``bursts`` family: golden parity with MATLAB and behaviour on small data.

Random-dependent steps of the detector (unit surrogates, null maps, chance estimates) cannot
reproduce MATLAB's streams. The golden checks therefore inject the unit removal and the null
statistics of the MATLAB run; burst spans and shapes are then compared exactly. The operating
point (N, threshold) among candidates of identical bursts depends on the chance estimate and
is only checked to be a valid grid value.
"""

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).parents[1]))

from golden_io import list_cases, load_case  # noqa: E402

from deephys.features import registry as reg  # noqa: E402
from deephys.features._bursts_detect import (DetectOptions, burst_shape,  # noqa: E402
                                             detect_network_bursts, level_basins)
from deephys.features.bursts import (BURST_FEATURE_NAMES, BurstParams, bursts,  # noqa: E402
                                     burst_fraction_spikes, burst_statistics, rmoutliers,
                                     smoothdata_lowess)
from deephys.features.registry import (FamilyParams, FamilyResult, FeatureContext,  # noqa: E402
                                       compute_families, register)

STATS_REF = {
    ('network', 'default'): [7.1199616106984109, 0.26720200977200648, 0.20000000000000001, 0.10000000000000001, 20.666666666666664, 0.094850359483612548, 0.045229951671305398, 6.0872332056609144, 20.551723799536163, 2.9915891636262124, 0.25835776015256151, 0.14022765445413654, 0.10304737466228886, 0.043107461529071855],
    ('network', 'nooutlier_bin0.01'): [7.1199616106984109, 0.26720200977200648, 0.12, 0.13, 36.666666666666664, 0.22160984284793331, 0.045229951671305398, 6.0872332056609144, 20.551723799536163, 2.9915891636262124, 0.25835776015256151, 0.14022765445413654, 0.10304737466228886, 0.043107461529071855],
    ('network', 'thr1_bin0.05'): [6.2250809088259942, 0.28894755646982162, 0.10000000000000001, 0.125, 28, 0.1689433971259951, 0.015713433673147956, 1.7011826670669197, 20.551723799536163, 2.9915891636262124, 0.25835776015256151, 0.14022765445413654, 0.10304737466228886, 0.043107461529071855],
    ('network_defaults_seed3', 'default'): [6.0466077331776589, 0.30829038441646617, 0.10000000000000001, 0.10000000000000001, 28, 0.32676446909280815, 0.10300587775485784, 3.3009533045963551, 25.464065177133559, 3.6213042075523161, 0.31181066129629897, 0.11569684022639137, 0.1235975526463875, 0.05298107129186036],
    ('network_defaults_seed3', 'nooutlier_bin0.01'): [6.759448900920173, 0.30829038441646617, 0.14000000000000001, 0.23000000000000001, 46.666666666666664, 0.22052772758199507, 0.10300587775485784, 5.7264828594248005, 25.464065177133559, 3.6213042075523161, 0.31181066129629897, 0.11569684022639137, 0.1235975526463875, 0.05298107129186036],
    ('network_defaults_seed3', 'thr1_bin0.05'): [7.7797435602647695, 0.2994479934012868, 0.10000000000000001, 0.10000000000000001, 33.666666666666671, 0.26538412115660781, 0.069926015828428847, 1.5495731977471034, 25.464065177133559, 3.6213042075523161, 0.31181066129629897, 0.11569684022639137, 0.1235975526463875, 0.05298107129186036],
    ('nested_subbursts', 'default'): [7.5232479702489456, 0.81582538877094457, 0.40000000000000002, 0.40000000000000002, 27.666666666666664, 0.36353835648778132, 0.077931099340240645, 6.1005380673033311, 14.779881994902038, 2.9667062535930304, 0.52244378061504015, 0.28091166503716991, 0.094309163289878484, 0.034789476049667201],
    ('nested_subbursts', 'nooutlier_bin0.01'): [7.5232479702489456, 0.81582538877094457, 0.35499999999999998, 0.38500000000000001, 53.333333333333336, 0.24583121422969781, 0.077931099340240645, 6.1005380673033311, 14.779881994902038, 2.9667062535930304, 0.52244378061504015, 0.28091166503716991, 0.094309163289878484, 0.034789476049667201],
    ('nested_subbursts', 'thr1_bin0.05'): [6.4954114108446461, 0.82327487721518366, 0.40000000000000002, 0.45000000000000001, 33.333333333333336, 0.35467881079017027, 0.025297327643148172, 1.7389052094088537, 14.779881994902038, 2.9667062535930304, 0.52244378061504015, 0.28091166503716991, 0.094309163289878484, 0.034789476049667201],
    ('coupling_tonic_10_surrogates', 'default'): [18.534392041142823, 0.23708677909506726, 0.10000000000000001, 0.10000000000000001, 19.833333333333332, 0.21677332267067156, 0.15207988940066905, 10.814018625794612, 18.767429345846857, 3.5033969924232582, 0.22490187283928798, 0.047326877309132875, 0.10617558725131371, 0.031278536973948334],
    ('coupling_tonic_10_surrogates', 'nooutlier_bin0.01'): [18.534392041142823, 0.23708677909506726, 0.029999999999999999, 0.115, 35, 0.23734906610564041, 0.15207988940066905, 10.814018625794612, 18.767429345846857, 3.5033969924232582, 0.22490187283928798, 0.047326877309132875, 0.10617558725131371, 0.031278536973948334],
    ('coupling_tonic_10_surrogates', 'thr1_bin0.05'): [18.534392041142823, 0.25405854151658858, 0.050000000000000003, 0.20000000000000001, 25.666666666666668, 0.31050917425557412, 0.021181868029482069, 2.3246548146657746, 18.767429345846857, 3.5033969924232582, 0.22490187283928798, 0.047326877309132875, 0.10617558725131371, 0.031278536973948334],
}
LOWESS_REF = {
    'lowessB': (8, [-0.031866681766479631, 0.072064587178229084, 0.18075918421269993, 0.29273118985465491, 0.43420552473115853, 0.5877271723807892, 0.73211276599994668, 0.83357772834778365, 0.86896215607628446, 0.83366376463859093, 0.73202589582741007, 0.58772884822640403, 0.43429070281543403, 0.29264351036095265, 0.17880108404492959, 0.10143259551113677, 0.05193313825683054, 0.022944921430124766, 0.010671833638140612, 0.0042528323693984058, 0.00035417381954967243, 0.0010140873497601526, 0.00022141624789429748, -0.00098190850475957342, -0.0019317210560018611]),
    'lowessC': (13, [0.14558878362668365, 0.19303900345243083, 0.24097893611593915, 0.28932899644245452, 0.33798712019173982, 0.38686418867601952, 0.43681197551300233, 0.4918983416275266, 0.54868852916181243, 0.60624343233461053, 0.6634981606342657, 0.71929112350496704, 0.77240075829579502, 0.82158845274796666, 0.86564566163856682, 0.90344277548640894, 0.93397701452123982, 0.95641652875921734, 0.97013800410386752, 0.97475540479954448, 0.97013800410386741, 0.95641652875921745, 0.93397701452124005, 0.90344277548640894, 0.86564566163856671, 0.82158845274796644, 0.77240075829579502, 0.71929112350496704, 0.66349816063426559, 0.60624343233461053, 0.54868852916181243, 0.4918983416275266, 0.43681197551300233, 0.38422215087920564, 0.33476331410909743, 0.2922464067512428, 0.2509325387897634, 0.20991230144593084, 0.16929533545107567, 0.12918576037359886, 0.089656508012770517]),
}


def _scalar(x):
    return float(np.ravel(x)[0])


def _golden_detect(name, seed=2, inject=True):
    g = load_case("detectNetworkBursts", name)
    det = g.options["detector"]
    d = dict(zip(det[::2], det[1::2]))
    kw = {}
    if "TonicMethod" in d:
        kw["tonic_method"] = d["TonicMethod"]
    if "NSurrogates" in d:
        kw["n_surrogates"] = d["NSurrogates"]
    if "N" in d:
        kw.update(n=d["N"], threshold=d["Threshold"])
    inj = None
    if inject and "Units" in g.outputs["info"] and len(g.outputs["info"]["Units"]):
        L = g.outputs["info"]["Landscape"]
        inj = {"removed": g.outputs["info"]["Units"]["Removed"].to_numpy().astype(bool),
               "null_stats": (np.ravel(L["NullMaxMean"]), np.ravel(L["NullMaxSD"]))}
    b, info = detect_network_bursts(
        g.inputs["spike_times"].ravel(), g.inputs["spike_units"].ravel().astype(int),
        _scalar(g.inputs["duration"]), DetectOptions(**kw), rng=np.random.default_rng(seed),
        inject=inj)
    return g, b, info


BURST_KEYS = ["T_start", "T_end", "T_peak", "Onset", "Offset", "Duration", "Rise", "Fall",
              "FWHM", "PeakRate", "NUnits", "NSpikes", "Superburst"]
DETECT_CASES = ["network", "network_defaults_seed3", "nested_subbursts",
                "coupling_tonic_10_surrogates", "no_network_bursts_control"]


@pytest.mark.parametrize("name", list_cases("burstShape") or ["default_level0p25"])
def test_burst_shape_golden(name):
    g = load_case("burstShape", name)
    kw = {k.lower(): v for k, v in g.options.items()}
    S = burst_shape(g.inputs["spike_times"].ravel(), g.inputs["T_start"].ravel(),
                    g.inputs["T_end"].ravel(), _scalar(g.inputs["duration"]), **kw)
    ref = g.outputs["shape"]
    assert list(S.columns) == list(ref.columns)
    np.testing.assert_allclose(S.to_numpy(), ref.to_numpy(), rtol=1e-9, atol=1e-10)


@pytest.mark.parametrize("name", DETECT_CASES + ["fixed_N_threshold"])
def test_detect_golden_deterministic(name):
    g, b, info = _golden_detect(name)
    ref = g.outputs["bursts"]
    assert b["T_start"].size == np.size(ref["T_start"])
    for k in BURST_KEYS:
        if np.size(ref.get(k, [])) == 0:
            continue
        np.testing.assert_allclose(np.asarray(b[k], float), np.ravel(ref[k]), rtol=1e-9,
                                   atol=1e-10, err_msg=k)
    assert b["Method"] in str(ref["Method"])
    if name == "fixed_N_threshold":
        assert b["best_N"] == 10 and b["best_ISI_N"] == 0.1
        return
    ri = g.outputs["info"]
    assert bool(info["Gate"]) == bool(_scalar(ri["Gate"]))
    assert info["MinBurstUnits"] == _scalar(ri["MinBurstUnits"])
    assert info["TonicMinRate"] == pytest.approx(_scalar(ri["TonicMinRate"]))
    if b["T_start"].size:  # operating point: a grid value (which one depends on chance draws)
        assert b["best_N"] in np.ravel(ri["Landscape"]["N"])
    # gain map of the data is deterministic given the kept units
    L, RL = info["Landscape"], ri["Landscape"]
    np.testing.assert_allclose(L["N"], np.ravel(RL["N"]))
    np.testing.assert_allclose(L["LogT"], np.ravel(RL["LogT"]), atol=1e-12)
    np.testing.assert_allclose(L["Gain"], RL["Gain"], atol=1e-12, equal_nan=True)


@pytest.mark.parametrize("name", DETECT_CASES)
def test_detect_golden_tables(name):
    g, b, info = _golden_detect(name)
    ri = g.outputs["info"]
    U, R = info["Units"], ri["Units"]
    for c in ["Unit", "NSpikes", "Rate", "Coupling", "Gini", "GiniRatio"]:
        np.testing.assert_allclose(U[c].to_numpy(float), R[c].to_numpy(float), rtol=1e-9,
                                   atol=1e-12, equal_nan=True, err_msg=c)
    for c in ["CouplingZ", "GiniZ"]:  # z against random surrogates: statistical only
        ok = U[c].notna() & R[c].notna()
        assert np.array_equal(U[c].isna(), R[c].isna())
        assert np.corrcoef(U[c][ok], R[c][ok])[0, 1] > (0.3 if c == "CouplingZ" else 0.8)
    if len(ri.get("Scales", [])):
        S, RS = info["Scales"], ri["Scales"]
        assert len(S) == len(RS)
        # (N, threshold, gain) of the operating point depend on chance draws
        cols = ["NBursts", "Level", "Contiguity", "Inside", "Contains"]
        for c in cols:
            np.testing.assert_allclose(S[c].to_numpy(float), RS[c].to_numpy(float), rtol=1e-6,
                                       equal_nan=True, err_msg=c)
        for a, r in zip(info["ScaleBursts"], ri["ScaleBursts"]):
            np.testing.assert_allclose(a, np.reshape(r, a.shape), atol=1e-10)
    if len(ri.get("Levels", [])):
        assert len(info["Levels"]) == len(ri["Levels"])
        np.testing.assert_array_equal(info["Levels"]["Main"],
                                     ri["Levels"]["Main"].astype(bool))


def test_detect_chance_sensitive_case_mostly_reproduced():
    # the coupling case is near the chance criterion: the K = 5 surrogate trains decide
    hits = 0
    for seed in range(1, 11):
        g, b, _ = _golden_detect("coupling_tonic_10_surrogates", seed=seed)
        r = np.ravel(g.outputs["bursts"]["T_start"])
        hits += b["T_start"].size == r.size and np.allclose(b["T_start"], r)
    assert hits >= 5


def test_detect_without_injection_finds_same_bursts():
    for name in ["network", "nested_subbursts"]:
        g, b, _ = _golden_detect(name, inject=False)
        np.testing.assert_allclose(b["T_start"], np.ravel(g.outputs["bursts"]["T_start"]))
        np.testing.assert_allclose(b["T_end"], np.ravel(g.outputs["bursts"]["T_end"]))
    g, b, info = _golden_detect("no_network_bursts_control", inject=False)
    assert b["T_start"].size == 0 and not info["Gate"]


def test_level_basins_two_peaks():
    A = np.full((6, 12), -1.0)
    A[2, 2] = 10
    A[2, 3] = 8
    A[3, 9] = 6
    lab, peak, prom = level_basins(A, 3.0, 0.25)
    assert lab[2, 2] == 1 and lab[3, 9] == 2
    assert prom[0] == pytest.approx(11) and peak.tolist() == [[2, 2], [3, 9]]


# ----------------------------------------------------------------------------- statistics

@pytest.mark.parametrize("name", ["network", "network_defaults_seed3", "nested_subbursts",
                                  "coupling_tonic_10_surrogates"])
@pytest.mark.parametrize("variant,kw", [
    ("default", dict(binning=0.1, outlier_method="median", outlier_threshold=5)),
    ("nooutlier_bin0.01", dict(binning=0.01, outlier_method="")),
    ("thr1_bin0.05", dict(binning=0.05, outlier_method="median", outlier_threshold=1))])
def test_burst_statistics_matlab(name, variant, kw):
    g = load_case("detectNetworkBursts", name)
    r = g.outputs["bursts"]
    s = burst_statistics(np.ravel(r["T_start"]), np.ravel(r["T_end"]),
                         g.inputs["spike_times"].ravel(), 30, **kw)
    assert list(s) == BURST_FEATURE_NAMES
    np.testing.assert_allclose(list(s.values()), STATS_REF[(name, variant)], rtol=1e-9)


def test_lowess_matches_matlab_default_window():
    ar = np.arange(1, 26)
    xb = np.exp(-0.5 * (ar - 9) ** 2 / 9) + 0.02 * np.cos(ar * 2.1)
    xc = np.exp(-0.5 * (np.arange(1, 42) - 20) ** 2 / 100)
    for key, x in (("lowessB", xb / xb.max()), ("lowessC", xc)):
        w, y = LOWESS_REF[key]
        np.testing.assert_allclose(smoothdata_lowess(x), y, rtol=1e-9, atol=1e-12)
    np.testing.assert_allclose(smoothdata_lowess(np.ones(10)), 1.0)


def test_rmoutliers_keeps_nan_and_handles_zero_mad():
    x = np.array([1, 2, 3, 4, 100, 2, 3, np.nan, 3, 2, 1, 3.0])
    out = rmoutliers(x, "median", 5)
    assert out.size == 11 and 100 not in out and np.isnan(out).sum() == 1
    np.testing.assert_array_equal(rmoutliers(np.array([3, 3, 3, 3, 5, 3.0]), "median", 5), 3)


def test_burst_statistics_few_bursts_nan():
    s = burst_statistics([1.0, 3.0], [1.5, 3.5], np.linspace(0, 5, 50), 3)
    assert all(np.isnan(v) for v in s.values())


def test_burst_fraction_hand_made():
    times = np.array([0.5, 1.0, 1.5, 2.5, 3.0, 5.0])
    units = np.array([0, 0, 1, 1, 1, 0])
    f = burst_fraction_spikes(times, units, 3, [1.0, 3.0], [2.0, 3.0])
    np.testing.assert_allclose(f[:2], [1 / 3, 2 / 3])  # closed intervals
    assert np.isnan(f[2])
    np.testing.assert_array_equal(burst_fraction_spikes(times, units, 3, [], []), 0)


# ----------------------------------------------------------------------------- family

class _P(FamilyParams):
    pass


@pytest.fixture
def families(monkeypatch):
    monkeypatch.setattr(reg, "REGISTRY", {})
    monkeypatch.setattr(reg, "load_builtin_families", lambda: None)

    @register("activity", "1", _P, ["unit"])
    def activity(ctx, p):
        n = pd.Series({int(u): len(ctx.spike_times[int(u)]) for u in ctx.unit_ids})
        return FamilyResult(unit=pd.DataFrame({"FiringRate": n / ctx.duration,
                                               "CVInterSpikeInterval": 1.0}))

    register("bursts", "1", BurstParams, ["unit", "network"], depends_on=["activity"])(bursts)


def _periodic_ctx(n_units=12, period=2.0, n_cycles=40, seed=0, background=0.2):
    rng = np.random.default_rng(seed)
    dur = period * n_cycles
    trains = {}
    for u in range(n_units):
        ev = [k * period + 0.7 + 0.005 * rng.standard_normal(6) for k in range(n_cycles)]
        bg = np.sort(rng.uniform(0, dur, int(background * dur)))
        trains[u] = np.sort(np.concatenate(ev + [bg]))
    return FeatureContext(unit_ids=np.arange(n_units), spike_times=trains, duration=dur,
                          sampling_frequency=3e4, seed=3)


def test_family_periodic_bursts(families):
    res = compute_families(_periodic_ctx(), ["bursts"], {"bursts": {"tonic_method": "none"}})
    r = res["bursts"]
    tab = r.extra["bursts"]
    assert len(tab) == 40
    np.testing.assert_allclose(np.diff(tab["T_peak"].to_numpy()), 2.0, atol=0.02)
    assert list(r.network) == BURST_FEATURE_NAMES
    assert r.network["MeanInterBurstInterval"] == pytest.approx(2.0, abs=0.1)
    assert r.unit.index.tolist() == list(range(12))
    assert (r.unit["BurstFractionSpikes"] > 0.5).all()
    assert (tab["Superburst"] == -1).all()


def test_family_deterministic_per_seed(families):
    a = compute_families(_periodic_ctx(), ["bursts"])["bursts"]
    b = compute_families(_periodic_ctx(), ["bursts"])["bursts"]
    pd.testing.assert_frame_equal(a.extra["bursts"], b.extra["bursts"])


def test_family_no_spikes(families):
    ctx = FeatureContext(unit_ids=np.arange(3), spike_times={i: np.empty(0) for i in range(3)},
                         duration=10.0, sampling_frequency=3e4)
    r = compute_families(ctx, ["bursts"])["bursts"]
    assert len(r.extra["bursts"]) == 0
    assert (r.unit["BurstFractionSpikes"] == 0).all()
    assert all(np.isnan(v) for v in r.network.values())


def test_family_single_unit(families):
    ctx = FeatureContext(unit_ids=np.array([7]), spike_times={7: np.arange(0, 100, 0.5)},
                         duration=100.0, sampling_frequency=3e4)
    r = compute_families(ctx, ["bursts"])["bursts"]
    assert len(r.extra["bursts"]) == 0
    assert list(r.unit.index) == [7] and r.unit["BurstFractionSpikes"].iloc[0] == 0


def test_family_fixed_n_threshold(families):
    r = compute_families(_periodic_ctx(), ["bursts"],
                         {"bursts": {"n": 10, "threshold": 0.2}})["bursts"]
    assert r.extra["bursts"].attrs["Method"] == "ISIN"
    assert len(r.extra["bursts"]) >= 40


def test_family_legacy_tonic_uses_activity(families):
    r = compute_families(_periodic_ctx(), ["bursts"], {"bursts": {"tonic_method": "legacy"}})
    assert len(r["bursts"].extra["bursts"]) == 40


def test_params_reject_unknown(families):
    with pytest.raises(ValueError):
        compute_families(_periodic_ctx(), ["bursts"], {"bursts": {"method": "ISIN"}})


def test_performance_large_network(families):
    rng = np.random.default_rng(1)
    n_units, dur = 300, 600.0
    centers = np.cumsum(rng.uniform(6, 12, 70))
    centers = centers[centers < dur - 1]
    trains = {}
    for u in range(n_units):
        bg = rng.uniform(0, dur, 700)
        ev = (centers[:, None] + 0.05 * rng.standard_normal((centers.size, 6))).ravel()
        trains[u] = np.sort(np.concatenate([bg, ev[rng.random(ev.size) < 0.6]]))
    ctx = FeatureContext(unit_ids=np.arange(n_units), spike_times=trains, duration=dur,
                         sampling_frequency=3e4)
    t0 = time.time()
    r = compute_families(ctx, ["bursts"])["bursts"]
    print("large network seconds", time.time() - t0)
    assert time.time() - t0 < 120
    assert len(r.extra["bursts"]) >= 0.8 * centers.size


def test_inter_firing_rate_ignores_touching_bursts():
    from deephys.features.bursts import burst_statistics

    st = np.sort(np.concatenate([np.linspace(0.0, 0.1, 20), np.linspace(0.1, 0.2, 20),
                                 [0.5, 0.6, 0.7], np.linspace(1.0, 1.1, 20)]))
    # bursts 1 and 2 touch (zero-length interval); the 0.2-1.0 gap holds three spikes
    f = burst_statistics([0.0, 0.1, 1.0], [0.1, 0.2, 1.1], st, n_units=2)
    assert np.isfinite(f["InterFiringRate"])
    assert f["InterFiringRate"] == pytest.approx(3 / (0.8 * 2))
