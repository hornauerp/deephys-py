import numpy as np
import pytest

from deephys.features.activity import (ACTIVITY_COLUMNS, REGULARITY_COLUMNS, ActivityParams,
                                       RegularityParams, _binned_activity, _colon_edges,
                                       _find_peaks, activity, compute_regularity,
                                       network_regularity, unit_regularity)
from deephys.features.registry import FeatureContext, compute_families
from golden_io import list_cases, load_case


def _ctx(trains, duration=10.0):
    ids = np.arange(len(trains))
    return FeatureContext(unit_ids=ids, spike_times={i: np.asarray(t, float) for i, t in enumerate(trains)},
                          duration=duration, sampling_frequency=30000.0)


def _golden_ctx(g):
    t = g.inputs["spike_times"].ravel()
    u = g.inputs["spike_units"].ravel().astype(int)
    n = int(g.inputs["n_units"].item())
    return _ctx([t[u == i] for i in range(n)], float(g.inputs["duration"].item()))


@pytest.mark.parametrize("case", list_cases("computeActivityFeatures"))
def test_golden_activity_and_regularity(case):
    g = load_case("computeActivityFeatures", case)
    ctx = _golden_ctx(g)
    o = g.options
    a = activity(ctx, ActivityParams(fano_bin_width_s=o["FanoBinWidth"],
                                     lvr_refractory_s=o["RefractoryPeriod"])).unit
    ref = g.outputs["activity"]
    assert list(a.columns) == list(ref.columns) == list(ACTIVITY_COLUMNS)
    np.testing.assert_array_equal(np.isnan(a.values), np.isnan(ref.values))
    np.testing.assert_allclose(a.values, ref.values, rtol=1e-9, atol=1e-10, equal_nan=True)
    if "Regularity" in o:
        r = unit_regularity(ctx, RegularityParams(binning_s=o["Regularity"]["Binning"],
                                                  n_peaks=o["Regularity"]["N_peaks"])).unit
        rr = g.outputs["regularity"]
        assert list(r.columns) == list(rr.columns) == list(REGULARITY_COLUMNS)
        np.testing.assert_array_equal(np.isnan(r.values), np.isnan(rr.values))
        np.testing.assert_allclose(r["RegularityFrequency"], rr["RegularityFrequency"],
                                   rtol=1e-9, atol=1e-10, equal_nan=True)
        np.testing.assert_allclose(r["RegularityMagnitude"], rr["RegularityMagnitude"],
                                   rtol=1e-6, equal_nan=True)
        _check_fit(r["RegularityFit"].to_numpy(), rr["RegularityFit"].to_numpy())


def _check_fit(ours, ref):
    # MATLAB's exp1 start is random and few-point fits are often ill-conditioned (the optimum
    # lies at an infinite decay), where the stopping point depends on the start: well-conditioned
    # fits agree to ~1e-3, the others only in sign.
    ok = ~np.isnan(ref)
    np.testing.assert_array_equal(np.isnan(ours), np.isnan(ref))
    assert np.all(np.sign(ours[ok]) == np.sign(ref[ok]))
    close = np.isclose(ours[ok], ref[ok], rtol=1e-3)
    assert close.mean() >= 0.6


@pytest.mark.parametrize("case", list_cases("computeRegularity"))
def test_golden_compute_regularity(case):
    g = load_case("computeRegularity", case)
    f, m, b = compute_regularity(g.inputs["binned_signal"], g.options["binning"], g.options["n_peaks"])
    np.testing.assert_allclose(f, g.outputs["frequency"].item(), rtol=1e-12)
    np.testing.assert_allclose(m, g.outputs["magnitude"].item(), rtol=1e-6)
    ref = g.outputs["fit_coeff"].item()
    if np.isnan(ref):
        assert np.isnan(b)
    else:
        assert np.sign(b) == np.sign(ref)
        if case.startswith("sine"):
            np.testing.assert_allclose(b, ref, rtol=1e-3)


def test_registered_and_columns():
    ctx = _ctx([np.arange(0, 10, 0.1)])
    res = compute_families(ctx, ["activity", "unit_regularity", "network_regularity"])
    assert list(res["activity"].unit.columns) == list(ACTIVITY_COLUMNS)
    assert res["activity"].unit.index.name == "unit_id"
    assert set(res["network_regularity"].network) == {
        "NetworkRegularityFrequency", "NetworkRegularityMagnitude", "NetworkRegularityFit"}


@pytest.mark.parametrize("train", [[], [1.0], [1.0, 2.0]])
def test_few_spikes_all_nan(train):
    ctx = _ctx([train])
    assert activity(ctx, ActivityParams()).unit.isna().all(axis=None)
    assert unit_regularity(ctx, RegularityParams()).unit.isna().all(axis=None)


def test_three_spikes_partial_nan():
    a = activity(_ctx([[1.0, 2.0, 4.0]]), ActivityParams()).unit.iloc[0]
    assert a["FiringRate"] == pytest.approx(0.3)
    assert a["MeanInterSpikeInterval"] == pytest.approx(1.5)
    assert np.isnan(a["PartialAutocorrelation"]) and np.isnan(a["ISIBimodality"])
    assert a["LocalVariation"] == pytest.approx(3 * 1 / 9)
    assert a["CV2InterSpikeInterval"] == pytest.approx(2 / 3)


def test_identical_trains_and_regular_train():
    t = np.arange(0.05, 10, 0.1)
    a = activity(_ctx([t, t.copy()]), ActivityParams()).unit
    np.testing.assert_array_equal(a.iloc[0].to_numpy(), a.iloc[1].to_numpy())
    r = a.iloc[0]
    assert r["CVInterSpikeInterval"] == pytest.approx(0, abs=1e-6)
    assert r["LocalVariation"] == pytest.approx(0, abs=1e-6)
    assert r["RevisedLocalVariation"] == pytest.approx(0, abs=1e-6)


def test_duplicate_spike_times_zero_isi():
    a = activity(_ctx([[1.0, 1.0, 1.0, 1.0]]), ActivityParams()).unit.iloc[0]
    assert np.isnan(a["CVInterSpikeInterval"])
    assert np.isnan(a["CV2InterSpikeInterval"]) and np.isnan(a["RevisedLocalVariation"])


def test_colon_and_histcounts_edge_rules():
    assert len(_colon_edges(0.1, 60.0)) == 601
    assert len(_colon_edges(0.05, 60.0)) == 1201
    b = _binned_activity(np.array([0.0, 0.5, 1.0, 1.0, 1.2]), 1.0, 0.25)
    np.testing.assert_array_equal(b, [1, 0, 1, 2])  # t == duration is in the last bin; 1.2 dropped
    assert len(_binned_activity(np.array([0.1]), 1.0, 0.3)) == 4


def test_find_peaks_semantics():
    y = np.array([0, 1, 0, 2, 2, 0, 3, 1, 1, 4, 0, 1.0])
    # flat peak reported at its first sample; end points and rising/flat-only steps are not peaks
    np.testing.assert_array_equal(_find_peaks(y), [1, 3, 6, 9])
    assert _find_peaks(np.array([1.0, 2.0])).size == 0


def test_network_regularity_matches_pooled_unit_call():
    rng = np.random.default_rng(3)
    base = np.arange(0.2, 60, 0.5)
    trains = [base + rng.normal(0, 0.02, base.size) for _ in range(3)]
    ctx = _ctx(trains, 60.0)
    net = network_regularity(ctx, RegularityParams(binning_s=0.05, n_peaks=5)).network
    t, _ = ctx.sorted_spikes()
    b = _binned_activity(t, 60.0, 0.05)
    f, m, _ = compute_regularity(b / b.max(), 0.05, 5)
    assert net["NetworkRegularityFrequency"] == f == pytest.approx(2.0)
    assert net["NetworkRegularityMagnitude"] == pytest.approx(m)


def test_network_regularity_no_spikes():
    net = network_regularity(_ctx([[], []], 10.0), RegularityParams()).network
    assert net["NetworkRegularityFrequency"] == 0.0
    assert net["NetworkRegularityMagnitude"] == 0.0
    assert np.isnan(net["NetworkRegularityFit"])


def test_colon_matches_matlab_element_rule():
    from deephys.features.activity import _binned_activity, _colon

    e = _colon(0.0, 0.1, 600.0)
    assert e.size == 6001 and e[-1] == 600.0 and e[3000] == 300.0
    # second half is counted back from the end, as MATLAB does
    assert e[5999] == 600.0 - 0.1 and e[1] == 0.1
    # a spike on an edge computed that way lands in the bin above it
    t = np.array([e[5999]])
    assert _binned_activity(t, 600.0, 0.1)[5999] == 1
