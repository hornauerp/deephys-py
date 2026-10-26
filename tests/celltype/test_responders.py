"""Responder calls against a MATLAB reference (responders_reference.mat) and synthetic cultures.

Deterministic stages (Spearman, stage-1/2 decisions, control-calibrated table and calls, the
Normal-null decision) are compared exactly. The permutation bootstrap is compared
statistically: MATLAB is unseeded and numpy draws other permutations.
"""

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import scipy.io as sio

from deephys.celltype import responders as R
from deephys.celltype.responders import ResponderParams, ResponseRule, call_responders

REF = Path(__file__).parent / "data" / "responders_reference.mat"
BIN = 10.0


# ---------------------------------------------------------------------------
# Reference fixture
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def ref():
    d = sio.loadmat(REF, squeeze_me=True, struct_as_record=False)
    return SimpleNamespace(**{k: v for k, v in d.items() if not k.startswith("__")})


@pytest.fixture(scope="module")
def data(ref):
    dur = float(ref.dur)
    rec_culture = dict(zip(ref.meta_rec, ref.meta_culture))
    rec_dose = dict(zip(ref.meta_rec, np.asarray(ref.meta_dose, float)))
    rec_constr = dict(zip(ref.meta_rec, np.asarray(ref.meta_construct, float)))
    rows, spikes = [], {}
    for st, u, r in zip(ref.spikes, ref.spike_unit, ref.spike_rec):
        st = np.atleast_1d(np.asarray(st, float))
        spikes[(u, r)] = st
        rows.append({"unit_key": u, "culture": rec_culture[r], "recording_id": r,
                     "dose": rec_dose[r], "firing_rate": len(st) / dur, "duration_s": dur,
                     "Construct": rec_constr[r]})
    rates = pd.DataFrame(rows)

    def counts(u, r, bin_size):
        edges = np.arange(0, dur + 1e-9, bin_size)
        return np.histogram(spikes[(u, r)], edges)[0]

    return rates, counts


def per_unit(block, field):
    s = pd.Series(np.atleast_1d(getattr(block, field)), index=list(block.unit))
    return s[~s.index.duplicated()]


FULL = ["C1", "C2", "C4"]  # cultures with >= 4 recordings


def in_cultures(index, cultures):
    return np.array([u[:2] in cultures for u in index])


def run(data, **kw):
    rates, counts = data
    return call_responders(rates, ResponderParams(bin_size=BIN, **kw), counts, seed=3)


# ---------------------------------------------------------------------------
# Deterministic parity
# ---------------------------------------------------------------------------

def test_spearman_with_ties_and_constant_column(ref):
    x = np.asarray(ref.sp_x, float)
    y = np.asarray(ref.sp_y, float)
    got = [R.spearman_rho(x, y[:, j]) for j in range(y.shape[1])]
    np.testing.assert_allclose(got, np.asarray(ref.sp_rho, float), atol=1e-12, equal_nan=True)


def test_rates_match_reference_fr_matrix(ref, data):
    rates, _ = data
    block = ref.s12_increase
    fm = np.asarray(block.fr_matrix, float)
    dose = np.asarray(block.fr_dose, float)
    for i, u in enumerate(block.fr_units):
        if u.startswith("C2"):  # duplicate dose: the reference keeps the later recording
            continue
        d = rates[rates.unit_key == u]
        for j, g in enumerate(dose):
            hit = d[d.dose == g]
            if len(hit):
                assert hit.firing_rate.iloc[0] == pytest.approx(fm[i, j])
            else:
                assert np.isnan(fm[i, j])


@pytest.mark.parametrize("name,direction", [("s12_increase", "increase"), ("s12_both", "both")])
def test_stage12_decisions_and_strength(ref, data, name, direction):
    block = getattr(ref, name)
    out = run(data, direction=direction, confirm=False)
    resp = per_unit(block, "resp").astype(bool)
    strength = per_unit(block, "strength")
    m = in_cultures(resp.index, FULL)
    assert m.sum() > 30
    pd.testing.assert_series_equal(out.loc[resp.index[m], "responsive"], resp[m],
                                   check_names=False, check_dtype=False)
    np.testing.assert_allclose(out.loc[resp.index[m], "strength"], strength[m], atol=1e-12,
                               equal_nan=True)
    assert out.loc[resp.index[m], "responsive"].sum() >= 8
    # monotone, partial, tied units are called; flat, bump, silent, small effect are not
    got = out["responsive"]
    assert got["C1u1"] and got["C1u11"] and got["C1u12"]
    assert not got["C1u8"] and not got["C1u9"]  # non-monotonic, silent
    assert out.loc["C1u8", "stage"] == "monotonicity" and out.loc["C1u9", "stage"] == "monotonicity"
    assert out.loc["C1u13", "rho"] != out.loc["C1u13", "rho"]  # only 3 valid doses: no rho


def test_washout_and_duplicate_dose(data):
    out = run(data, direction="increase", confirm=False)
    assert out.loc["C2u1", "responsive"]  # Inf-dose recording is not the max dose
    assert out.loc["C2u1", "fold_change"] == pytest.approx(
        data[0].query("unit_key == 'C2u1' and dose == 10").firing_rate.iloc[0]
        / data[0].query("unit_key == 'C2u1' and dose == 0").firing_rate.iloc[0])


def test_fold_change_definitions(data):
    rates, _ = data
    u = "C1u4"
    d = rates[rates.unit_key == u].sort_values("dose")
    base, high = d.firing_rate.iloc[0], d.firing_rate.iloc[-1]
    for direction, expect in [("increase", high / base), ("decrease", base / high),
                              ("both", max(high / base, base / high))]:
        out = run(data, direction=direction, confirm=False)
        assert out.loc[u, "fold_change"] == pytest.approx(expect)


def test_fold_change_zero_rate_floor():
    fc = R._fold_change(np.array([0.0, 2.0, np.nan]), np.array([1.0, 0.0, 1.0]), "increase", 0.01)
    assert fc[0] == pytest.approx(100.0)
    assert fc[1] == pytest.approx(0.005)
    assert np.isnan(fc[2])


def test_normal_null_decision_matches_fitdist(ref):
    inc, dec, p = R.normal_null_test(np.asarray(ref.nulls, float), np.asarray(ref.emp, float), 1e-3)
    np.testing.assert_allclose(p, np.asarray(ref.null_p, float), rtol=1e-8)
    emp = np.asarray(ref.emp, float)
    np.testing.assert_array_equal(inc, emp > np.asarray(ref.null_upper, float))
    np.testing.assert_array_equal(dec, emp < np.asarray(ref.null_lower, float))
    assert inc.any() and dec.any()


def test_control_calibrated_table_and_calls(ref, data):
    rates, counts = data
    for name, tfdr in [("cal", None), ("cal_fdr", 0.2)]:
        block = getattr(ref, name)
        params = ResponderParams(method="control_calibrated", direction="both", bin_size=BIN,
                                 control_filter=("Construct", 0), target_fdr=tfdr)
        out = call_responders(rates, params, counts)
        T = out.attrs["calibration_table"].set_index("unit_key")
        t = block.table
        key = list(t.unit)
        for col, mcol in [("fr0", "fr0"), ("frhigh", "frhigh"), ("lfc", "lfc"), ("lfcc", "lfcc"),
                          ("p", "p")]:
            np.testing.assert_allclose(T.loc[key, col], np.asarray(getattr(t, mcol), float),
                                       rtol=1e-9, atol=1e-12, equal_nan=True)
        assert len(T) == len(key)
        info = block.info
        for k in ("thr_inc", "thr_dec", "rate_inc_control", "rate_inc_treated",
                  "rate_dec_control", "rate_dec_treated", "fdr_inc", "fdr_dec"):
            assert out.attrs["calibration"][k] == pytest.approx(float(getattr(info, k)), rel=1e-9)
        resp = per_unit(block, "resp").astype(bool)
        pd.testing.assert_series_equal(out.loc[resp.index, "responsive"], resp,
                                       check_names=False, check_dtype=False)
        np.testing.assert_array_equal(out.loc[resp.index, "direction"],
                                      per_unit(block, "direction").to_numpy())
    assert out["responsive"].sum() >= 1


def test_control_calibrated_controls_series_equals_filter(data):
    rates, counts = data
    params = ResponderParams(method="control_calibrated", direction="both", bin_size=BIN,
                             control_filter=("Construct", 0))
    a = call_responders(rates, params, counts)
    cult = pd.Series({c: c == "C4" for c in rates.culture.unique()})
    b = call_responders(rates, params.model_copy(update={"control_filter": None}), counts,
                        controls=cult)
    pd.testing.assert_frame_equal(a, b, check_exact=False)
    with pytest.raises(ValueError):
        call_responders(rates, params.model_copy(update={"control_filter": None}), counts)


# ---------------------------------------------------------------------------
# Bootstrap
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("nc", [0, 1])
def test_bootstrap_vs_matlab(ref, nc):
    b = getattr(ref, f"boot_nc{nc}")
    pre, post = np.asarray(ref.pre_mat, float), np.asarray(ref.post_mat, float)
    r = R.bootstrap_firing_rate_response(pre, post, 20000, 1e-3, unit_wise_permutation=True,
                                         network_correction=bool(nc), rng=np.random.default_rng(5))
    mp = np.asarray(b.p, float)
    assert np.all(np.abs(r.p_values - mp) < 0.06)
    np.testing.assert_allclose(r.strength, np.asarray(b.strength, float), rtol=0.05, atol=0.02)
    clear = (mp < 1e-5) | (mp > 0.05)
    got_inc = np.isin(np.arange(len(mp)), r.increase)
    exp_inc = np.isin(np.arange(len(mp)) + 1, np.atleast_1d(b.increase))
    got_dec = np.isin(np.arange(len(mp)), r.decrease)
    exp_dec = np.isin(np.arange(len(mp)) + 1, np.atleast_1d(b.decrease))
    np.testing.assert_array_equal(got_inc[clear], exp_inc[clear])
    np.testing.assert_array_equal(got_dec[clear], exp_dec[clear])
    assert exp_inc.any()


def test_bootstrap_seeded_and_unit_wise_independent():
    rng = np.random.default_rng(0)
    pre = rng.poisson(2.0, (12, 20)).astype(float)
    post = rng.poisson(2.0, (12, 20)).astype(float)
    kw = dict(n_iter=600, alpha=0.05, unit_wise_permutation=True, network_correction=True)
    a = R.bootstrap_firing_rate_response(pre, post, rng=np.random.default_rng(1), **kw)
    b = R.bootstrap_firing_rate_response(pre, post, rng=np.random.default_rng(1), **kw)
    np.testing.assert_array_equal(a.p_values, b.p_values)
    c = R.bootstrap_firing_rate_response(pre, post, rng=np.random.default_rng(2), **kw)
    assert not np.array_equal(a.p_values, c.p_values)
    s = R.bootstrap_firing_rate_response(pre, post, 600, 0.05, rng=np.random.default_rng(1))
    assert s.p_values.shape == (12,)


def test_bootstrap_false_positive_rate_and_power():
    rng = np.random.default_rng(10)
    n, bins = 400, 20
    rate = rng.uniform(0.5, 6, n)[:, None]
    pre = rng.poisson(rate, (n, bins)).astype(float)
    post = rng.poisson(rate, (n, bins)).astype(float)
    r = R.bootstrap_firing_rate_response(pre, post, 1000, 0.05, unit_wise_permutation=True,
                                         rng=np.random.default_rng(11))
    fpr = (len(r.increase) + len(r.decrease)) / n
    assert 0.025 < fpr < 0.08
    post2 = rng.poisson(rate * 3, (n, bins)).astype(float)
    r2 = R.bootstrap_firing_rate_response(pre, post2, 1000, 1e-3, unit_wise_permutation=True,
                                          rng=np.random.default_rng(12))
    assert len(r2.increase) / n > 0.9 and len(r2.decrease) == 0


def test_silent_unit_has_no_evidence():
    pre = np.zeros((2, 10))
    post = np.zeros((2, 10))
    post[1] = 3
    r = R.bootstrap_firing_rate_response(pre, post, 500, 1e-3, rng=np.random.default_rng(0))
    assert r.p_values[0] == 1.0 and 0 in r.unchanged
    assert 1 in r.increase


# ---------------------------------------------------------------------------
# Full pipeline
# ---------------------------------------------------------------------------

def test_full_curve_agrees_with_matlab(ref, data):
    out = run(data, direction="increase")
    resp = per_unit(ref.full_increase, "resp").astype(bool)
    m = in_cultures(resp.index, FULL)
    mism = (out.loc[resp.index[m], "responsive"].to_numpy() != resp[m].to_numpy()).sum()
    assert mism <= 1
    assert out.loc["C1u1", "stage"] == "passed"
    assert out.loc["C1u1", "network_gain"] > 1.2  # population gain of the synthetic culture
    assert out.loc["C1u6", "stage"] in ("monotonicity", "fold_change", "bootstrap")
    assert out.loc[["C1u1", "C1u2", "C1u3", "C2u1", "C2u2"], "responsive"].all()
    assert not out.loc[["C1u4", "C1u5", "C2u3", "C2u4"], "responsive"].any()
    assert (out.loc[in_cultures(out.index, FULL), "method"] == "full_curve").all()


def test_seed_determinism(data):
    a = run(data)
    b = run(data)
    pd.testing.assert_frame_equal(a, b)
    rates, counts = data
    p = ResponderParams(bin_size=BIN)
    c = call_responders(rates, p, counts, seed=4)
    assert (a["p_value"].fillna(-1) != c["p_value"].fillna(-1)).any()


def test_direction_decrease_and_both(ref, data):
    dec = run(data, direction="decrease")
    assert dec.loc[["C1u4", "C1u5", "C2u3", "C2u4"], "responsive"].all()
    assert (dec.loc[dec.responsive & in_cultures(dec.index, FULL), "direction"] == "decrease").all()
    assert not dec.loc[["C1u1", "C2u1"], "responsive"].any()
    both = run(data, direction="both")
    assert both.loc[["C1u1", "C1u2"], "direction"].eq("increase").all()
    assert both.loc[["C1u4", "C1u5", "C2u3"], "direction"].eq("decrease").all()
    resp = per_unit(ref.full_both, "resp").astype(bool)
    m = in_cultures(resp.index, FULL)
    assert (both.loc[resp.index[m], "responsive"].to_numpy() != resp[m].to_numpy()).sum() <= 1


def test_fallback_to_two_window_below_min_recordings(data):
    out = run(data, direction="increase")
    c3 = out[[u.startswith("C3") for u in out.index]]
    assert (c3["method"] == "two_window").all()
    assert c3.loc[["C3u1", "C3u2", "C3u3"], "responsive"].all()
    assert not c3.loc[["C3u4", "C3u5", "C3u6", "C3u7", "C3u9", "C3u11"], "responsive"].any()
    assert c3.loc["C3u11", "p_value"] == 1.0  # silent
    dec = run(data, direction="decrease")
    assert dec.loc[["C3u4", "C3u5"], "responsive"].all()
    # a larger min_recordings pushes more cultures onto two_window
    out6 = run(data, min_recordings=7)
    assert (out6.loc[in_cultures(out6.index, ["C1"]), "method"] == "two_window").all()
    assert (out6.loc[in_cultures(out6.index, ["C2"]), "method"] == "full_curve").all()


def test_two_window_group_values_and_cutouts(data):
    out = run(data, method="two_window", pre_group_value=0.0, post_group_value=1.0)
    assert (out["method"] == "two_window").all()
    out = run(data, method="two_window", pre_cutout=(0.0, 100.0), post_cutout=(50.0, 200.0))
    assert out["responsive"].any()
    with pytest.raises(ValueError):
        run(data, method="two_window", post_cutout=(5.0, 100.0))


def test_requires_counts_for_confirmation(data):
    rates, _ = data
    with pytest.raises(ValueError):
        call_responders(rates, ResponderParams(bin_size=BIN))
    out = call_responders(rates, ResponderParams(bin_size=BIN, confirm=False,
                                                 method="full_curve", min_recordings=3))
    assert out["responsive"].any()


def test_metadata_method():
    rates = pd.DataFrame({
        "unit_key": ["a", "b", "c", "d"], "culture": "X", "recording_id": "r1", "dose": 0.0,
        "firing_rate": 1.0, "duration_s": 100.0, "CellType": ["I", "E", None, "NaN"]})
    out = call_responders(rates, ResponderParams(method="metadata", label_field="CellType",
                                                 responsive_value="I"))
    assert list(out.responsive) == [True, False, False, False]
    assert list(out.counterexample) == [False, True, False, False]
    assert list(out.strength) == [1.0, 0.0, 0.0, 0.0]
    assert (out.direction == "none").all()
    with pytest.raises(ValueError):
        call_responders(rates, ResponderParams(method="metadata", label_field="Nope",
                                               responsive_value="I"))


def test_fdr_and_strength_filter(data):
    base = run(data, direction="increase")
    strict = run(data, direction="increase", use_fdr=True, fdr_level=1e-12)
    assert strict.responsive.sum() <= base.responsive.sum()
    assert set(strict.loc[base.responsive & ~strict.responsive, "stage"]) <= {"fdr"}
    s = run(data, direction="increase", min_responsive_strength=0.999)
    assert s.responsive.sum() < base.responsive.sum()
    assert set(s.loc[base.responsive & ~s.responsive, "stage"]) == {"strength"}


def test_metadata_filter_restricts_cultures(data):
    rates, counts = data
    out = call_responders(rates, ResponderParams(bin_size=BIN), counts, metadata_filter=("Construct", 0))
    assert out.loc[[u for u in out.index if u.startswith("C4")], "method"].eq("full_curve").all()
    f = out[[u.startswith("C1") for u in out.index]]
    assert (f["stage"] == "filtered").all() and not f.responsive.any()


def test_response_rules_pool(data):
    rates, counts = data
    rates = rates.copy()
    rates["Arm"] = np.where(rates.culture == "C1", 1, 2)
    params = ResponderParams(bin_size=BIN, response_rules=(
        ResponseRule(field="Arm", value=1, direction="increase"),
        ResponseRule(field="Arm", value=2, direction="decrease")))
    out = call_responders(rates, params, counts, seed=1)
    assert out.loc["C1u1", "responsive"] and out.loc["C1u1", "rule"] == 1
    assert out.loc["C2u3", "responsive"] and out.loc["C2u3", "rule"] == 2
    assert out.loc["C2u3", "direction"] == "decrease" and out.loc["C2u3", "strength"] < 0
    assert not out.loc["C1u4", "responsive"] and out.loc["C1u4", "rule"] == 0
    with pytest.raises(ValueError):
        call_responders(rates, params, counts, metadata_filter=("Arm", 1))
