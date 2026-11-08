import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parents[1]))
from golden_io import list_cases, load_case  # noqa: E402

from deephys.features.common import peak_waveforms  # noqa: E402
from deephys.features.registry import FeatureContext, compute_families  # noqa: E402
from deephys.features.waveform import (FEATURE_NAMES, align_waveforms,  # noqa: E402
                                       transition_slope, waveform_features)

CASES = list_cases("computeWaveformFeatures")


@pytest.mark.parametrize("case", CASES)
def test_golden_features(case):
    g = load_case("computeWaveformFeatures", case)
    assert json.loads(g.outputs["feature_names"]) == FEATURE_NAMES
    got = waveform_features(g.inputs["norm_wf_matrix"].T, g.options["sampling_rate"])
    exp = g.outputs["features"]
    # Spline evaluation differs from MATLAB at the 1e-15 level; observed max relative
    # deviation 1.2e-14, so rtol 1e-9 leaves margin without hiding a real difference.
    np.testing.assert_array_equal(np.isnan(got), np.isnan(exp))
    np.testing.assert_allclose(got, exp, rtol=1e-9, atol=1e-12)


def test_golden_peak_waveforms_match_input():
    g = load_case("computeWaveformFeatures", "mock_templates_fs20000")
    ref, _, norm = peak_waveforms(g.inputs["templates"])
    np.testing.assert_array_equal(ref, g.inputs["peak_channel"].ravel().astype(int))
    np.testing.assert_allclose(norm, g.inputs["norm_wf_matrix"].T, rtol=1e-12, atol=1e-14)


def test_golden_cases_exported():
    assert len(CASES) == 3


# Alignment reference: MATLAB alignWaveformsFromData on the golden mock waveforms
# (82 samples x 20 units, 20 kHz), summarised; the Python output agreed with the full
# matrix to 4e-15.
def test_alignment_matches_matlab_summary():
    g = load_case("computeWaveformFeatures", "mock_templates_fs20000")
    a, t = align_waveforms(g.inputs["norm_wf_matrix"].T, 20000.0)
    assert a.shape == (20, 711)
    assert a.sum() == pytest.approx(-152.64281983935746, abs=1e-9)
    assert np.abs(a).sum() == pytest.approx(1304.51435753661, abs=1e-8)
    for (k, u), v in {(0, 0): -0.00209851024569598, (100, 2): -0.00326485850091898,
                      (350, 5): 0.0120716164832867, (500, 10): 0.00505872997678086,
                      (710, 19): 0.00250966609841665, (300, 3): 0.139883639980109,
                      (300, 7): 0.137720251487751}.items():
        assert a[u, k] == pytest.approx(v, abs=1e-12)
    assert (a.argmin(axis=1) == 150).all() and t[150] == 0
    assert t[1] - t[0] == pytest.approx(1 / 200000)


def test_alignment_with_zero_and_inverted_units():
    g = load_case("computeWaveformFeatures", "mock_templates_fs20000")
    w = g.inputs["norm_wf_matrix"].copy()
    w[:, 3] = 0
    w[:, 7] *= -1
    a, _ = align_waveforms(w.T, 20000.0)
    assert a.sum() == pytest.approx(-129.92494152194035, abs=1e-9)  # MATLAB
    assert not a[3].any() and a[7].argmin() == 230


def _templates(n_units=4, n_samples=82, n_ch=3):
    x = np.arange(n_samples)
    t = np.zeros((n_units, n_samples, n_ch))
    for u in range(n_units):
        t[u, :, u % n_ch] = (-np.exp(-0.5 * ((x - 30) / 2.0) ** 2) * (60 + 10 * u)
                             + 0.3 * np.exp(-0.5 * ((x - 42) / 5.0) ** 2) * (60 + 10 * u))
    return t


def _ctx(templates, **kw):
    n = templates.shape[0]
    return FeatureContext(unit_ids=np.arange(n) + 10, spike_times={}, duration=1.0,
                          sampling_frequency=20000.0, templates_raw=templates, **kw)


def test_family_runs_and_columns():
    t = _templates()
    ctx = _ctx(t, amplitude_uv=np.array([50.0, 60.0, 70.0, 80.0]), templates_uv=t * 0.1)
    res = compute_families(ctx, ["waveform"])["waveform"]
    assert list(res.unit.columns) == FEATURE_NAMES + ["Amplitude"]
    assert list(res.unit.index) == [10, 11, 12, 13]
    assert res.unit["Amplitude"].tolist() == [50, 60, 70, 80]
    assert res.unit[FEATURE_NAMES].notna().all().all()
    arr = res.arrays["waveform_aligned"]
    assert arr.values.shape == (4, arr.coords.size) and arr.unit == "s"
    # normalised features do not depend on the template scale
    uv = compute_families(_ctx(t, templates_uv=t * 0.1), ["waveform"], {"waveform": {"source": "uv"}})["waveform"]
    np.testing.assert_allclose(uv.unit[FEATURE_NAMES].to_numpy(), res.unit[FEATURE_NAMES].to_numpy(), rtol=1e-9)
    assert uv.unit["Amplitude"].isna().all()


def test_uv_source_needs_uv_templates():
    with pytest.raises(ValueError):
        compute_families(_ctx(_templates()), ["waveform"], {"waveform": {"source": "uv"}})


def test_zero_and_nan_templates():
    t = _templates()
    t[1] = 0
    t[2] = np.nan
    res = compute_families(_ctx(t), ["waveform"])["waveform"]
    z = res.unit.loc[11, FEATURE_NAMES]
    assert z["T2Pdelay"] == 0 and np.isnan(z[["Rise", "Decay", "HalfWidth", "Asymmetry", "T2Pratio"]]).all()
    assert res.unit.loc[12, FEATURE_NAMES].isna().all()
    al = res.arrays["waveform_aligned"].values
    assert np.isnan(al[2]).all() and not np.isnan(al[[0, 3]]).any()


def test_transition_slope_of_ramps():
    up = np.linspace(-1, 0.5, 11)  # 0.15 per sample
    assert transition_slope(up, 10.0) == pytest.approx(1.5)  # per ms at 10 samples per ms
    assert transition_slope(up[::-1], 10.0) == pytest.approx(-1.5)
    assert np.isnan(transition_slope(np.zeros(10), 10.0))
    assert np.isnan(transition_slope(np.array([1.0]), 10.0))


def test_transition_slope_spans_the_main_crossing():
    # an early wiggle through the 10 % level before the main transition is ignored
    x = np.array([0.0, 0.2, 0.0, 0.0, 0.25, 0.5, 0.75, 1.0])
    assert transition_slope(x, 1.0) == pytest.approx((0.9 - 0.1) / (7.6 - 4.4))  # 4.4: second 10 % crossing


def test_waveform_slopes_are_stable_under_round_off():
    rng = np.random.default_rng(0)
    t = np.linspace(0, 3, 40)
    wf = (0.3 * np.exp(-(t - 1.0) ** 2 / 0.02) - np.exp(-(t - 1.3) ** 2 / 0.03)
          + 0.4 * np.exp(-(t - 1.8) ** 2 / 0.05))
    wf = (wf / np.abs(wf).max())[None, :]
    ref = waveform_features(wf, 10000.0)[0]
    i = [FEATURE_NAMES.index("Rise"), FEATURE_NAMES.index("Decay")]
    for _ in range(20):
        got = waveform_features(wf * (1 + 1e-14 * rng.standard_normal(wf.shape)), 10000.0)[0]
        assert np.allclose(got[i], ref[i], rtol=1e-9, atol=0)
