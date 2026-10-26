"""Cell-type features against the MATLAB reference (``data/make_features_reference.m``) and invariants."""

import warnings
from pathlib import Path

import numpy as np
import pytest
from scipy.io import loadmat

from deephys.celltype.features import (
    FeatureParams,
    adapt_acgs,
    build_features,
    finite_columns,
    harmonize_acgs,
    harmonize_waveforms,
    normalize_acgs,
    select_acg_smoothing,
    smooth_acgs,
    transform_external,
)
from deephys.features.acg import compute_acg

REF = loadmat(Path(__file__).parent / "data" / "features_reference.mat", simplify_cells=True)
N = int(REF["n"])
RT = dict(rtol=1e-9, atol=1e-12)

CONFIGS = {
    # MATLAB's defaults; the automatic smoothing is set explicitly since Python defaults to none
    "default": (dict(acg_smoothing="auto"), True, False),
    "reference": (dict(acg_smoothing="auto"), True, True),
    "nogroup": (dict(acg_normalization="baseline", waveform_edge_mode="zero",
                     waveform_target_sampling_rate=60000.0, waveform_pre_trough_ms=0.5,
                     waveform_post_trough_ms=1.0, acg_bin_size=0.001, acg_lag=0.05,
                     acg_smoothing=1.0, acg_weight=2.0, waveform_weight=0.5), False, False),
    "trim": (dict(waveform_edge_mode="trim", acg_smoothing=0.0, waveform_target_sampling_rate=60000.0,
                  waveform_post_trough_ms=1.0, acg_bin_size=0.001, acg_lag=0.05), True, False),
    "featsel": (dict(waveform_target_sampling_rate=60000.0, acg_bin_size=0.001, acg_lag=0.05,
                     acg_smoothing=0.5, feature_selection=True), True, False),
}


def _inputs(p):
    wf = REF["wf"].T
    sr = np.atleast_1d(REF["sr"]).astype(float)
    trains = list(REF["trains"])
    acg = np.array([compute_acg(t, p.acg_bin_size, p.acg_lag, 20000.0) for t in trains])
    return wf, sr, trains, acg


def _build(name):
    kw, grp, use_ref = CONFIGS[name]
    p = FeatureParams(**kw)
    wf, sr, trains, acg = _inputs(p)
    g = np.array(REF["groups"]) if grp else None
    ref = np.atleast_1d(REF["is_ref"]).astype(bool) if use_ref else None
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        f = build_features(wf[:N], sr[:N], acg[:N], p.acg_bin_size, p.acg_lag, g, p,
                           reference_mask=ref, spike_trains=trains[:N])
    return f, p, (wf, sr, acg)


@pytest.mark.parametrize("name", list(CONFIGS))
def test_matches_matlab(name):
    ref = REF[name]
    f, p, _ = _build(name)
    np.testing.assert_allclose(f.acg_sigma_ms, ref["sigma_ms"], **RT)
    np.testing.assert_allclose(f.waveforms, ref["aligned"].T, **RT)
    np.testing.assert_allclose(f.acgs, ref["norm_acgs"].T, **RT)
    np.testing.assert_allclose(f.X_pergroup, ref["X_pergroup"], **RT)
    np.testing.assert_array_equal(f.stats.nan_cols, np.atleast_1d(ref["nan_cols"]).astype(bool))
    np.testing.assert_allclose(f.stats.mu, ref["mu"], **RT)
    np.testing.assert_allclose(f.stats.sigma, ref["sd"], **RT)
    np.testing.assert_allclose(f.stats.scale, ref["scale"], **RT)
    np.testing.assert_array_equal(f.stats.selection_mask, np.atleast_1d(ref["fsel"]).astype(bool))
    np.testing.assert_allclose(f.X_normalized, ref["X_all"], **RT)
    np.testing.assert_allclose(f.X, ref["X_fin"], **RT)
    assert f.window_samples[0] + f.window_samples[1] + 1 == ref["win_n"]
    assert list(f.fallback_groups) == [int(i) - 1 for i in np.atleast_1d(ref["fallback"])]


def test_smoothing_selection_matches_matlab():
    p = FeatureParams()
    _, _, trains, acg = _inputs(p)
    sigma, info = select_acg_smoothing(trains[:N], acg[:N], p.acg_bin_size, p.acg_lag)
    ref = REF["default"]
    np.testing.assert_allclose(info["error"], ref["sel_error"], rtol=1e-9)
    assert info["sigma_half_ms"] == ref["sel_half"]
    np.testing.assert_allclose(sigma, ref["sigma_ms"], **RT)


@pytest.mark.parametrize("name", ["default", "reference", "nogroup", "featsel"])
def test_external_matches_matlab(name):
    f, p, (wf, sr, acg) = _build(name)
    ge = np.array(REF["groups_e"]) if CONFIGS[name][1] else None
    Xe = transform_external(f, wf[N:], sr[N:], acg[N:], p.acg_bin_size, p.acg_lag, groups=ge)
    np.testing.assert_allclose(Xe, REF[name]["Xe_fin"], **RT)


def test_external_equals_training_transform():
    # without the group step the stored statistics reproduce the training rows
    f, p, (wf, sr, acg) = _build("nogroup")
    ok = np.isfinite(f.X_raw).all(axis=1)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        Xe = transform_external(f, wf[:N][ok], sr[:N][ok], acg[:N][ok], p.acg_bin_size, p.acg_lag)
    np.testing.assert_allclose(Xe, f.X[ok], **RT)


def test_trim_external_uses_training_window():
    f, p, (wf, sr, acg) = _build("trim")
    assert f.waveforms.shape[1] == 13  # narrowed by the shortest unit
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        Xe = transform_external(f, wf[N:], sr[N:], acg[N:], p.acg_bin_size, p.acg_lag,
                                groups=np.array(REF["groups_e"]))
    assert Xe.shape[1] == f.X.shape[1]


@pytest.mark.parametrize("sr", [10000.0, 20000.0, 30000.0])
def test_fixed_length_for_any_sampling_rate(sr):
    t = np.arange(int(sr * 0.003)) / sr * 1000
    w = -np.exp(-(((t - 1.0) / 0.15) ** 2)) + 0.3 * np.exp(-(((t - 1.6) / 0.4) ** 2))
    W, tms = harmonize_waveforms([w, 3 * w], sr, FeatureParams())
    assert W.shape == (2, 361) and tms.size == 361
    assert tms[0] == pytest.approx(-1.0) and tms[-1] == pytest.approx(2.0)
    np.testing.assert_allclose(np.abs(W).max(axis=1), 1.0)
    assert np.argmin(W[0]) == 120  # trough at t = 0
    np.testing.assert_allclose(W[0], W[1], atol=1e-12)


def test_short_waveform_edge_padding_and_modes():
    t = np.arange(25)
    w = -np.exp(-(((t - 8) / 2) ** 2)) + 0.3 * np.exp(-(((t - 14) / 4) ** 2))
    We, _ = harmonize_waveforms([w], 20000.0, FeatureParams(waveform_edge_mode="edge"))
    Wz, _ = harmonize_waveforms([w], 20000.0, FeatureParams(waveform_edge_mode="zero"))
    assert We.shape == Wz.shape == (1, 361)
    assert We[0, 0] == We[0, 5] and We[0, -1] == We[0, -5]  # held boundary values
    assert Wz[0, 0] == 0 and Wz[0, -1] == 0
    with pytest.warns(UserWarning):
        Wn, _ = harmonize_waveforms([np.array([-3.0, 0.5]), np.zeros(30), np.array([])], [100000.0, 20000.0, 20000.0])
    assert np.isnan(Wn).all()


def test_nan_padded_matrix_and_per_unit_rates():
    a = -np.exp(-(((np.arange(60) - 20) / 3) ** 2))
    b = -np.exp(-(((np.arange(40) - 14) / 2) ** 2))
    M = np.full((2, 60), np.nan)
    M[0], M[1, :40] = a, b
    W1, _ = harmonize_waveforms(M, [20000.0, 10000.0])
    W2, _ = harmonize_waveforms([a, b], np.array([20000.0, 10000.0]))
    np.testing.assert_array_equal(W1, W2)


def test_acg_harmonize_validation_and_adapt():
    a = np.random.default_rng(0).poisson(5, (4, 401)).astype(float)
    np.testing.assert_array_equal(harmonize_acgs(a, 0.0005, 0.1), a)
    with pytest.raises(ValueError, match="mismatch"):
        harmonize_acgs(a[:, :400], 0.0005, 0.1)
    out = harmonize_acgs(a, 0.0005, 0.1, FeatureParams(acg_bin_size=0.001, acg_lag=0.05))
    assert out.shape == (4, 101)
    np.testing.assert_allclose(out[:, 50], 0.5 * a[:, 199] + a[:, 200] + 0.5 * a[:, 201])
    assert adapt_acgs(a, 0.0005, 0.1, 0.0007, 0.05) is None
    with pytest.raises(ValueError, match="cannot be adapted"):
        harmonize_acgs(a[:, :201], 0.001, 0.1, FeatureParams())  # coarser than the target


def test_smoothing_and_normalisation_properties():
    a = np.zeros((1, 401))
    a[0, 200] = 50.0
    a[0, 210] = 10.0
    s = smooth_acgs(a, 1.0, 0.0005)
    assert s[0, 200] == 50.0 and s[0, 210] < 10.0 and s[0, 209] > 0
    np.testing.assert_array_equal(smooth_acgs(a, 0.0, 0.0005), a)
    n = normalize_acgs(np.array([[0.0, 2.0, 4.0], [0.0, 0.0, 0.0]]))
    np.testing.assert_array_equal(n, [[0, 0.5, 1], [0, 0, 0]])


def test_auto_smoothing_needs_spike_trains():
    wf = [-np.exp(-(((np.arange(80) - 26) / 3) ** 2))] * 3
    with pytest.raises(ValueError, match="spike_trains"):
        build_features(wf, 20000.0, np.ones((3, 401)), 0.0005, 0.1,
                       params=FeatureParams(acg_smoothing="auto"))


def test_default_is_unsmoothed_and_needs_no_spike_trains():
    wf = [-np.exp(-(((np.arange(80) - 26) / 3) ** 2))] * 3
    acg = np.random.default_rng(0).poisson(5.0, (3, 401)).astype(float)
    f = build_features(wf, 20000.0, acg, 0.0005, 0.1)
    assert FeatureParams().acg_smoothing == 0.0 and f.acg_sigma_ms == 0.0
    np.testing.assert_array_equal(f.acgs, normalize_acgs(acg))


def test_group_weights_equalise_groups():
    f, *_ = _build("default")
    for m in (f.is_acg, f.is_waveform):
        ratio = (f.X[:, m] ** 2).sum(axis=1) / (f.X_normalized[:, m] ** 2).sum(axis=1)
        np.testing.assert_allclose(ratio, 1.0 / m.sum(), rtol=1e-9)
    assert finite_columns(f.X, f.X).all()
