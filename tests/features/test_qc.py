from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import scipy.io as sio

from deephys.features import registry as reg
from deephys.features.qc import QCParams, check_power, check_waveform, qc
from deephys.features.registry import (FamilyParams, FamilyResult, FeatureContext,
                                       compute_families, register)

REF = Path(__file__).parent / "data" / "qc_reference.mat"
NS, FS, DUR = 61, 20000.0, 100.0


def _wf(sigma=2.5, mu=20, pos=0.1, scale=30.0):
    x = np.arange(NS)
    return scale * (-np.exp(-0.5 * ((x - mu) / sigma) ** 2)
                    + pos * np.exp(-0.5 * ((x - mu - 2.5 * sigma) / (1.5 * sigma)) ** 2))


def _train(rate=5.0, seed=0, refractory=0.003, duration=DUR):
    rng = np.random.default_rng(seed)
    m = int(rate * duration)
    t = np.cumsum(refractory + rng.exponential(max(1 / rate - refractory, 1e-3), m))
    return t[t < duration]


def _ctx(n=5, **over):
    templates = np.zeros((n, NS, 3))
    for i in range(n):
        templates[i, :, i % 3] = _wf()
    kw = dict(unit_ids=np.arange(n) + 100, spike_times={100 + i: _train(seed=i) for i in range(n)},
              duration=DUR, sampling_frequency=FS, templates_raw=templates,
              amplitude_uv=np.full(n, 80.0))
    kw.update(over)
    return FeatureContext(**kw)


P = QCParams(n_units_min=1)


def _run(ctx, **params):
    return qc(ctx, P.model_copy(update=params))


def _flag(res, col):
    return res.unit.index[res.unit[col]].tolist()


def test_defaults_match_matlab():
    p = QCParams()
    assert (p.amplitude_uv, p.firing_rate_hz, p.rpv, p.refractory_period_s) == \
        ((20, 1000), (0.01, 100), 0.02, 0.002)
    assert (p.axon, p.noise, p.noise_cutout_ms, p.power_cutoff) == (0.8, 14, (-1, 1), 1.3)
    assert (p.min_spike_count, p.n_units_min, p.rate_reference) == (10, 10, "parent")
    with pytest.raises(ValueError):
        QCParams(bogus=1)


def test_baseline_passes_and_layout():
    res = _run(_ctx())
    assert res.unit.index.tolist() == [100, 101, 102, 103, 104]
    assert res.mask.all() and res.unit["pass"].all()
    assert res.extra == {"skipped": [], "reference": "recording"}
    assert res.unit.loc[100, "reference_channel"] == 0 and res.unit.loc[101, "reference_channel"] == 1
    assert res.unit.loc[100, "spike_count"] == len(_train(seed=0))


def test_power_flips_only_broad_unit():
    ctx = _ctx()
    ctx.templates_raw[3, :, 0] = _wf(sigma=12)  # 0.6 ms SD at 20 kHz
    res = _run(ctx)
    assert _flag(res, "bad_power") == [103] and res.unit["pass"].sum() == 4
    assert _flag(_run(ctx, power_cutoff=None), "bad_power") == []


def test_power_formula():
    # at 10 kHz: a single -1 sample has |fft|^2 = 1 in every bin, power 1 / 82
    w = np.array([-1.0] + [0.0] * 8)[None]
    assert check_power(w, 1.0 / 82 * 0.99)[0] and not check_power(w, 1.0 / 82 * 1.01)[0]
    # DC bin counts: a constant waveform of 16 samples has power 16^2 / 82
    c = 256 / 82
    assert check_power(np.ones((1, 16)), c * 0.99)[0] and not check_power(np.ones((1, 16)), c * 1.01)[0]
    # all-NaN waveform is not flagged
    assert not check_power(np.full((1, 8), np.nan), 0.0)[0]


def test_power_independent_of_sampling_rate_and_template_length():
    def spike(fs, length_ms):
        # trough at 0.6 ms, repolarisation over by 1.4 ms: inside the shortest window (2.1 ms)
        t = (np.arange(int(round(length_ms * fs / 1000))) - 0.6 * fs / 1000) / fs * 1000  # ms
        w = -np.exp(-0.5 * (t / 0.15) ** 2) + 0.3 * np.exp(-0.5 * ((t - 0.5) / 0.25) ** 2)
        return (w / np.abs(w).max())[None]

    def power(w, fs):  # smallest cut-off that passes the unit
        lo, hi = 0.0, 10.0
        for _ in range(50):
            mid = (lo + hi) / 2
            lo, hi = (mid, hi) if check_power(w, mid, fs)[0] else (lo, mid)
        return hi

    ref = power(spike(10000.0, 8.2), 10000.0)
    for fs, length in ((20000.0, 8.2), (30000.0, 8.2), (10000.0, 2.1), (20000.0, 3.05)):
        assert power(spike(fs, length), fs) == pytest.approx(ref, rel=0.02)


def test_amplitude_range():
    ctx = _ctx(amplitude_uv=np.array([80, 10.0, 1500, np.nan, 80]))
    res = _run(ctx)
    assert _flag(res, "bad_amplitude") == [101, 102, 103]
    assert res.unit.loc[104, "amplitude_uv"] == 80
    res = _run(ctx, amplitude_uv=(5, 2000))
    assert _flag(res, "bad_amplitude") == [103]  # NaN is bad when the criterion runs
    res = _run(_ctx(amplitude_uv=np.array([20.0, 1000.0, 80, 80, 80])))
    assert not res.unit["bad_amplitude"].any()  # bounds are inclusive


def test_amplitude_skip_rules():
    with pytest.warns(RuntimeWarning, match="no amplitude"):
        res = _run(_ctx(amplitude_uv=None))
    assert res.extra["skipped"] == ["amplitude"] and res.mask.all()
    with pytest.warns(RuntimeWarning, match="no amplitude"):
        _run(_ctx(amplitude_uv=np.full(5, np.nan)))
    for scale in (4.0, 6000.0):
        with pytest.warns(RuntimeWarning, match="implausible"):
            res = _run(_ctx(amplitude_uv=np.full(5, scale)))
        assert res.extra["skipped"] == ["amplitude"] and not res.unit["bad_amplitude"].any()
    # median exactly at the limits is plausible
    res = _run(_ctx(amplitude_uv=np.full(5, 5.0)))
    assert res.extra["skipped"] == [] and res.unit["bad_amplitude"].all()
    # switched off by the parameter: skipped without a warning
    res = _run(_ctx(amplitude_uv=np.full(5, 5.0)), amplitude_uv=None)
    assert res.extra["skipped"] == ["amplitude"]


def test_template_without_finite_values_is_bad():
    ctx = _ctx()
    ctx.templates_raw[2] = np.nan
    res = _run(ctx)
    assert _flag(res, "bad_amplitude") == [102] and res.unit.loc[102, "reference_channel"] == -1
    assert not res.mask[102] and res.mask.drop(102).all()
    res = _run(ctx, amplitude_uv=None)  # also when the amplitude criterion is off
    assert _flag(res, "bad_amplitude") == [102]


def test_firing_rate_and_spike_count():
    trains = {100 + i: _train(seed=i) for i in range(5)}
    trains[101] = np.array([1.0])  # 0.01 Hz is inside the range; no spikes below it
    trains[102] = np.array([])
    trains[103] = _train(rate=150, seed=9, refractory=0.0021)  # above 100 Hz
    trains[104] = trains[104][:9]  # 9 spikes: rate ok, count too low
    res = _run(_ctx(spike_times=trains))
    assert _flag(res, "bad_firing_rate") == [102, 103]
    assert _flag(res, "bad_spike_count") == [101, 102, 104]
    assert res.unit.loc[104, "firing_rate_hz"] == pytest.approx(0.09)
    assert _flag(_run(_ctx(spike_times=trains), min_spike_count=9), "bad_spike_count") == [101, 102]
    assert _flag(_run(_ctx(spike_times=trains), firing_rate_hz=None), "bad_firing_rate") == []


def test_rpv_strict_comparisons_and_fraction():
    trains = {100 + i: _train(seed=i) for i in range(5)}
    t = _train(rate=5, seed=3)[:101].copy()  # 100 ISIs
    for k in (10, 40, 70):
        t[k + 1] = t[k] + 0.001  # three violations: 0.03 > 0.02
    trains[103] = t
    res = _run(_ctx(spike_times=trains))
    assert _flag(res, "bad_rpv") == [103]
    assert res.unit.loc[103, "rpv_fraction"] == pytest.approx(np.sum(np.diff(t) < 0.002) / 100)
    assert res.unit.loc[100, "rpv_fraction"] == 0
    frac = float(res.unit.loc[103, "rpv_fraction"])
    assert _flag(_run(_ctx(spike_times=trains), rpv=frac), "bad_rpv") == []  # strict >
    # an ISI equal to the period is not a violation (strict <); one spike gives fraction 0
    exact = np.array([0.0, 0.25, 0.5, 0.75, 1.0])
    res = _run(_ctx(spike_times={**trains, 101: exact, 102: np.array([1.0])}),
               refractory_period_s=0.25, min_spike_count=0)
    assert res.unit.loc[101, "rpv_fraction"] == 0 and res.unit.loc[102, "rpv_fraction"] == 0
    res = _run(_ctx(spike_times={**trains, 101: exact}), refractory_period_s=0.2500001, min_spike_count=0)
    assert res.unit.loc[101, "rpv_fraction"] == 1.0
    assert _flag(_run(_ctx(spike_times=trains), rpv=None), "bad_rpv") == []


def test_axon_flag():
    ctx = _ctx()
    ctx.templates_raw[1, :, 1] = _wf(pos=1.2)  # positive peak 1.2x the trough
    assert _flag(_run(ctx), "is_axon") == [101]
    assert _flag(_run(ctx, axon=5.0), "is_axon") == []
    assert _flag(_run(ctx, axon=None), "is_axon") == []


def test_noisy_trough_location_and_slope_changes():
    ctx = _ctx(n=6)
    ctx.templates_raw[4, :, 1] = _wf(mu=45)  # trough far from the median trough sample
    assert _flag(_run(ctx), "is_noisy") == [104]
    ctx = _ctx(n=6)
    ctx.templates_raw[2, :, 2] = _wf() + np.random.default_rng(1).normal(0, 2.0, NS)
    assert _flag(_run(ctx), "is_noisy") == []  # default: more than 28 changes in 38 slopes
    assert _flag(_run(ctx, noise=5.0), "is_noisy") == [102]  # threshold 5 * 20 / 10 = 10
    assert _flag(_run(ctx, noise=None), "is_noisy") == []


def test_check_waveform_semantics():
    w = np.zeros((3, 21))
    w[:, 10] = -1.0
    w[1, 3] = 0.9  # positive peak 0.9
    ax, nz = check_waveform(w, 0.8, 14, (-1, 1), 1000.0)
    assert ax.tolist() == [False, True, False] and not nz.any()
    # a cut-out shorter than 3 samples flags nothing, even for a displaced trough
    w2 = w.copy(); w2[2, 10] = 0; w2[2, 18] = -1
    assert not check_waveform(w2, None, 14, (-1, 0), 1000.0)[1].any()
    assert check_waveform(w2, None, 14, (-1, 1), 1000.0)[1].tolist() == [False, False, True]
    # a trough on the first sample is left out of the median but is outside the window
    w3 = np.zeros((3, 21)); w3[0, 0] = -1; w3[1, 10] = -1; w3[2, 10] = -1
    assert check_waveform(w3, None, 14, (-1, 1), 1000.0)[1].tolist() == [True, False, False]
    # NaN waveform: no axon flag
    wn = np.full((2, 21), np.nan); wn[1, 10] = -1
    assert not check_waveform(wn, 0.8, 14, (-1, 1), 1000.0)[0].any()
    # half-way median trough sample rounds away from zero: 1-based troughs 10, 11, 12, 12
    # have median 11.5 -> 12, window 11..13 (rounding down would give 10..12)
    wh = np.zeros((4, 21))
    for k, tr in enumerate([10, 11, 12, 12]):
        wh[k, tr - 1] = -1
    assert check_waveform(wh, None, 14, (-1, 1), 1000.0)[1].tolist() == [True, False, False, False]


def test_rate_reference_parent_vs_recording():
    parent = {100 + i: _train(seed=i, duration=1000.0) for i in range(5)}
    window = {u: t[t < DUR] for u, t in parent.items()}
    window[101] = parent[101][:3]  # silenced in the window
    ctx = _ctx(spike_times=window, parent_spike_times=parent, parent_duration=1000.0)
    res = _run(ctx)
    assert res.extra["reference"] == "parent" and res.unit.loc[101, "pass"]
    assert res.unit.loc[101, "spike_count"] == len(parent[101])
    assert res.unit.loc[101, "firing_rate_hz"] == pytest.approx(len(parent[101]) / 1000.0)
    res = _run(ctx, rate_reference="recording")
    assert res.extra["reference"] == "recording" and _flag(res, "bad_spike_count") == [101]
    assert _run(_ctx()).extra["reference"] == "recording"  # no parent available
    with pytest.raises(ValueError):
        _run(_ctx(), rate_reference="x")


def test_too_few_units():
    ctx = _ctx(n=4)
    ctx.amplitude_uv[0] = 4000.0
    ctx.templates_raw[0, :, 0] = _wf(sigma=12)  # one failing unit
    with pytest.warns(RuntimeWarning, match="fewer than"):
        res = qc(ctx, QCParams(n_units_min=4))
    assert not res.mask.any() and res.unit["too_few_units"].all()
    assert _flag(res, "bad_power") == [100]  # per-criterion flags are kept
    res = qc(_ctx(n=4), QCParams(n_units_min=4))
    assert res.mask.all() and not res.unit["too_few_units"].any()


def test_compute_families_passes_only_good_units_on():
    class _P(FamilyParams):
        pass

    ctx = _ctx(amplitude_uv=np.array([80, 10.0, 80, 80, 80]))
    try:
        @register("qc_probe", "1", _P, ["unit"])
        def probe(c, p):
            return FamilyResult(unit=pd.DataFrame(index=pd.Index(c.unit_ids, name="unit_id")))

        res = compute_families(ctx, ["qc_probe", "qc"], {"qc": {"n_units_min": 1}})
        assert list(res)[0] == "qc"
        assert res["qc"].unit.shape[0] == 5
        assert res["qc_probe"].unit.index.tolist() == [100, 102, 103, 104]
    finally:
        reg.REGISTRY.pop("qc_probe", None)


@pytest.mark.skipif(not REF.exists(), reason="MATLAB QC reference not generated")
def test_matches_matlab_reference():
    # Reference produced by MATLAB DeePhys RecordingProcessor.runQC, one criterion at a time
    d = sio.loadmat(REF)
    n = d["templates"].shape[0]
    su = d["spike_units"].ravel().astype(int)
    st = d["spike_times"].ravel()
    ctx = FeatureContext(unit_ids=np.arange(n), spike_times={u: st[su == u + 1] for u in range(n)},
                         duration=d["duration"].item(), sampling_frequency=d["fs"].item(),
                         templates_raw=d["templates"], amplitude_uv=d["amplitude_uv"].ravel())
    no_wf = ~np.isfinite(d["templates"]).any(axis=(1, 2))
    assert no_wf.sum() == 1
    off = dict(amplitude_uv=None, firing_rate_hz=None, rpv=None, axon=None, noise=None,
               power_cutoff=None, min_spike_count=0, n_units_min=0, rate_reference="recording")
    # power reference: MATLAB runQC at the file's cut-off (power_reference.m, validation notes)
    on = dict(bad_power=("power_cutoff", float(d["power_cutoff"].item())), bad_amplitude=("amplitude_uv", (20.0, 1000.0)),
              bad_firing_rate=("firing_rate_hz", (0.01, 100.0)), bad_rpv=("rpv", 0.02),
              is_axon=("axon", 0.8), is_noisy=("noise", 14.0), bad_spike_count=("min_spike_count", 10))
    for col, (key, val) in on.items():
        res = qc(ctx, QCParams(**{**off, key: val}))
        # runQC always rejects templates without finite values through the amplitude check
        expected = d[col].ravel().astype(bool)
        expected_own = expected & ~no_wf
        assert expected_own.any() or col == "bad_amplitude", col
        res.unit[col] |= no_wf
        assert expected.any() and not expected.all(), col
        np.testing.assert_array_equal(res.unit[col].to_numpy(), expected, err_msg=col)
    for nu in (1, 10):
        res = qc(ctx, QCParams(n_units_min=nu, rate_reference="recording"))
        np.testing.assert_array_equal(res.mask.to_numpy(), d[f"pass_nunits{nu}"].ravel().astype(bool))
