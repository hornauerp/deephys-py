"""Unit quality control: template, amplitude and spike-train criteria.

Port of MATLAB DeePhys ``RecordingProcessor.runQC`` and its ``check*`` functions. Label
based filtering (Kilosort labels, Bombcell) happens earlier, in the curate stage.
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd

from .common import peak_waveforms
from .registry import FamilyParams, FamilyResult, FeatureContext, register


class QCParams(FamilyParams):
    """Thresholds of the unit QC; ``None`` disables a criterion (defaults as MATLAB DeePhys)."""

    amplitude_uv: tuple[float, float] | None = (20.0, 1000.0)
    firing_rate_hz: tuple[float, float] | None = (0.01, 100.0)
    rpv: float | None = 0.02  # max fraction of inter-spike intervals shorter than the period
    refractory_period_s: float = 0.002
    axon: float | None = 0.8  # max (positive peak / negative peak) of the normalised waveform
    noise: float | None = 14.0  # max slope changes in the cut-out, defined at 10 kHz
    noise_cutout_ms: tuple[float, float] = (-1.0, 1.0)
    power_cutoff: float | None = 1.3  # on the reference grid of check_power
    min_spike_count: int = 10
    n_units_min: int = 10
    rate_reference: str = "parent"  # "parent" | "recording"


def _round_half_away(x: float) -> float:
    return float(np.sign(x) * np.floor(np.abs(x) + 0.5))


POWER_REF_FS = 10000.0  # grid the power cut-off was set on: Kilosort 2.5 templates at 10 kHz
POWER_REF_SAMPLES = 82


def check_power(norm_wf: np.ndarray, cutoff: float, fs: float = POWER_REF_FS) -> np.ndarray:
    """Bad if the largest spectral power of the normalised waveform exceeds ``cutoff``.

    ``power[k] = |FFT(w)[k]|^2 / 82 * (10 kHz / fs)^2`` for the bins up to 5 kHz (DC
    included) of the waveform ``w`` sampled at ``fs`` and zero-padded to at least 8.2 ms: the
    power the same spike has as an 82-sample template at 10 kHz, where the cut-off was set,
    on that template's frequency grid. ``|FFT|^2 / n`` itself grows with the sampling rate
    and shrinks with the template length, so a fixed cut-off rejected most realistic units at
    20 kHz and short Kilosort 4 templates more often than long ones. The unit is bad if
    ``max_k power[k] > cutoff``. Waveforms without finite values give NaN power and are not
    flagged here. ``norm_wf`` is ``[unit, sample]``.
    """
    n = max(norm_wf.shape[1], int(round(POWER_REF_SAMPLES * fs / POWER_REF_FS)))
    keep = np.abs(np.fft.fftfreq(n, 1.0 / fs)) <= POWER_REF_FS / 2
    power = (np.abs(np.fft.fft(norm_wf, n=n, axis=1)[:, keep]) ** 2 / POWER_REF_SAMPLES
             * (POWER_REF_FS / fs) ** 2)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        mx = np.nanmax(power, axis=1) if power.size else np.empty(norm_wf.shape[0])
    return mx > cutoff


def check_waveform(norm_wf: np.ndarray, axon: float | None, noise: float | None,
                   noise_cutout_ms: tuple[float, float], fs: float
                   ) -> tuple[np.ndarray, np.ndarray]:
    """Axonal and noisy flags from the normalised peak waveforms ``[unit, sample]``.

    Axonal: ``-max(w) / min(w) > axon``. Noisy: the median 1-based trough sample over units
    whose trough is not the first sample (``avg_peak``, which may be a half) defines a window
    ``round(avg_peak) + cutout * fs/1000`` clipped to the waveform; a unit is noisy if its
    trough lies outside the window or the number of sign changes of the waveform slope in the
    window exceeds ``noise * (fs/1000) / 10``. Windows of fewer than 3 samples flag nothing.
    """
    n_units, n_samples = norm_wf.shape
    none = np.zeros(n_units, dtype=bool)
    with np.errstate(all="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        if axon is None or n_units == 0:
            is_axon = none.copy()
        else:
            is_axon = -(np.nanmax(norm_wf, axis=1) / np.nanmin(norm_wf, axis=1)) > axon
    if noise is None or n_units == 0:
        return is_axon, none.copy()
    spm = fs / 1000.0
    # MATLAB min(): NaN ignored, first minimum, index 1 for all-NaN columns
    peak_idx = np.argmin(np.where(np.isfinite(norm_wf), norm_wf, np.inf), axis=1) + 1
    cand = peak_idx[peak_idx > 1]
    if cand.size == 0:
        return is_axon, none.copy()
    avg_peak = _round_half_away(float(np.median(cand)))
    start = max(1.0, avg_peak + noise_cutout_ms[0] * spm)
    stop = min(float(n_samples), avg_peak + noise_cutout_ms[1] * spm)
    if abs(start - round(start)) > 1e-9 or abs(stop - round(stop)) > 1e-9:
        raise ValueError(f"Noise cut-out window [{start}, {stop}] is not on the sample grid "
                         f"(sampling frequency {fs})")
    cut = np.arange(int(round(start)), int(round(stop)) + 1)
    if cut.size < 3:
        return is_axon, none.copy()
    bad_peak = (peak_idx < cut[0]) | (peak_idx > cut[-1])
    rising = np.diff(norm_wf[:, cut - 1], axis=1) > 0
    n_changes = (rising[:, 1:] != rising[:, :-1]).sum(axis=1)
    return is_axon, (n_changes > noise * spm / 10.0) | bad_peak


def _rpv_fraction(t: np.ndarray, period: float) -> float:
    t = np.asarray(t, dtype=float)
    return float(np.sum(np.diff(t) < period) / max(t.size - 1, 1))


@register("qc", "2", QCParams, level=["unit"], filters_units=True)
def qc(ctx: FeatureContext, p: QCParams) -> FamilyResult:
    """Unit quality control (waveform, amplitude, firing rate, refractory violations)."""
    uids = [int(u) for u in ctx.unit_ids]
    n = len(uids)
    if p.rate_reference not in ("parent", "recording"):
        raise ValueError(f"rate_reference must be 'parent' or 'recording', got {p.rate_reference!r}")
    if ctx.templates_raw is None:
        raise ValueError("qc needs ctx.templates_raw")
    skipped: list[str] = []

    ref, trough, norm_wf = peak_waveforms(ctx.templates_raw)
    bad_template = ~np.isfinite(trough)

    # Spike-train criteria on the parent sorting when this piece is a window of it.
    use_parent = (p.rate_reference == "parent" and ctx.parent_spike_times is not None
                  and ctx.parent_duration is not None)
    trains_src = ctx.parent_spike_times if use_parent else ctx.spike_times
    duration = ctx.parent_duration if use_parent else ctx.duration
    trains = [np.asarray(trains_src.get(u, np.empty(0)), dtype=float) for u in uids]
    counts = np.array([t.size for t in trains], dtype=int)
    rates = counts / duration if n else np.empty(0)
    rpv_frac = np.array([_rpv_fraction(t, p.refractory_period_s) for t in trains], dtype=float)

    if p.power_cutoff is None:
        bad_power = np.zeros(n, dtype=bool)
        skipped.append("power")
    else:
        bad_power = check_power(norm_wf, p.power_cutoff, ctx.sampling_frequency)

    # Amplitude: criterion needs a plausible uV scale, otherwise it is skipped
    amps = (np.full(n, np.nan) if ctx.amplitude_uv is None
            else np.asarray(ctx.amplitude_uv, dtype=float).reshape(-1))
    use_amp = p.amplitude_uv is not None
    if not use_amp:
        skipped.append("amplitude")
    else:
        finite_uv = amps[np.isfinite(amps) & ~bad_template]
        if finite_uv.size == 0:
            warnings.warn("qc: no amplitude in uV available; the amplitude criterion is skipped",
                          RuntimeWarning, stacklevel=2)
            use_amp = False
        else:
            med = float(np.median(finite_uv))
            if med < 5 or med > 5000:
                warnings.warn(f"qc: median template amplitude {med:.3g} uV is implausible; "
                              "the amplitude criterion is skipped", RuntimeWarning, stacklevel=2)
                use_amp = False
        if not use_amp:
            skipped.append("amplitude")
    if use_amp:
        lo, hi = p.amplitude_uv
        bad_amp = (amps < lo) | (amps > hi) | np.isnan(amps)
    else:
        bad_amp = np.zeros(n, dtype=bool)
    bad_amp = bad_amp | bad_template

    if p.firing_rate_hz is None:
        bad_fr = np.zeros(n, dtype=bool)
        skipped.append("firing_rate")
    else:
        bad_fr = (rates < p.firing_rate_hz[0]) | (rates > p.firing_rate_hz[1])
    if p.rpv is None:
        bad_rpv = np.zeros(n, dtype=bool)
        skipped.append("rpv")
    else:
        bad_rpv = rpv_frac > p.rpv
    if p.axon is None:
        skipped.append("axon")
    if p.noise is None:
        skipped.append("noise")
    is_axon, is_noisy = check_waveform(norm_wf, p.axon, p.noise, p.noise_cutout_ms,
                                       ctx.sampling_frequency)
    bad_count = counts < p.min_spike_count

    good = ~(bad_power | bad_amp | bad_fr | bad_rpv | is_axon | is_noisy | bad_count)
    too_few = int(good.sum()) < p.n_units_min
    if too_few:
        warnings.warn(f"qc: {int(good.sum())} units passed, fewer than n_units_min = "
                      f"{p.n_units_min}; all units are rejected", RuntimeWarning, stacklevel=2)
        good = np.zeros(n, dtype=bool)

    idx = pd.Index(uids, name="unit_id")
    unit = pd.DataFrame({
        "bad_power": bad_power, "bad_amplitude": bad_amp, "bad_firing_rate": bad_fr,
        "bad_rpv": bad_rpv, "is_axon": is_axon, "is_noisy": is_noisy,
        "bad_spike_count": bad_count, "too_few_units": np.full(n, too_few, dtype=bool),
        "firing_rate_hz": rates, "rpv_fraction": rpv_frac, "spike_count": counts,
        "amplitude_uv": amps if amps.size == n else np.full(n, np.nan),
        "reference_channel": ref, "pass": good}, index=idx)
    return FamilyResult(unit=unit, mask=pd.Series(good, index=idx, name="pass"),
                        extra={"skipped": skipped,
                               "reference": "parent" if use_parent else "recording"})
