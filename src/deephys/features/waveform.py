"""Waveform family (MATLAB ``computeWaveformFeatures`` and ``alignWaveformsFromData``).

Features are computed on the normalised peak-channel waveform of each template (as MATLAB
``runQC`` stores it). Cubic spline interpolation is MATLAB's not-a-knot ``spline``; the
alignment uses ``makima`` with extrapolation, as ``interp1`` does. ``Rise`` and ``Decay`` are 10-90 %
slopes after the trough (``transition_slope``).
"""

from __future__ import annotations

from typing import Literal

import numpy as np
import pandas as pd
from scipy.interpolate import Akima1DInterpolator, CubicSpline

from .common import peak_waveforms
from .registry import ArrayFeature, FamilyParams, FamilyResult, FeatureContext, register

FEATURE_NAMES = ["AUC_peak_1", "AUC_trough", "AUC_peak_2", "Rise", "Decay", "HalfWidth",
                 "Asymmetry", "T2Pdelay", "T2Pratio"]


class WaveformParams(FamilyParams):
    source: Literal["raw", "uv"] = "raw"  # "raw": templates as the sorter stores them (MATLAB)


def _round(x: float) -> int:
    return int(np.sign(x) * np.floor(abs(x) + 0.5))


def _trapz(seg: np.ndarray) -> float:
    return float(np.sum(seg[:-1] + seg[1:]) / 2) if seg.size > 1 else 0.0


# ---- 10-90 % transition slope -------------------------------------------------------------

def _crossings(x: np.ndarray, level: float, d: float) -> np.ndarray:
    """Fractional 1-based positions where ``x`` passes ``level`` in direction ``d``."""
    k = np.nonzero((d * x[:-1] < d * level) & (d * x[1:] >= d * level))[0]
    return k + 1 + (level - x[k]) / (x[k + 1] - x[k])


def transition_slope(x: np.ndarray, samples_per_ms: float) -> float:
    """10-90 % slope of a segment from one extreme (first value) to the other (last value).

    MATLAB ``computeWaveformFeatures``'s ``transitionSlope``: levels at 10, 50 and 90 % of the
    way from the first to the last value; the slope spans the last 10 % crossing before the
    first 50 % crossing and the first 90 % crossing after it (linear interpolation), in
    amplitude per ms. NaN for fewer than two samples or a flat segment. The levels depend
    continuously on the samples, so round-off changes the result only by round-off.
    """
    x = np.asarray(x, dtype=float).ravel()
    if x.size < 2 or x[-1] == x[0]:
        return np.nan
    d = float(np.sign(x[-1] - x[0]))
    lv = x[0] + np.array([0.1, 0.5, 0.9]) * (x[-1] - x[0])
    t10, t50, t90 = (_crossings(x, v, d) for v in lv)
    t_lo = t10[t10 <= t50[0]][-1]
    t_hi = t90[t90 >= t50[0]][0]
    return float((lv[2] - lv[0]) / (t_hi - t_lo) * samples_per_ms)


# ---- waveform features ---------------------------------------------------------------------

def waveform_features(norm_wf: np.ndarray, sampling_rate: float) -> np.ndarray:
    """``computeWaveformFeatures`` for ``norm_wf[unit, sample]``: array [unit, 9] in FEATURE_NAMES order."""
    wf = np.atleast_2d(np.asarray(norm_wf, dtype=float))
    n_units, n = wf.shape
    factor = 10
    ms = _round(sampling_rate / 1000 * factor)
    dt_ms = 1 / ms
    per_ms = sampling_rate * factor / 1000
    x = np.arange(1, n + 1, dtype=float)
    n_q = (n - 1) * factor + 1
    xq = 1 + np.arange(n_q) / factor
    out = np.full((n_units, len(FEATURE_NAMES)), np.nan)
    for u in range(n_units):
        if not np.isfinite(wf[u]).all():
            continue
        if n >= 3:
            w = CubicSpline(x, wf[u], bc_type="not-a-knot")(xq)
        else:
            w = np.interp(xq, x, wf[u])
        out[u] = _unit_features(w, n_q, ms, dt_ms, per_ms)
    return out


def _unit_features(w: np.ndarray, n_q: int, ms: int, dt_ms: float, per_ms: float) -> list[float]:
    # Indices are 1-based as in MATLAB where noted (t, p2_abs, zc).
    zc = np.nonzero(w[:-1] * w[1:] <= 0)[0] + 1
    t = int(np.argmin(w)) + 1
    trough = w[t - 1]
    p1_start, p1_end = max(1, t - ms), t
    p2_end = min(n_q, t + 2 * ms)
    peak_1 = w[p1_start - 1:p1_end].max()
    seg2 = w[t - 1:p2_end]
    peak_2 = seg2.max()
    p2_abs = int(np.argmax(seg2)) + 1 + t - 1

    denom = peak_2 + peak_1
    max_abs = max(abs(peak_1), abs(peak_2))
    asym = np.nan if (max_abs < 1e-9 or abs(denom) < 1e-6 * max_abs) else (peak_2 - peak_1) / denom
    t2p_delay = (p2_abs - t) / per_ms
    t2p_ratio = np.nan if peak_2 == 0 else abs(trough / peak_2)

    z = np.concatenate([[1], zc, [n_q]])
    pre = z[z < t]
    zp = max(int(np.argmax(pre)) + 1 if pre.size else 0, 2)  # 1-based position in z

    def Z(k):  # z(k), 1-based
        return int(z[k - 1])

    auc1 = dt_ms * _trapz(w[Z(zp - 1) - 1:Z(zp)])
    if zp + 1 > z.size:
        auc_t = auc2 = np.nan
    else:
        auc_t = dt_ms * abs(_trapz(w[Z(zp) - 1:Z(zp + 1)]))
        if z.size - zp + 1 > 3:
            auc2 = dt_ms * _trapz(w[Z(zp + 1) - 1:Z(zp + 2)])
        else:
            auc2 = dt_ms * _trapz(w[Z(zp + 1) - 1:])

    rise = transition_slope(w[t - 1:p2_abs], ms)
    dec = w[p2_abs - 1:]
    dec = dec[:int(np.argmax(dec == dec.min())) + 1]
    decay = transition_slope(dec, ms)

    below = w < trough / 2
    if below[t - 1]:
        left = np.nonzero(~below[:t])[0]
        start = left[-1] + 2 if left.size else 1
        right = np.nonzero(~below[t - 1:])[0]
        end = t - 1 + right[0] if right.size else n_q
        half_width = (end - start) / per_ms
    else:
        half_width = np.nan
    return [auc1, auc_t, auc2, rise, decay, half_width, asym, t2p_delay, t2p_ratio]


# ---- alignment -----------------------------------------------------------------------------

def align_waveforms(norm_wf: np.ndarray, sampling_rate: float, target_sr: float = 0.0
                    ) -> tuple[np.ndarray, np.ndarray]:
    """``alignWaveformsFromData`` for ``norm_wf[unit, sample]``.

    Returns ``(aligned[unit, k], times)``; ``times`` (s) are relative to the mean trough
    position shared by all aligned waveforms. Units without finite values are left out of the
    alignment (MATLAB never sees them) and get NaN rows.
    """
    wf = np.atleast_2d(np.asarray(norm_wf, dtype=float))
    n_units, n = wf.shape
    ok = np.isfinite(wf).all(axis=1)
    if target_sr == 0:
        target_sr = sampling_rate * 10
    f = _round(target_sr / sampling_rate)
    ref = wf[ok].T  # [sample, unit]
    ref = ref[ref.sum(axis=1) != 0]
    if ref.shape[0] < 2 or ref.shape[1] == 0:
        return np.full((n_units, 0), np.nan), np.empty(0)
    n_s = ref.shape[0]
    i_min = np.argmin(ref, axis=0) + 1
    peak_idx = float(np.mean(i_min))
    max_off = _round(peak_idx / 2)
    xs = np.arange(max_off, n_s + max_off, dtype=float)
    buffer = n_s + 2 * max_off
    xq = 1 + np.arange(int(np.floor((buffer - 1) * f + 1e-9)) + 1) / f
    interp = Akima1DInterpolator(xs, ref, axis=0, method="makima")(xq, extrapolate=True)
    interp = interp[max_off * f:(buffer - max_off - 1) * f]
    col_max = np.abs(interp).max(axis=0)
    col_max[col_max == 0] = 1.0
    interp = interp / col_max
    rm = np.ceil(np.abs(peak_idx - i_min)) >= max_off
    min_idx = np.argmin(interp, axis=0) + 1
    shifts = _round(peak_idx * f) - min_idx
    aligned = np.empty_like(interp)
    for j in range(interp.shape[1]):
        aligned[:, j] = interp[:, j] if rm[j] else np.roll(interp[:, j], int(shifts[j]))
    aligned = aligned[5 * f - 1:aligned.shape[0] - 5 * f]
    trough_pos = _round(peak_idx * f) - (5 * f - 1)  # 1-based row of the mean trough
    times = (np.arange(1, aligned.shape[0] + 1) - trough_pos) / (sampling_rate * f)
    full = np.full((n_units, aligned.shape[0]), np.nan)
    full[ok] = aligned.T
    return full, times


@register("waveform", "2", WaveformParams, ["unit"])
def waveform_family(ctx: FeatureContext, p: WaveformParams) -> FamilyResult:
    """Waveform shape features, amplitude and trough-aligned waveforms of each unit."""
    templates = ctx.templates_raw if p.source == "raw" else ctx.templates_uv
    if templates is None:
        raise ValueError(f"Waveform family needs templates_{p.source}")
    _, _, norm_wf = peak_waveforms(templates)
    fs = ctx.sampling_frequency
    feats = waveform_features(norm_wf, fs)
    df = pd.DataFrame(feats, columns=FEATURE_NAMES, index=pd.Index(ctx.unit_ids, name="unit_id"))
    df["Amplitude"] = (np.full(len(df), np.nan) if ctx.amplitude_uv is None
                       else np.asarray(ctx.amplitude_uv, dtype=float))
    aligned, times = align_waveforms(norm_wf, fs)
    return FamilyResult(unit=df, arrays={"waveform_aligned": ArrayFeature(aligned, times, "s")})
