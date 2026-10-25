"""Waveform family (MATLAB ``computeWaveformFeatures`` and ``alignWaveformsFromData``).

Features are computed on the normalised peak-channel waveform of each template (as MATLAB
``runQC`` stores it). Cubic spline interpolation is MATLAB's not-a-knot ``spline``; the
alignment uses ``makima`` with extrapolation, as ``interp1`` does. ``Rise`` and ``Decay`` use
MATLAB's ``slewrate`` (mean slew rate over the 10-90 % transitions of the bilevel waveform),
reproduced below.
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


# ---- slewrate (Signal Processing Toolbox) --------------------------------------------------

def _state_levels(x: np.ndarray, nbins: int = 100) -> tuple[float, float]:
    lo, hi = float(x.min()), float(x.max())
    denom = hi - lo or np.finfo(float).eps
    idx = nbins * (x - lo) / denom
    idx = np.ceil(idx) + (idx == 0)
    idx = idx[(idx >= 1) & (idx <= nbins)].astype(int)
    hist = np.bincount(idx, minlength=nbins + 1)[1:].astype(float)
    dy = (hi - lo) / nbins
    nz = np.nonzero(hist > 0)[0] + 1  # 1-based
    if nz.size == 0:
        return np.nan, np.nan
    i_low, i_high = nz[0], nz[-1]
    mid = i_low + (i_high - i_low) // 2
    l_hist = hist[i_low - 1:mid]
    u_hist = hist[mid - 1:i_high]
    return (lo + dy * (i_low + np.argmax(l_hist) - 0.5),
            lo + dy * (mid + np.argmax(u_hist) - 0.5))


def _linterp(ypre, ypost, xpre, xpost, x):
    return ypre + (ypost - ypre) * (x - xpre) / (xpost - xpre)


def slewrate(x: np.ndarray, fs: float) -> np.ndarray:
    """MATLAB ``slewrate(x, fs)``: one slew rate per 10-90 % transition (empty if none)."""
    x = np.asarray(x, dtype=float).ravel()
    t = np.arange(x.size) / fs
    s_lo, s_hi = _state_levels(x)
    amp = (s_hi - s_lo) / 100
    lwr_bnd, upr_bnd = s_lo + 2 * amp, s_lo + 98 * amp
    lwr_ref, mid_ref, upr_ref = s_lo + 10 * amp, s_lo + 50 * amp, s_lo + 90 * amp
    state = np.nonzero((x < lwr_bnd) | (x > upr_bnd))[0]
    if state.size < 2:
        return np.empty(0)
    pre_s, post_s = state[:-1], state[1:]
    tr = np.nonzero(((x[pre_s] < lwr_bnd) & (upr_bnd < x[post_s]))
                    | ((x[pre_s] > upr_bnd) & (lwr_bnd > x[post_s])))[0]
    out = []
    for k in tr:
        a, b = pre_s[k], post_s[k]
        pol = 1 if x[a] < lwr_bnd else -1
        pre_ref, post_ref = (lwr_ref, upr_ref) if pol > 0 else (upr_ref, lwr_ref)
        if pol > 0:
            m = a + np.nonzero((x[a:b] <= mid_ref) & (mid_ref < x[a + 1:b + 1]))[0][0]
            r_pre = a + np.nonzero(x[a:m + 2] < pre_ref)[0][-1]
            r_post = m + np.nonzero(post_ref < x[m:b + 1])[0][0] - 1
        else:
            m = a + np.nonzero((x[a:b] >= mid_ref) & (mid_ref > x[a + 1:b + 1]))[0][0]
            r_pre = a + np.nonzero(x[a:m + 2] >= pre_ref)[0][-1]
            r_post = m + np.nonzero(post_ref > x[m:b + 1])[0][0] - 1
        t_pre = _linterp(t[r_pre], t[r_pre + 1], x[r_pre], x[r_pre + 1], pre_ref)
        t_post = _linterp(t[r_post], t[r_post + 1], x[r_post], x[r_post + 1], post_ref)
        # polaritySelect(pol, whenPositive, whenNegative) = (sum + diff * pol) / 2
        t_upper = ((t_post + t_pre) + (t_post - t_pre) * pol) / 2
        t_lower = ((t_post + t_pre) - (t_post - t_pre) * pol) / 2
        out.append((upr_ref - lwr_ref) / (t_upper - t_lower))
    return np.array(out)


def _mean_slew(seg: np.ndarray, fs: float) -> float:
    if seg.size <= 1:
        return np.nan
    s = slewrate(seg, fs)
    return float(np.mean(s)) if s.size else np.nan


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

    rise = _mean_slew(w[t - 1:p2_abs], ms)
    dec = w[p2_abs - 1:]
    dec = dec[:int(np.argmax(dec == dec.min())) + 1]
    decay = _mean_slew(dec, ms)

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


@register("waveform", "1", WaveformParams, ["unit"])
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
