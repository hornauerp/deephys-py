"""Feature family ``bursts``: network bursts and burst features.

Port of MATLAB DeePhys ``computeBursts`` / ``computeBurstStatistics`` for the default detector
("ISINJoint", see ``_bursts_detect``). The legacy detectors "ISIN" and "logISI" are not ported.
"""

from __future__ import annotations

import math
from typing import Literal

import numpy as np
import pandas as pd
from scipy.special import erfcinv

from ._bursts_detect import (DetectOptions, burst_shape, colon, detect_network_bursts,
                             mround)
from .registry import FamilyParams, FamilyResult, FeatureContext, register

BURST_FEATURE_NAMES = [
    "MeanInterBurstInterval", "BurstDuration", "RiseTime", "FallTime", "PeakFR", "StdFR",
    "StdBurstDuration", "StdInterBurstInterval", "IntraFiringRate", "InterFiringRate",
    "BurstWidth", "BurstRise", "BurstFall", "BurstFWHM"]


class BurstParams(FamilyParams):
    """Parameters of the ``bursts`` family (MATLAB ``Parameters.Bursts`` / ``Outlier``)."""

    method: Literal["ISINJoint"] = "ISINJoint"
    tonic_method: Literal["coupling", "gini", "regular", "coupling+regular", "either", "both",
                          "legacy", "none"] = "gini"
    tonic_min_rate: float | Literal["median"] = "median"
    shape_level: float = 0.25
    merge_factor: float = 0.5  # only used by the legacy detectors; kept for parity
    binning: float = 0.1
    outlier_method: Literal["median", "mean", ""] = "median"
    outlier_threshold: float = 5.0
    seed: int | None = None  # None: ctx.seed
    # detector options (defaults as MATLAB detectNetworkBursts)
    n_surrogates: int = 50
    min_z: float = 3.0
    min_effect: float = 0.05
    min_burst_units: int | None = None
    min_unit_spikes: int = 20
    main_scale: Literal["contiguity", "score"] = "contiguity"
    min_quiet_gap: float = 0.2
    max_chance: float = 0.02
    split_level: float = 0.5
    n: int | None = None  # fixed N and threshold: plain ISI_N, no search
    threshold: float | None = None


# --------------------------------------------------------------------------------------------
# MATLAB smoothdata(x, "lowess") with the default window
# --------------------------------------------------------------------------------------------

def _lowess_default_window(x: np.ndarray) -> int:
    """Heuristic window of ``smoothdata`` (SmoothingFactor 0.25) for a vector."""
    n = x.size
    xc = x - x.mean()
    p = np.abs(np.fft.fft(xc, 2 * n)) ** 2 / (2 * n)
    p = p[:n]
    s = p.sum()
    if not s > 0:
        return 1
    cs = np.cumsum(p / s)
    hit = np.flatnonzero(cs > 0.75)
    if hit.size == 0:
        return 1
    rho = hit[0] + 1
    return int(math.ceil(math.sqrt((0.44294 * 2 * n / max(rho - 1, 1)) ** 2 + 1)))


def smoothdata_lowess(x: np.ndarray, window: int | None = None) -> np.ndarray:
    """MATLAB ``smoothdata(x, "lowess")`` for a uniformly sampled vector."""
    y = np.asarray(x, dtype=float).ravel()
    n = y.size
    if n < 2:
        return y.copy()
    w = _lowess_default_window(y) if window is None else int(window)
    w = min(int(w), n)
    if w < 2:
        return y.copy()
    dmax = w // 2
    xlim = dmax - 1
    xd = np.arange(-xlim, xlim + 1, dtype=float)
    temp = np.abs(xd) / dmax
    weight = np.sqrt(1 - temp * temp * temp)
    weight = weight * weight * weight
    V = weight[:, None] * np.column_stack([np.ones_like(xd), xd])
    Q = np.linalg.qr(V)[0]
    h = (Q @ Q[xlim, :]) * weight
    out = y.copy() if w == n else np.convolve(y, h, mode="same")
    yfront, yback = y[:w], y[::-1][:w]
    xd = np.arange(-(w // 2), w, dtype=float)
    vbase = np.column_stack([np.ones_like(xd), xd])
    lb, ub = w // 2, xd.size - 1
    for j in range(int(math.ceil(w / 2))):
        dm = max(xd[lb], xd[ub])
        temp = np.abs(xd[lb:ub + 1]) / dm
        wt = np.sqrt(1 - temp * temp * temp)
        wt = wt * wt * wt
        Qj = np.linalg.qr(wt[:, None] * vbase[lb:ub + 1])[0]
        alpha = (Qj[j, :] @ Qj.T) * wt
        m = wt != 0
        out[j] = alpha[m] @ yfront[m]
        out[n - 1 - j] = alpha[m] @ yback[m]
        lb -= 1
        ub -= 1
    return out


def rmoutliers(x: np.ndarray, method: str, factor: float) -> np.ndarray:
    """MATLAB ``rmoutliers`` for a vector ("median" or "mean"; NaN are kept)."""
    x = np.asarray(x, dtype=float)
    if not method or x.size == 0:
        return x
    ok = ~np.isnan(x)
    if not ok.any():
        return x
    if method == "median":
        center = np.median(x[ok])
        spread = -1 / (np.sqrt(2) * erfcinv(1.5)) * np.median(np.abs(x[ok] - center))
    elif method == "mean":
        center = np.mean(x[ok])
        spread = np.std(x[ok], ddof=1) if ok.sum() > 1 else 0.0
    else:
        raise ValueError(f"Outlier method {method!r} is not supported")
    with np.errstate(invalid="ignore"):
        out = (x > center + factor * spread) | (x < center - factor * spread)
    return x[~out]


def _std(x: np.ndarray) -> float:
    x = x[~np.isnan(x)]
    if x.size == 0:
        return np.nan
    return 0.0 if x.size == 1 else float(np.std(x, ddof=1))


def _median(x: np.ndarray) -> float:
    x = x[~np.isnan(x)]
    return float(np.median(x)) if x.size else np.nan


def burst_statistics(t_start, t_end, spike_times, n_units: int, binning: float = 0.1,
                     outlier_method: str = "median", outlier_threshold: float = 5.0,
                     shape_level: float = 0.25) -> dict[str, float]:
    """Network-level burst statistics (MATLAB ``computeBurstStatistics``)."""
    ts = np.asarray(t_start, dtype=float).ravel()
    te = np.asarray(t_end, dtype=float).ravel()
    st = np.sort(np.asarray(spike_times, dtype=float).ravel())
    if ts.size < 3:
        return dict.fromkeys(BURST_FEATURE_NAMES, np.nan)
    nb = ts.size
    ibis = ts[1:] - te[:-1]
    bds = te - ts
    rise, fall, peak_fr, std_fr = (np.full(nb, np.nan) for _ in range(4))
    fs = float(mround(1 / binning))
    for i in range(nb):
        try:
            act = st[(st <= te[i]) & (st >= ts[i])]
            bw = max(binning, (te[i] - ts[i]) / 65536)
            edges = colon(ts[i], bw, te[i])
            if edges[-1] < te[i] or edges.size == 1:
                edges = np.append(edges, te[i])
            binned = np.histogram(act, edges)[0].astype(float)
            imax = int(np.argmax(binned)) + 1
            mx = binned[imax - 1]
            norm = smoothdata_lowess(binned / mx)
            rise[i] = imax * binning
            fall[i] = (binned.size - imax) * binning
            peak_fr[i] = mx / n_units * fs
            std_fr[i] = _std(norm)
        except (ValueError, np.linalg.LinAlgError):
            pass
    # spikes inside / between bursts (open intervals, as MATLAB getBurstSpikes)
    n_in = (np.searchsorted(st, te, side="left") - np.searchsorted(st, ts, side="right"))
    n_in = np.maximum(n_in, 0)
    n_between = (np.searchsorted(st, ts[1:], side="left") - np.searchsorted(st, te[:-1],
                                                                              side="right"))
    n_between = np.maximum(n_between, 0)
    with np.errstate(divide="ignore", invalid="ignore"):
        inter_fr = n_between / (ibis * n_units)
        intra_fr = n_in / (bds * n_units)
    inputs = [ibis, bds, rise, fall, peak_fr, std_fr]
    if outlier_method:
        inputs = [rmoutliers(v, outlier_method, outlier_threshold) for v in inputs]
    means = [_median(v) for v in inputs]
    vals = dict(zip(BURST_FEATURE_NAMES[:6], means))
    vals["StdBurstDuration"] = _std(inputs[1])
    vals["StdInterBurstInterval"] = _std(inputs[0])
    vals["IntraFiringRate"] = float(np.median(intra_fr))
    # touching bursts leave zero-length intervals (0/0); MATLAB's median then returns NaN
    vals["InterFiringRate"] = _median(inter_fr[ibis > 0]) if inter_fr.size else np.nan
    dur = max(np.max(st) if st.size else -np.inf, np.max(te)) + 1
    s = burst_shape(st, ts, te, dur, level=shape_level)
    vals["BurstWidth"] = _median(s["Duration"].to_numpy())
    vals["BurstRise"] = _median(s["Rise"].to_numpy())
    vals["BurstFall"] = _median(s["Fall"].to_numpy())
    vals["BurstFWHM"] = _median(s["FWHM"].to_numpy())
    return {k: float(vals[k]) for k in BURST_FEATURE_NAMES}


def burst_fraction_spikes(times, units, n_units: int, t_start, t_end) -> np.ndarray:
    """Share of each unit's spikes inside a burst (closed intervals); NaN without spikes.

    Zeros for all units when there are no bursts, as MATLAB does.
    """
    n_spk = np.bincount(units, minlength=n_units).astype(float)
    ts = np.asarray(t_start, dtype=float)
    te = np.asarray(t_end, dtype=float)
    if ts.size == 0:
        return np.zeros(n_units)
    o = np.argsort(ts, kind="stable")
    ts, te = ts[o], te[o]
    cmax = np.maximum.accumulate(te)
    k = np.searchsorted(ts, times, side="right") - 1
    inside = (k >= 0) & (cmax[np.maximum(k, 0)] >= times)
    n_in = np.bincount(units[inside], minlength=n_units).astype(float)
    with np.errstate(invalid="ignore", divide="ignore"):
        frac = n_in / n_spk
    frac[n_spk == 0] = np.nan
    return frac


def detect_options(p: BurstParams, firing_rates=None, cv_isi=None) -> DetectOptions:
    """Detector options of the ``bursts`` family parameters ``p``.

    ``firing_rates`` / ``cv_isi`` (per unit) are only used by the legacy tonic criterion.
    Shared by every caller that detects bursts, so they all find the same bursts.
    """
    opts = DetectOptions(
        tonic_method=p.tonic_method, tonic_min_rate=p.tonic_min_rate, shape_level=p.shape_level,
        n_surrogates=p.n_surrogates, min_z=p.min_z, min_effect=p.min_effect,
        min_burst_units=p.min_burst_units, min_unit_spikes=p.min_unit_spikes,
        main_scale=p.main_scale, min_quiet_gap=p.min_quiet_gap, max_chance=p.max_chance,
        split_level=p.split_level, n=p.n, threshold=p.threshold)
    if p.tonic_method == "legacy":
        opts.firing_rates, opts.cv_isi = firing_rates, cv_isi
    return opts


def _activity_columns(ctx: FeatureContext):
    res = ctx.results.get("activity")
    if res is None or res.unit is None:
        raise ValueError('tonic_method "legacy" needs the "activity" family')
    u = res.unit
    out = []
    for col in ("FiringRate", "CVInterSpikeInterval"):
        s = u[col]
        out.append(s.reindex(ctx.unit_ids).to_numpy(float)
                   if set(map(int, ctx.unit_ids)) <= set(map(int, s.index)) else s.to_numpy(float))
    return out


@register("bursts", "3", BurstParams, level=["unit", "network"], depends_on=["activity"])
def bursts(ctx: FeatureContext, p: BurstParams) -> FamilyResult:
    """Network bursts (ISI_N with jointly chosen N and threshold) and burst features."""
    times, units = ctx.sorted_spikes()
    n_units = len(ctx.unit_ids)
    seed = ctx.seed if p.seed is None else p.seed
    opts = detect_options(p, *(_activity_columns(ctx) if p.tonic_method == "legacy" else (None, None)))
    b, info = detect_network_bursts(times, units, ctx.duration, opts,
                                    rng=np.random.default_rng(seed))
    feats = burst_statistics(b["T_start"], b["T_end"], times, n_units, p.binning,
                             p.outlier_method, p.outlier_threshold, p.shape_level)
    frac = burst_fraction_spikes(times, units, n_units, b["T_start"], b["T_end"])
    unit = pd.DataFrame({"BurstFractionSpikes": frac},
                        index=pd.Index(np.asarray(ctx.unit_ids), name="unit_id"))
    cols = ["T_start", "T_end", "T_peak", "Onset", "Offset", "Duration", "Rise", "Fall", "FWHM",
            "PeakRate", "NUnits", "NSpikes", "Superburst"]
    table = pd.DataFrame({k: np.asarray(b[k]) for k in cols if np.asarray(b[k]).size == b["T_start"].size})
    table.attrs.update({k: b[k] for k in ("ShapeLevel", "best_N", "best_ISI_N", "Method")})
    return FamilyResult(unit=unit, network=feats, extra={"bursts": table, "burst_info": info})
