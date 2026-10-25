"""Activity and regularity feature families (MATLAB ``computeActivityFeatures`` / ``computeRegularity``)."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import least_squares
from scipy.signal import detrend, peak_prominences

from .registry import FamilyParams, FamilyResult, FeatureContext, register

ACTIVITY_COLUMNS = (
    "FiringRate", "MeanInterSpikeInterval", "VarianceInterSpikeInterval", "CVInterSpikeInterval",
    "CV2InterSpikeInterval", "LocalVariation", "RevisedLocalVariation", "FanoFactor",
    "PartialAutocorrelation", "ISIBimodality")
REGULARITY_COLUMNS = ("RegularityFrequency", "RegularityMagnitude", "RegularityFit")
NETWORK_REGULARITY_COLUMNS = ("NetworkRegularityFrequency", "NetworkRegularityMagnitude",
                              "NetworkRegularityFit")

_EPS = np.finfo(float).eps


class ActivityParams(FamilyParams):
    fano_bin_width_s: float = 0.1
    lvr_refractory_s: float = 0.005  # refractory constant R of the revised local variation


class RegularityParams(FamilyParams):
    binning_s: float = 0.1
    n_peaks: int = 20


def _colon(start: float, step: float, stop: float) -> np.ndarray:
    """MATLAB ``start:step:stop`` with MATLAB's element values.

    The first half is ``start + k*step``, the second half ``hi - k*step`` counted back from
    ``hi = start + n*step``, and for even ``n`` the middle element is ``(start + hi) / 2``;
    values on bin edges therefore round as in MATLAB, not as ``k*step``.
    """
    r = (stop - start) / step
    n = int(np.floor(r + 3 * _EPS * max(1.0, abs(r))))
    if n < 0:
        return np.empty(0)
    hi = start + n * step
    out = np.empty(n + 1)
    k = np.arange(n // 2 + 1)
    out[k] = start + k * step
    out[n - k] = hi - k * step
    if n % 2 == 0:
        out[n // 2] = (start + hi) / 2
    return out


def _colon_edges(step: float, stop: float) -> np.ndarray:
    """MATLAB ``0:step:stop``."""
    return _colon(0.0, step, stop)


def _histcounts(t: np.ndarray, edges: np.ndarray) -> np.ndarray:
    """MATLAB ``histcounts(t, edges)``: half-open bins, last bin closed, others dropped."""
    t = t[~np.isnan(t)]
    k = np.searchsorted(edges, t, side="right") - 1
    k[t == edges[-1]] = len(edges) - 2
    k = k[(k >= 0) & (k < len(edges) - 1)]
    return np.bincount(k, minlength=len(edges) - 1).astype(float)


def _binned_activity(t: np.ndarray, duration: float, binning: float) -> np.ndarray:
    """MATLAB ``histcounts(t, 'BinLimits', [0 duration], 'BinWidth', binning)``.

    histcounts builds these edges as ``0:binning:duration`` and appends ``duration`` when
    the last edge falls short of it.
    """
    edges = _colon(0.0, binning, duration)
    if edges.size < 2 or edges[-1] < duration:
        edges = np.append(edges, duration)
    return _histcounts(t[(t >= 0) & (t <= duration)], edges)


def _hanning(n: int) -> np.ndarray:
    """MATLAB ``hanning(n)``: symmetric Hann window without the zero end points."""
    return 0.5 * (1 - np.cos(2 * np.pi * np.arange(1, n + 1) / (n + 1)))


def _spectrum_magnitude(x: np.ndarray) -> np.ndarray:
    n = len(x)
    y = detrend(np.asarray(x, dtype=float), type="linear") * _hanning(n)
    f = np.fft.fft(y)
    f[0] = 0
    return np.abs(f[: n // 2])


def _find_peaks(y: np.ndarray) -> np.ndarray:
    """MATLAB ``findpeaks`` locations: rise then fall, flat peaks at their first sample,
    end points never peaks."""
    if len(y) < 3:
        return np.empty(0, dtype=int)
    idx = np.flatnonzero(np.concatenate(([True], y[1:] != y[:-1])))
    s = np.sign(np.diff(y[idx]))
    return idx[np.flatnonzero(np.diff(s) < 0) + 1]


def _fit_exp1(x: np.ndarray, y: np.ndarray) -> float:
    """Exponent b of the least-squares fit y = a*exp(b*x); NaN if no fit is found.

    MATLAB's start point is heuristic/random; several starts are tried here and the lowest
    residual wins.
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    span = max(x.max() - x.min(), _EPS)
    best, best_cost = np.nan, np.inf

    def res(q):
        return q[0] * np.exp(q[1] * (x - x[0])) - y

    starts = []
    pos = y > 0
    if pos.sum() >= 2 and np.ptp(x[pos]) > 0:
        b, la = np.polyfit(x[pos] - x[0], np.log(y[pos]), 1)
        starts.append((np.exp(la), b))
    for b0 in (-10, -3, -1, 0.1, 1, 3):
        starts.append((max(y.max(), 1e-6), b0 / span))
    for q0 in starts:
        try:
            r = least_squares(res, q0, method="lm", xtol=1e-12, ftol=1e-12, gtol=1e-12,
                              max_nfev=2000)
        except (ValueError, FloatingPointError):
            continue
        if np.isfinite(r.cost) and r.cost < best_cost - 1e-15:
            best_cost, best = r.cost, r.x[1]
    return float(best)


def compute_regularity(binned: np.ndarray, binning: float, n_peaks: int) -> tuple[float, float, float]:
    """Dominant frequency, peak-over-mean magnitude and harmonic decay of a binned signal."""
    binned = np.asarray(binned, dtype=float).ravel()
    n = len(binned)
    if n < 2:
        return np.nan, np.nan, np.nan
    freqs = np.arange(n // 2) / n / binning
    spec = _spectrum_magnitude(binned)
    k = int(np.argmax(spec))
    frequency = float(freqs[k])
    magnitude = float(spec[k] / max(spec.mean(), _EPS))
    if n < 8 or not np.any(binned):
        return frequency, magnitude, np.nan

    # Significance against 19 bin-shuffled surrogates. MATLAB seeds mt19937ar with 1; the
    # permutations differ here, so only marginal cases can change.
    rng = np.random.default_rng(1)
    null = np.empty(19)
    for i in range(19):
        fd = _spectrum_magnitude(binned[rng.permutation(n)])
        null[i] = fd.max() / max(fd.mean(), _EPS)
    if magnitude <= null.max():
        return frequency, magnitude, np.nan

    norm = spec / spec.max()
    locs = _find_peaks(norm)
    if len(locs) >= n_peaks:
        prom = peak_prominences(norm, locs)[0]
        locs = np.sort(locs[np.argsort(-prom, kind="stable")[:n_peaks]])
    pks = norm[locs].copy()
    if len(pks) < 2:
        return frequency, magnitude, np.nan
    pks[pks == 0] = _EPS
    lp = np.log10(pks)
    lp = lp - lp.min()
    return frequency, magnitude, _fit_exp1(freqs[locs], lp)


def _unit_activity(t: np.ndarray, duration: float, fano_bw: float, refract: float) -> list[float]:
    t = np.asarray(t, dtype=float)
    out = {c: np.nan for c in ACTIVITY_COLUMNS}
    if len(t) <= 2:
        return [out[c] for c in ACTIVITY_COLUMNS]
    isi = np.diff(t)
    mean_isi = isi.mean()
    out["FiringRate"] = len(t) / duration
    out["MeanInterSpikeInterval"] = mean_isi
    out["VarianceInterSpikeInterval"] = isi.var(ddof=1)
    if mean_isi > 0:
        out["CVInterSpikeInterval"] = isi.std(ddof=1) / mean_isi

    a, b = isi[:-1], isi[1:]
    s = a + b
    ok = s > 0
    if ok.any():
        a, b, s = a[ok], b[ok], s[ok]
        out["CV2InterSpikeInterval"] = np.mean(2 * np.abs(b - a) / s)
        out["LocalVariation"] = np.mean(3 * (b - a) ** 2 / s ** 2)
        out["RevisedLocalVariation"] = 3 * np.mean(
            (1 - 4 * a * b / s ** 2) * (1 + 4 * refract / s))

    edges = _colon_edges(fano_bw, duration)
    if len(edges) > 2:
        counts = _histcounts(t, edges)
        m = counts.mean()
        if m > 0:
            out["FanoFactor"] = counts.var(ddof=1) / m

    if len(isi) > 3:
        # MATLAB parcorr (direct method), lag 1: OLS slope of isi[t] on isi[t-1] with intercept.
        x0, y0 = isi[:-1] - isi[:-1].mean(), isi[1:] - isi[1:].mean()
        den = (x0 * x0).sum()
        if den > 0:
            out["PartialAutocorrelation"] = (x0 * y0).sum() / den

    if len(isi) >= 10:
        li = np.log(isi[isi > 0])
        if len(li) >= 10:
            d = li - li.mean()
            m2 = (d ** 2).mean()
            if m2 > 0:
                k = (d ** 4).mean() / m2 ** 2
                sk = (d ** 3).mean() / m2 ** 1.5
                if k >= 0.1:
                    out["ISIBimodality"] = (sk ** 2 + 1) / k
    return [out[c] for c in ACTIVITY_COLUMNS]


def _frame(rows: list[list[float]], columns: tuple[str, ...], unit_ids) -> pd.DataFrame:
    return pd.DataFrame(np.array(rows, dtype=float).reshape(len(rows), len(columns)),
                        columns=list(columns), index=pd.Index(np.asarray(unit_ids), name="unit_id"))


@register("activity", "1", ActivityParams, ["unit"])
def activity(ctx: FeatureContext, p: ActivityParams) -> FamilyResult:
    """Per-unit firing rate and ISI statistics (CV, CV2, LV, LvR, Fano factor, PACF, bimodality)."""
    rows = [_unit_activity(ctx.spike_times.get(int(u), np.empty(0)), ctx.duration,
                           p.fano_bin_width_s, p.lvr_refractory_s) for u in ctx.unit_ids]
    return FamilyResult(unit=_frame(rows, ACTIVITY_COLUMNS, ctx.unit_ids))


@register("unit_regularity", "1", RegularityParams, ["unit"])
def unit_regularity(ctx: FeatureContext, p: RegularityParams) -> FamilyResult:
    """Per-unit spectral regularity of the binned spike train: frequency, magnitude, decay fit."""
    rows = []
    for u in ctx.unit_ids:
        t = np.asarray(ctx.spike_times.get(int(u), np.empty(0)), dtype=float)
        if len(t) <= 2:
            rows.append([np.nan] * 3)
            continue
        b = _binned_activity(t, ctx.duration, p.binning_s)
        mx = b.max()
        rows.append(list(compute_regularity(b / mx if mx != 0 else np.zeros_like(b),
                                            p.binning_s, p.n_peaks)))
    return FamilyResult(unit=_frame(rows, REGULARITY_COLUMNS, ctx.unit_ids))


@register("network_regularity", "1", RegularityParams, ["network"])
def network_regularity(ctx: FeatureContext, p: RegularityParams) -> FamilyResult:
    """Spectral regularity of the pooled network activity."""
    t, _ = ctx.sorted_spikes()
    b = _binned_activity(t, ctx.duration, p.binning_s)
    vals = compute_regularity(b / max(b.max(), 1.0), p.binning_s, p.n_peaks)
    return FamilyResult(network=dict(zip(NETWORK_REGULARITY_COLUMNS, map(float, vals))))
