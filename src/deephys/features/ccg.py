"""CCG-based monosynaptic connectivity (MATLAB ``CCG``, ``bz_cch_conv``, ``computeConnectivityCCG``).

Counting follows the CCGHeart engine (see ``acg.py``): spike times are rounded to samples,
pairs closer than half a bin beyond the last bin edge are counted, and the result is flipped
as in ``CCG.m``. Pairs are detected as in CellExplorer's convolution method: Poisson bounds
around a partially hollowed, smoothed predictor.
"""

from __future__ import annotations

from typing import Literal

import numpy as np
from numba import njit
from scipy.signal import lfilter
from scipy.stats import poisson

from .acg import round_half_away
from .registry import ArrayFeature, FamilyParams, FamilyResult, FeatureContext, register


class CCGParams(FamilyParams):
    bin_size_s: float = 0.001
    duration_s: float = 0.1
    conv_w_bins: float = 10.0
    alpha: float = 0.001
    inhibitory_criterion: Literal["strict", "cellexplorer"] = "strict"
    bonf_window_s: float = 0.005
    pre_start_s: float = 0.0032
    post_start_s: float = 0.0008
    post_end_s: float = 0.004


@njit(cache=True)
def _cross_counts(times, marks, n_groups, bin_size, half_bins):
    """Counts[mark1, mark2, bin] over all spike pairs within the window (CCGHeart)."""
    n_bins = 2 * half_bins + 1
    counts = np.zeros((n_groups, n_groups, n_bins), dtype=np.int64)
    edge = bin_size * (half_bins + 0.5)
    n = times.size
    for c in range(n):
        t1 = times[c]
        m1 = marks[c]
        j = c - 1
        while j >= 0:
            d = times[j] - t1
            if abs(d) > edge:
                break
            counts[m1, marks[j], half_bins + int(np.floor(0.5 + d / bin_size))] += 1
            j -= 1
        j = c + 1
        while j < n:
            d = times[j] - t1
            if abs(d) >= edge:
                break
            counts[m1, marks[j], half_bins + int(np.floor(0.5 + d / bin_size))] += 1
            j += 1
    return counts


def ccg_counts(times, groups, n_groups=None, bin_size=0.01, duration=2.0, fs=1 / 20000,
               norm="counts"):
    """Cross-correlograms (``CCG.m``) as [bin, g2, g1] (0-based groups) and the lag vector.

    Entry ``[t, b, a]`` counts events of group ``b`` at lag ``t`` relative to reference events
    of group ``a`` (MATLAB reshape order), flipped along the lag axis.
    """
    times = np.asarray(times, dtype=float).ravel()
    groups = np.asarray(groups, dtype=np.int64).ravel()
    o = np.argsort(times, kind="stable")
    times, groups = times[o], groups[o]
    if n_groups is None:
        n_groups = int(groups.max()) + 1 if groups.size else 0
    ng = int(n_groups)
    half = int(round_half_away(duration / bin_size / 2))
    n_bins = 2 * half + 1
    t = np.arange(-half, half + 1) * bin_size
    if times.size <= 1:
        return np.zeros((n_bins, ng, ng)), t
    ts = round_half_away(times / fs)
    bs = float(round_half_away(bin_size / fs))
    c = _cross_counts(ts, groups, ng, bs, half).astype(float).transpose(2, 1, 0)
    if norm == "rate":
        with np.errstate(invalid="ignore", divide="ignore"):
            for g in range(ng):
                c[:, g, :] = c[:, g, :] / np.sum(groups == g) / bin_size
    return c[::-1].copy(), t


def _triang(n):
    """MATLAB ``triang``."""
    if n % 2:
        h = 2 * np.arange(1, (n + 1) // 2 + 1) / (n + 1)
        return np.concatenate([h, h[-2::-1]])
    h = (2 * np.arange(1, n // 2 + 1) - 1) / n
    return np.concatenate([h, h[::-1]])


def _window(w, wintype, hf):
    wintype = wintype.lower()
    if wintype in ("gauss", "gaussian"):
        sd = w / 2
        if round(sd) == sd:
            n, cidx = int(6 * sd + 1), sd * 3 + 1
        else:
            n, cidx = int(6 * sd + 2), sd * 3 + 1.5
        x = np.arange(n) - (n - 1) / 2
        win = 1 / (2 * np.pi * sd) * np.exp(-(x ** 2 / 2 / sd ** 2))
        hf = 0.6 if hf is None else hf
    elif wintype == "rect":
        if w / 2 == np.floor(w / 2):
            win, cidx = np.ones(int(w) + 1), w / 2 + 1
        else:
            win, cidx = np.ones(int(w)), np.ceil(w / 2)
        hf = 0.42 if hf is None else hf
    elif wintype == "triang":
        if w / 2 == np.floor(w / 2):
            win, cidx = _triang(int(2 * w + 1)), w + 1
        else:
            win, cidx = _triang(int(2 * w - 1)), w
        hf = 0.63 if hf is None else hf
    else:
        raise ValueError("un-supported window type")
    win = win.copy()
    win[int(cidx) - 1] *= 1 - hf
    return win / win.sum()


def cch_conv(cch, w=5, wintype="gaussian", hf=None):
    """Predictor and p-values of CCHs (columns) by convolution (``bz_cch_conv``).

    Returns ``(pvals, pred, qvals)``; p-values test excess, q-values deficit.
    """
    x = np.asarray(cch, dtype=float)
    if x.ndim == 1:
        x = x[:, None]
    if w != round(w) or w < 1:
        raise ValueError("W must be a positive integer")
    win = _window(w, wintype, hf)
    c = win.size
    if x.shape[0] < 1.5 * c:
        raise ValueError("CCH-W mismatch (reduce W or elongate CCH)")
    d = int(np.ceil(c / 2)) - 1
    padded = np.vstack([x[:c][::-1], x, x[-c:][::-1]])
    y = lfilter(win, 1.0, padded, axis=0)
    pred = y[c + d: y.shape[0] - c + d]
    pvals = 1 - poisson.cdf(x - 1, pred) - poisson.pmf(x, pred) * 0.5
    return pvals, pred, 1 - pvals


def _poissinv(p, lam):
    """MATLAB ``poissinv``: smallest k with cdf(k) >= p; 0 where lam is 0."""
    lam = np.asarray(lam, dtype=float)
    out = poisson.ppf(p, np.where(lam > 0, lam, 1.0))
    return np.where(lam > 0, out, 0.0)


def _detect(ccg_arr, p: CCGParams):
    n_bins, n, _ = ccg_arr.shape
    bs = p.bin_size_s
    half = int(round_half_away(n_bins / 2))  # 1-based centre
    n_bonf = int(round_half_away(p.bonf_window_s / bs)) * 2

    def rng(a, b):  # MATLAB a:b as 0-based indices
        return np.arange(int(round_half_away(a)) - 1, int(round_half_away(b)))

    pre = rng(half - p.pre_start_s / bs, half)
    post = rng(half + p.post_start_s / bs, half + p.post_end_s / bs)
    k10 = int(round_half_away(0.010 / bs))
    flank = np.concatenate([np.arange(0, max(0, half - k10)),
                            np.arange(min(n_bins + 1, half + k10) - 1, n_bins)]).astype(int)
    strict = p.inhibitory_criterion.lower() == "strict"

    ia, ib = np.triu_indices(n, 1)
    fwd = ccg_arr[:, ia, ib]  # [bin, pair]: ref cell a, second cell b
    rev = np.ascontiguousarray(fwd[::-1])

    def side(c):
        pred = cch_conv(c, p.conv_w_bins)[1]
        cp, pp = c[post], pred[post]
        hi = _poissinv(1 - p.alpha / n_bonf, pp)
        lo = _poissinv(p.alpha / n_bonf, pp)
        exc = (cp > hi).any(0) & (cp.max(0) > _poissinv(1 - p.alpha, c[pre].max(0)))
        if strict:
            ok = cp.min(0) < _poissinv(p.alpha, c[pre].mean(0))
            if flank.size:
                ok &= cp.min(0) < _poissinv(p.alpha, c[flank].mean(0))
        else:
            ok = cp.min(0) < _poissinv(p.alpha, c[pre].max(0))
        inh = (cp < lo).any(0) & ok
        return exc, inh

    e1, i1 = side(fwd)
    e2, i2 = side(rev)

    def pairs(m1, m2):
        s = np.stack([np.stack([ia, ib], 1), np.stack([ib, ia], 1)], 1)  # [pair, direction, 2]
        return s[np.stack([m1, m2], 1)].astype(int).reshape(-1, 2)

    return pairs(e1, e2), pairs(i1, i2)


def connectivity_ccg(times, units, n_units, sampling_rate, p: CCGParams | None = None):
    """``computeConnectivityCCG`` for sorted spikes with 0-based units."""
    p = p or CCGParams()
    half = int(round_half_away(p.duration_s / p.bin_size_s / 2))
    t = np.arange(-half, half + 1) * p.bin_size_s
    if n_units < 2:
        return {"bd": np.zeros((n_units, n_units), bool), "signed": np.zeros((n_units, n_units)),
                "ExcitatoryConnection": np.empty((0, 2), int),
                "InhibitoryConnection": np.empty((0, 2), int),
                "CCGs": np.zeros((t.size, n_units, n_units)), "t": t, "directed": True,
                "weights": None}
    ccg_arr, t = ccg_counts(times, units, n_units, p.bin_size_s, p.duration_s, 1.0 / sampling_rate)
    exc, inh = _detect(ccg_arr, p)
    signed = np.zeros((n_units, n_units))
    signed[exc[:, 0], exc[:, 1]] = 1
    signed[inh[:, 0], inh[:, 1]] = -1
    return {"bd": signed != 0, "signed": signed, "ExcitatoryConnection": exc,
            "InhibitoryConnection": inh, "CCGs": ccg_arr, "t": t, "directed": True,
            "weights": None}


@register("ccg", "1", CCGParams, level=["network"])
def ccg(ctx: FeatureContext, p: CCGParams) -> FamilyResult:
    """CCG-based monosynaptic excitatory and inhibitory connections (binary directed graph).

    ``extra["connectivity"]["bd"]`` is the boolean union of both link types; ``"signed"`` codes
    inhibitory links as -1 (MATLAB ``bd``). Indices are 0-based into ``ctx.unit_ids``.
    """
    times, units = ctx.sorted_spikes()
    conn = connectivity_ccg(times, units, len(ctx.unit_ids), ctx.sampling_frequency, p)
    arr = ArrayFeature(conn["bd"].astype(float), np.asarray(ctx.unit_ids))
    return FamilyResult(network={}, extra={"connectivity": conn}, arrays={"ccg_bd": arr})
