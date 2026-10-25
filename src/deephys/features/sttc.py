"""Spike time tiling coefficient connectivity (MATLAB ``sttc`` and ``computeConnectivitySTTC``).

The coefficient follows Cutts and Eglen (2014) with the edge conventions of ``sttc.m``. Edges
are tested against surrogate trains (jittered by default): each pair is z-scored against its
own surrogates, one-sided, and the pairs passing Benjamini-Hochberg control across all tested
pairs are kept. The ``percentile`` test keeps pairs above a per-pair surrogate percentile.

Surrogates follow ``randomizeasdf2``: spike times are rounded to samples, jittered with a
Gaussian (spikes pushed outside the recording, or onto another spike of the train, keep their
time), and read back as sample / sampling rate. The random streams differ from MATLAB's.
"""

from __future__ import annotations

import warnings
from typing import Literal

import numpy as np
from numba import njit
from scipy.special import ndtr, ndtri

from ..pipeline.rng import make_rng
from .acg import round_half_away
from .registry import ArrayFeature, FamilyParams, FamilyResult, FeatureContext, register


class STTCParams(FamilyParams):
    max_lag_s: float = 0.01
    surrogate_method: Literal["jitter", "wrap", "Poisson"] = "jitter"
    jitter_sd_s: float | None = None  # None: 2 x max_lag_s (must exceed max_lag_s)
    n_surrogates: int = 100
    edge_test: Literal["fdr", "percentile"] = "fdr"
    fdr: float = 0.05
    percentile: float = 95.0


@njit(cache=True)
def _run_t(t, a, b, dt, start, end):
    n = b - a
    time_a = 2.0 * n * dt
    if n == 1:
        if t[a] - start < dt:
            time_a = time_a - start + t[a] - dt
        elif t[a] + dt > end:
            time_a = time_a - t[a] - dt + end
    else:
        for i in range(a, b - 1):
            diff = t[i + 1] - t[i]
            if diff < 2 * dt:
                time_a = time_a - 2 * dt + diff
        if t[a] - start < dt:
            time_a = time_a - start + t[a] - dt
        if end - t[b - 1] < dt:
            time_a = time_a - t[b - 1] - dt + end
    return time_a


@njit(cache=True)
def _run_p(t, a1, b1, a2, b2, dt):
    nab = 0
    j = a2
    for i in range(a1, b1):
        while j < b2:
            if abs(t[i] - t[j]) <= dt:
                nab += 1
                break
            elif t[j] > t[i]:
                break
            else:
                j += 1
    return nab


# Serial on purpose: numba's default threading layer is not safe when parallel kernels
# are launched from several threads at once (the runner processes wells in threads).
@njit(cache=True)
def _sttc_all(t, off, dt, start, end):
    """STTC of all unit pairs; ``t`` holds the sorted trains back to back, ``off`` their bounds."""
    n = off.size - 1
    T = end - start
    ta = np.zeros(n)
    for u in range(n):
        if off[u + 1] > off[u]:
            ta[u] = _run_t(t, off[u], off[u + 1], dt, start, end) / T
    npair = n * (n - 1) // 2
    pi = np.empty(npair, dtype=np.int64)
    pj = np.empty(npair, dtype=np.int64)
    k = 0
    for i in range(n - 1):
        for j in range(i + 1, n):
            pi[k] = i
            pj[k] = j
            k += 1
    out = np.zeros((n, n))
    for k in range(npair):
        i = pi[k]
        j = pj[k]
        n1 = off[i + 1] - off[i]
        n2 = off[j + 1] - off[j]
        if n1 == 0 or n2 == 0:
            v = np.nan
        else:
            pa = _run_p(t, off[i], off[i + 1], off[j], off[j + 1], dt) / n1
            pb = _run_p(t, off[j], off[j + 1], off[i], off[i + 1], dt) / n2
            d1 = 1 - ta[j] * pa
            d2 = 1 - ta[i] * pb
            if d1 == 0 or d2 == 0:
                v = np.nan
            else:
                v = 0.5 * (pa - ta[j]) / d1 + 0.5 * (pb - ta[i]) / d2
        out[i, j] = v
        out[j, i] = v
    return out


def sttc_pair(spikes1, spikes2, dt: float, time=(0.0, 1.0)) -> float:
    """STTC of two trains (seconds) over the recording ``time`` = (start, end)."""
    s1 = np.sort(np.asarray(spikes1, dtype=float).ravel())
    s2 = np.sort(np.asarray(spikes2, dtype=float).ravel())
    t = np.concatenate([s1, s2])
    off = np.array([0, s1.size, s1.size + s2.size], dtype=np.int64)
    return float(_sttc_all(t, off, float(dt), float(time[0]), float(time[1]))[0, 1])


def sttc_matrix(trains, dt: float, duration: float) -> np.ndarray:
    """Symmetric STTC matrix over all unit pairs (diagonal 0, NaN for pairs with an empty train)."""
    trains = [np.sort(np.asarray(x, dtype=float).ravel()) for x in trains]
    off = np.concatenate([[0], np.cumsum([x.size for x in trains])]).astype(np.int64)
    t = np.concatenate(trains) if trains else np.empty(0)
    return _sttc_all(t, off, float(dt), 0.0, float(duration))


def bh_fdr(p) -> np.ndarray:
    """Benjamini-Hochberg adjusted p-values; NaN stays NaN and is not counted as a test."""
    p = np.asarray(p, dtype=float).ravel()
    out = np.full(p.size, np.nan)
    ok = ~np.isnan(p)
    pv = p[ok]
    n = pv.size
    if n == 0:
        return out
    order = np.argsort(pv, kind="stable")
    adj = np.minimum(pv[order] * n / np.arange(1, n + 1), 1.0)
    adj = np.minimum.accumulate(adj[::-1])[::-1]
    q = np.empty(n)
    q[order] = adj
    out[ok] = q
    return out


def _jitter(bins, unit, nbins, sd_bins, rng):
    """Gaussian jitter of sample indices; off-range and colliding spikes keep their time."""
    jit = round_half_away(bins + sd_bins * rng.standard_normal(bins.size))
    off = (jit < 1) | (jit > nbins)
    jit[off] = bins[off]
    priority = rng.permutation(bins.size)
    stride = nbins + 3.0
    for _ in range(50):
        # spikes at their own time keep it; among moved ones the random order decides
        order = priority[np.argsort(jit[priority] != bins[priority], kind="stable")]
        key = unit[order] * stride + jit[order]
        _, first = np.unique(key, return_index=True)
        collided = np.ones(bins.size, dtype=bool)
        collided[order[first]] = False
        collided &= jit != bins
        if not collided.any():
            break
        jit[collided] = bins[collided]
    return jit


def _surrogate_trains(bins, unit, off, nbins, method, sd_bins, rng):
    """Sorted surrogate sample indices, units back to back (same layout as ``bins``)."""
    if method == "jitter":
        new = _jitter(bins, unit, nbins, sd_bins, rng)
    elif method == "wrap":
        new = np.empty_like(bins)
        for u in range(off.size - 1):
            a, b = off[u], off[u + 1]
            if b == a:
                continue
            cut = int(rng.integers(1, nbins + 1))
            r = bins[a:b]
            new[a:b] = np.concatenate([r[r > cut] - cut, r[r <= cut] + (nbins - cut)])
    else:  # Poisson: same number of spikes at distinct random samples
        new = np.empty_like(bins)
        for u in range(off.size - 1):
            a, b = off[u], off[u + 1]
            if b > a:
                new[a:b] = rng.choice(nbins, size=b - a, replace=False) + 1
    return new[np.lexsort((new, unit))]


@register("sttc", "1", STTCParams, level=["network"])
def compute_sttc(ctx: FeatureContext, p: STTCParams) -> FamilyResult:
    """STTC functional connectivity with surrogate edge test (undirected)."""
    ids = np.asarray(ctx.unit_ids)
    n = len(ids)
    trains = [np.sort(np.asarray(ctx.spike_times.get(int(u), np.empty(0)), dtype=float)) for u in ids]
    sizes = np.array([x.size for x in trains], dtype=np.int64)
    off = np.concatenate([[0], np.cumsum(sizes)]).astype(np.int64)
    t_all = np.concatenate(trains) if n else np.empty(0)
    fs = float(ctx.sampling_frequency)
    dur = float(ctx.duration)

    def pack(wu, bu, **kw):
        conn = {"wu": wu, "bu": bu, "directed": False, **kw}
        arrays = {"sttc_wu": ArrayFeature(wu, ids), "sttc_bu": ArrayFeature(bu.astype(float), ids)}
        return FamilyResult(network={}, extra={"connectivity": conn}, arrays=arrays)

    if t_all.size == 0:
        return pack(np.zeros((n, n)), np.zeros((n, n), dtype=bool))

    dt = p.max_lag_s
    wu = _sttc_all(t_all, off, dt, 0.0, dur)

    jitter_sd = p.jitter_sd_s if p.jitter_sd_s is not None else 2 * dt
    if p.surrogate_method == "jitter" and p.jitter_sd_s is not None and jitter_sd <= dt:
        warnings.warn(f"STTC jitter SD ({jitter_sd:g} s) does not exceed max_lag_s ({dt:g} s): the "
                      "surrogates keep most coincidences and few pairs can be significant.")
    rng = make_rng(ctx.seed, "sttc")
    nbins = int(round_half_away(fs * t_all.max()))
    bins = round_half_away(t_all * fs)
    unit = np.repeat(np.arange(n, dtype=float), sizes)
    sd_bins = jitter_sd * fs

    S = p.n_surrogates
    keep_all = p.edge_test == "percentile"
    store = np.full((S, n, n), np.nan) if keep_all else None
    cnt = np.zeros((n, n))
    mean = np.zeros((n, n))
    m2 = np.zeros((n, n))
    for s in range(S):
        new = _surrogate_trains(bins, unit, off, nbins, p.surrogate_method, sd_bins, rng)
        m = _sttc_all(new / fs, off, dt, 0.0, dur)
        if keep_all:
            store[s] = m
        ok = ~np.isnan(m)
        cnt += ok
        delta = np.where(ok, m - mean, 0.0)
        mean += np.where(ok, delta / np.maximum(cnt, 1), 0.0)
        m2 += np.where(ok, delta * (m - mean), 0.0)

    with np.errstate(all="ignore"):
        mu = np.where(cnt > 0, mean, np.nan)
        sd = np.where(cnt > 1, np.sqrt(m2 / np.maximum(cnt - 1, 1)), np.where(cnt == 1, 0.0, np.nan))
        if p.edge_test == "fdr":
            z = (wu - mu) / sd
            z[(sd == 0) & (wu > mu)] = np.inf
            z[(sd == 0) & (wu <= mu)] = -np.inf
            pv = 1 - ndtr(z)
            ut = np.triu(np.ones((n, n), dtype=bool), 1) & ~np.isnan(z)
            q = np.full((n, n), np.nan)
            q[ut] = bh_fdr(pv[ut])
            q = np.fmin(q, q.T)
            bu = q <= p.fdr
            p_cut = max([*pv[ut & (q <= p.fdr)], 0.0])
            thr = mu + ndtri(1 - p_cut) * sd
            thr[np.isnan(z)] = np.nan
            extra = {"p": np.fmin(pv, pv.T), "q": q, "z": z, "threshold": thr}
        else:
            thr = np.nanpercentile(store, p.percentile, axis=0, method="hazen")
            bu = wu > thr
            extra = {"threshold": thr}
    np.fill_diagonal(bu, False)
    return pack(wu, bu, **extra)
