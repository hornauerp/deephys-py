"""Network burst detection ("ISINJoint") and burst timing / shape.

Port of MATLAB DeePhys ``detectNetworkBursts`` and ``burstShape``. The detector removes
uncoupled or tonic units, chooses the ISI_N window size N and threshold jointly against
circularly shifted surrogates, selects the burst level among the maxima of the significance map
and splits bursts at deep silences (superbursts). Only the ISINJoint path and the fixed-N plain
ISI_N path are implemented.

Random draws (unit surrogates, null maps, chance estimates, gap test) come from a numpy
``Generator``, so they differ from MATLAB's streams. ``inject`` lets a caller supply the
random-dependent unit removal and null statistics, which makes the remaining path
deterministic.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from numba import njit
from scipy.special import erfcinv, ive

EPS = float(np.finfo(float).eps)


# --------------------------------------------------------------------------------------------
# small MATLAB-compatible helpers
# --------------------------------------------------------------------------------------------

def colon(start: float, step: float, stop: float) -> np.ndarray:
    """MATLAB ``start:step:stop`` for ``step > 0`` (elements ``start + k * step``)."""
    span = stop - start
    if span < 0:
        return np.empty(0)
    tmp = np.round(span / step)
    if abs(tmp * step - span) < 3.0 * EPS * max(abs(start), abs(stop)):
        n = int(tmp)
    else:
        n = int(np.floor(span / step))
    v = start + np.arange(n + 1) * step
    if v[-1] > stop:
        v[-1] = stop
    return v


def mround(x):
    """Round half away from zero."""
    x = np.asarray(x, dtype=float)
    return np.sign(x) * np.floor(np.abs(x) + 0.5)


def prctile(x: np.ndarray, p: float) -> float:
    """MATLAB ``prctile`` (Hazen) of a vector, NaN ignored."""
    x = np.asarray(x, dtype=float)
    x = x[~np.isnan(x)]
    if x.size == 0:
        return np.nan
    return float(np.percentile(x, p, method="hazen"))


def median_mat(x: np.ndarray) -> float:
    x = np.asarray(x, dtype=float)
    return float(np.median(x)) if x.size else np.nan


def std1(x: np.ndarray) -> float:
    """Sample SD (N - 1); 0 for a single value, NaN for none (MATLAB ``std``)."""
    x = np.asarray(x, dtype=float)
    if x.size == 0:
        return np.nan
    if x.size == 1:
        return 0.0
    return float(np.std(x, ddof=1))


def movmean_shrink(x: np.ndarray, w: int, omitnan: bool = False) -> np.ndarray:
    """Centred moving mean over the last axis with an odd window that shrinks at the ends."""
    x = np.asarray(x, dtype=float)
    h = w // 2
    n = x.shape[-1]
    nanm = np.isnan(x) if omitnan else np.zeros(x.shape, bool)
    xs = np.where(nanm, 0.0, x)
    s = np.zeros(x.shape)
    cnt = np.zeros(x.shape)
    for k in range(-h, h + 1):
        lo, hi = max(0, -k), min(n, n - k)  # destination range
        s[..., lo:hi] += xs[..., lo + k:hi + k]
        cnt[..., lo:hi] += ~nanm[..., lo + k:hi + k]
    with np.errstate(invalid="ignore", divide="ignore"):
        return s / cnt


def runs(mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Start and (inclusive) end index of each run of True."""
    e = np.diff(np.concatenate(([0], np.asarray(mask, dtype=np.int8), [0])))
    return np.flatnonzero(e == 1), np.flatnonzero(e == -1) - 1


# --------------------------------------------------------------------------------------------
# numba kernels
# --------------------------------------------------------------------------------------------

@njit(cache=True)
def _prev_same(iu, n_units):
    prev = np.empty(iu.size, np.int64)
    last = np.full(n_units, -1, np.int64)
    for i in range(iu.size):
        prev[i] = last[iu[i]]
        last[iu[i]] = i
    return prev


@njit(cache=True)
def _isin_runs(t, N, thr, edge_isi):
    """First / last spike index of runs of links covered by a window of N spikes spanning <= thr."""
    M = t.size
    if M < max(N, 2):
        return np.empty(0, np.int64), np.empty(0, np.int64)
    d = np.zeros(M + 1, np.int64)
    anyw = False
    for j in range(M - N + 1):
        if t[j + N - 1] - t[j] <= thr:
            d[j] += 1
            d[j + N - 1] -= 1
            anyw = True
    if not anyw:
        return np.empty(0, np.int64), np.empty(0, np.int64)
    i0 = np.empty(M, np.int64)
    i1 = np.empty(M, np.int64)
    nb = 0
    acc = 0
    inrun = False
    for i in range(M - 1):
        acc += d[i]
        if acc > 0:
            if not inrun:
                i0[nb] = i
                inrun = True
        elif inrun:
            i1[nb] = i
            nb += 1
            inrun = False
    if inrun:
        i1[nb] = M - 1
        nb += 1
    i0 = i0[:nb].copy()
    i1 = i1[:nb].copy()
    if np.isfinite(edge_isi) and N > 1:
        kw = min(N, 10)
        span = (kw - 1) * edge_isi
        for k in range(nb):
            while i1[k] - i0[k] >= kw and t[i0[k] + kw - 1] - t[i0[k]] > span:
                i0[k] += 1
            while i1[k] - i0[k] >= kw and t[i1[k]] - t[i1[k] - kw + 1] > span:
                i1[k] -= 1
    return i0, i1


@njit(cache=True)
def _run_units(prev, i0, i1):
    out = np.zeros(i0.size, np.int64)
    for k in range(i0.size):
        c = 0
        for i in range(i0[k], i1[k] + 1):
            if prev[i] < i0[k]:
                c += 1
        out[k] = c
    return out


@njit(cache=True)
def _unit_rates(t, u, n_units, i0, i1, duration):
    """Rate of every unit outside the runs (its spikes there / time there)."""
    M = t.size
    d = np.zeros(M + 1, np.int64)
    span = 0.0
    for k in range(i0.size):
        d[i0[k]] += 1
        d[i1[k] + 1] -= 1
        span += t[i1[k]] - t[i0[k]]
    tout = max(duration - span, 1.0)
    cnt = np.zeros(n_units)
    acc = 0
    for i in range(M):
        acc += d[i]
        if acc <= 0:
            cnt[u[i]] += 1.0
    return cnt / tout


@njit(cache=True)
def _hist_logspan(t, N, edges, floor_v):
    """histcounts(log10(max(t(N:end) - t(1:end-N+1), floor_v)), edges)."""
    nb = edges.size - 1
    h = np.zeros(nb, np.int64)
    step = edges[1] - edges[0]
    e0 = edges[0]
    for j in range(t.size - N + 1):
        d = t[j + N - 1] - t[j]
        if d < floor_v:
            d = floor_v
        x = np.log10(d)
        if x < e0 or x > edges[nb]:
            continue
        k = int((x - e0) / step)
        if k > nb - 1:
            k = nb - 1
        while k > 0 and x < edges[k]:
            k -= 1
        while k < nb - 1 and x >= edges[k + 1]:
            k += 1
        h[k] += 1
    return h


@njit(cache=True)
def _flood(order, v, nr, nc, minz, frac):
    """Union-find flooding from the top of the map (8-neighbourhood); see levelBasins."""
    n = v.size
    parent = np.full(n, -1, np.int64)
    pk = np.full(n, -1, np.int64)
    closed = np.zeros(n, np.bool_)
    pr = np.full(n, np.nan)
    roots = np.empty(8, np.int64)
    for oi in range(order.size):
        idx = order[oi]
        i = idx % nr
        j = idx // nr
        k = 0
        for di in range(-1, 2):
            for dj in range(-1, 2):
                ii = i + di
                jj = j + dj
                if (di == 0 and dj == 0) or ii < 0 or ii >= nr or jj < 0 or jj >= nc:
                    continue
                nbr = ii + jj * nr
                if parent[nbr] < 0:
                    continue
                while parent[nbr] != nbr:
                    nbr = parent[nbr]
                roots[k] = nbr
                k += 1
        if k == 0:
            parent[idx] = idx
            pk[idx] = idx
            continue
        rs = np.sort(roots[:k])
        m = 1
        for q in range(1, k):
            if rs[q] != rs[m - 1]:
                rs[m] = rs[q]
                m += 1
        top = rs[0]
        for q in range(1, m):
            if v[pk[rs[q]]] > v[pk[top]]:
                top = rs[q]
        for q in range(m):
            r = rs[q]
            if r == top or closed[r]:
                continue
            h = v[pk[r]]
            if h - v[idx] >= max(minz, frac * h):
                closed[r] = True
                pr[r] = h - v[idx]
            else:
                parent[r] = top
        parent[idx] = top
    root = np.full(n, -1, np.int64)
    for idx in range(n):
        if parent[idx] >= 0:
            q = idx
            while parent[q] != q:
                q = parent[q]
            root[idx] = q
    return pk, closed, pr, root


@njit(cache=True)
def _overlap_count(a, b):
    """For every column of a (2 x n): number of columns of b (2 x m) overlapping it."""
    out = np.zeros(a.shape[1], np.int64)
    for i in range(a.shape[1]):
        c = 0
        for j in range(b.shape[1]):
            if a[0, i] <= b[1, j] and a[1, i] >= b[0, j]:
                c += 1
        out[i] = c
    return out


@njit(cache=True)
def _within(a, b):
    """For every column of a: contained (with 1e-9 slack) in some column of b."""
    out = np.zeros(a.shape[1], np.bool_)
    for i in range(a.shape[1]):
        for j in range(b.shape[1]):
            if a[0, i] >= b[0, j] - 1e-9 and a[1, i] <= b[1, j] + 1e-9:
                out[i] = True
                break
    return out


@njit(cache=True)
def _first_containing(a, b):
    """For every column of a: index of the first column of b containing it (1e-9 slack), or -1."""
    out = np.full(a.shape[1], -1, np.int64)
    for i in range(a.shape[1]):
        for j in range(b.shape[1]):
            if a[0, i] >= b[0, j] - 1e-9 and a[1, i] <= b[1, j] + 1e-9:
                out[i] = j
                break
    return out


@njit(cache=True)
def _quiet_gaps(qs, qf, b1, b2, need):
    """For each gap (b2[j], b1[j+1]): a quiet run overlaps it by >= need."""
    nb = b1.size
    out = np.zeros(max(nb - 1, 0), np.bool_)
    for j in range(nb - 1):
        for q in range(qs.size):
            ov = min(qf[q], b1[j + 1]) - max(qs[q], b2[j])
            if ov >= need:
                out[j] = True
                break
    return out


@njit(cache=True)
def _refine_loop(r, c, eb, B, level, sm, pad):
    nbr = B.shape[1]
    B0 = B.copy()
    out = B.copy()
    pk = np.full(nbr, np.nan)
    # runs above the level, at least 2 * sm bins
    n = r.size
    rs0 = np.empty(n, np.int64)
    rs1 = np.empty(n, np.int64)
    nr = 0
    i = 0
    while i < n:
        if r[i] > level:
            j = i
            while j + 1 < n and r[j + 1] > level:
                j += 1
            if j - i + 1 >= 2 * sm:
                rs0[nr] = i
                rs1[nr] = j
                nr += 1
            i = j + 1
        else:
            i += 1
    rs0 = rs0[:nr]
    rs1 = rs1[:nr]
    c_end = c[rs1]
    c_start = c[rs0]
    for i in range(nbr):
        lo = -np.inf
        if i > 0:
            lo = B0[1, i - 1]
        hi = np.inf
        if i < nbr - 1:
            hi = B0[0, i + 1]
        p1 = np.searchsorted(c_end, B0[0, i] - pad, side="left")
        p2 = np.searchsorted(c_start, B0[1, i] + pad, side="right")
        if p1 < p2:
            out[0, i] = max(eb[rs0[p1]], lo)
            out[1, i] = min(eb[rs1[p2 - 1] + 1], hi)
        k0 = np.searchsorted(c, out[0, i], side="left")
        k1 = np.searchsorted(c, out[1, i], side="right")
        if k1 <= k0:
            m = 0
            best = np.inf
            mid = (out[0, i] + out[1, i]) / 2
            for q in range(c.size):
                dd = abs(c[q] - mid)
                if dd < best:
                    best = dd
                    m = q
            pk[i] = c[m]
        else:
            m = k0
            for q in range(k0, k1):
                if r[q] > r[m]:
                    m = q
            pk[i] = c[m]
    return out, pk


@njit(cache=True)
def _crossing(r, c, frm, limit, level, d):
    j = frm
    while j != limit and r[j] > level:
        j += d
    if r[j] > level:
        return c[j]
    j2 = j - d
    f = (r[j2] - level) / max(r[j2] - r[j], 2.220446049250313e-16)
    return c[j2] + d * f * (c[1] - c[0])


@njit(cache=True)
def _shape_loop(r, c, ts, te, pk, bnd, base, level):
    nb = ts.size
    on = np.full(nb, np.nan)
    off = np.full(nb, np.nan)
    fl = np.full(nb, np.nan)
    fr = np.full(nb, np.nan)
    n = r.size
    for i in range(nb):
        lo = 0
        if i > 0:
            lo = min(bnd[i - 1], pk[i])
        hi = n - 1
        if i < nb - 1:
            hi = max(bnd[i], pk[i])
        amp = r[pk[i]] - base
        if not amp > 0:
            continue
        lev = base + level * amp
        lev2 = base + min(1.0, 2 * level) * amp
        first = pk[i]
        last = pk[i]
        j = lo
        while j <= hi:
            if r[j] > lev:
                k = j
                while k + 1 <= hi and r[k + 1] > lev:
                    k += 1
                mi = j
                for q in range(j, k + 1):
                    if r[q] > r[mi]:
                        mi = q
                keep = ((j <= pk[i] and k >= pk[i]) or (c[k] >= ts[i] and c[j] <= te[i])) \
                    and r[mi] >= lev2
                if keep:
                    if mi < first:
                        first = mi
                    if mi > last:
                        last = mi
                j = k + 1
            else:
                j += 1
        on[i] = _crossing(r, c, first, lo, lev, -1)
        off[i] = _crossing(r, c, last, hi, lev, 1)
        half = base + 0.5 * amp
        fl[i] = _crossing(r, c, pk[i], lo, half, -1)
        fr[i] = _crossing(r, c, pk[i], hi, half, 1)
    return on, off, fl, fr


# --------------------------------------------------------------------------------------------
# burst shape
# --------------------------------------------------------------------------------------------

SHAPE_COLUMNS = ["Peak", "PeakRate", "Baseline", "Onset", "Offset", "Duration", "Rise", "Fall",
                 "FWHM"]


def _mark(c: np.ndarray, lo: np.ndarray, hi: np.ndarray) -> np.ndarray:
    """Mask of bins with centre in any [lo_i, hi_i]."""
    d = np.zeros(c.size + 1, np.int64)
    a = np.searchsorted(c, lo, side="left")
    b = np.searchsorted(c, hi, side="right")
    ok = b > a
    np.add.at(d, a[ok], 1)
    np.add.at(d, b[ok], -1)
    return np.cumsum(d[:-1]) > 0


def burst_shape(spike_times, t_start, t_end, duration: float, level: float = 0.25,
                bin: float = 0.002, sigma: float = 0.005, pad: float = 0.05) -> pd.DataFrame:
    """Burst timing and shape from the smoothed population rate (MATLAB ``burstShape``)."""
    if not 0 < level < 1:
        raise ValueError("level must be in (0, 1)")
    ts = np.asarray(t_start, dtype=float).ravel()
    te = np.asarray(t_end, dtype=float).ravel()
    nb = ts.size
    if nb == 0:
        return pd.DataFrame(np.zeros((0, len(SHAPE_COLUMNS))), columns=SHAPE_COLUMNS)
    o = np.argsort(ts, kind="stable")
    ts, te = ts[o], te[o]
    eb = colon(0.0, bin, duration + bin)
    r = np.histogram(np.asarray(spike_times, dtype=float), eb)[0] / bin
    kk = int(np.ceil(4 * sigma / bin))
    k = np.arange(-kk, kk + 1)
    g = np.exp(-0.5 * (k * bin / sigma) ** 2)
    r = np.convolve(r, g / g.sum(), mode="same")
    c = eb[:-1] + bin / 2
    inb = _mark(c, ts - 0.1, te + 0.1)
    base = median_mat(r[~inb])
    if np.isnan(base):
        base = prctile(r, 20)
    pk = np.zeros(nb, np.int64)
    for i in range(nb):
        a = np.searchsorted(c, ts[i] - pad, side="left")
        b = np.searchsorted(c, te[i] + pad, side="right")
        if b <= a:
            pk[i] = int(np.argmin(np.abs(c - (ts[i] + te[i]) / 2)))
        else:
            pk[i] = a + int(np.argmax(r[a:b]))
    bnd = np.zeros(max(nb - 1, 0), np.int64)
    for i in range(nb - 1):
        a = np.searchsorted(c, te[i], side="left")
        b = np.searchsorted(c, ts[i + 1], side="right")
        if b <= a:
            a, b = min(pk[i], pk[i + 1]), max(pk[i], pk[i + 1]) + 1
        bnd[i] = a + int(np.argmin(r[a:b]))
    on, off, fl, fr = _shape_loop(r, c, ts, te, pk, bnd, base, level)
    tp = c[pk]
    S = np.column_stack([tp, r[pk], np.full(nb, base), on, off, off - on, tp - on, off - tp,
                         fr - fl])
    out = np.empty_like(S)
    out[o] = S
    return pd.DataFrame(out, columns=SHAPE_COLUMNS)


# --------------------------------------------------------------------------------------------
# detector
# --------------------------------------------------------------------------------------------

@dataclass
class DetectOptions:
    """Options of ``detect_network_bursts`` (MATLAB names in snake case)."""

    tonic_method: str = "gini"
    tonic_min_rate: float | str = "median"
    firing_rates: np.ndarray | None = None
    cv_isi: np.ndarray | None = None
    n_surrogates: int = 20
    n_values: np.ndarray | None = None
    log_bin: float = 0.02
    min_z: float = 3.0
    min_effect: float = 0.05
    min_class_fraction: float = 0.001
    coupling_bin: float = 0.05
    gini_bin: float | None = None  # None: adaptive
    gini_spikes_per_bin: float = 3.0
    min_unit_spikes: int = 20
    min_burst_units: int | None = None
    main_scale: str = "contiguity"
    min_quiet_gap: float = 0.2
    level_prominence: float = 0.25
    max_chance: float = 0.02
    shape_level: float = 0.25
    split_level: float = 0.5
    n: int | None = None
    threshold: float | None = None


TONIC_METHODS = ("coupling", "gini", "regular", "coupling+regular", "either", "both", "legacy",
                 "none")

UNIT_COLUMNS = ["Unit", "NSpikes", "Rate", "Coupling", "CouplingZ", "Gini", "GiniRatio", "GiniZ"]
REJ_COLUMNS = ["N", "Threshold", "Score", "Z", "NBursts", "MedianUnits", "Level", "Reason"]


def _gini_counts(x: np.ndarray) -> np.ndarray:
    """Gini coefficient of counts per row (NaN where a row sums to zero)."""
    x = np.sort(np.atleast_2d(x).astype(float), axis=1)
    n = x.shape[1]
    s = x.sum(axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        g = 2 * (x * np.arange(1, n + 1)).sum(axis=1) / (n * s) - (n + 1) / n
    g[s == 0] = np.nan
    return g


def unit_metrics(t, su, duration, o: DetectOptions, rng) -> pd.DataFrame:
    """Population coupling and Gini excess per unit, each z-scored against its own surrogates."""
    units = np.unique(su)
    nu = units.size
    iu = np.searchsorted(units, su)
    n_spk = np.bincount(iu, minlength=nu)
    K = o.n_surrogates
    # population coupling
    eb = colon(0.0, o.coupling_bin, duration + o.coupling_bin)
    nb = eb.size - 1
    b = np.searchsorted(eb, t, side="right") - 1
    b[t == eb[-1]] = nb - 1
    ok = (t >= eb[0]) & (t <= eb[-1])
    X = np.bincount(iu[ok] * nb + b[ok], minlength=nu * nb).reshape(nu, nb).astype(float)
    pop = X.sum(axis=0)
    cc = np.full(nu, np.nan)
    cz = np.full(nu, np.nan)
    for u in range(nu):
        if n_spk[u] < o.min_unit_spikes:
            continue
        x = X[u]
        other = pop - x
        xc, oc = x - x.mean(), other - other.mean()
        den = max(np.sqrt(np.sum(xc * xc) * np.sum(oc * oc)), EPS)
        cc[u] = np.sum(xc * oc) / den
        cross = np.fft.irfft(np.fft.rfft(oc) * np.conj(np.fft.rfft(xc)), n=nb)
        cn = cross[rng.integers(1, nb + 1, size=K) % nb] / den
        cz[u] = (cc[u] - cn.mean()) / max(std1(cn), 1e-6)
    # Gini of binned counts against Poisson firing at the unit's rate
    order = np.argsort(iu, kind="stable")
    bounds = np.concatenate(([0], np.cumsum(n_spk)))
    g = np.full(nu, np.nan)
    gz = np.full(nu, np.nan)
    gx = np.full(nu, np.nan)
    for u in range(nu):
        if n_spk[u] < o.min_unit_spikes:
            continue
        if o.gini_bin is None:
            bu = o.gini_spikes_per_bin / (n_spk[u] / duration)
        else:
            bu = o.gini_bin
        gb = colon(0.0, bu, duration + bu)
        nbin = gb.size - 1
        tu = t[order[bounds[u]:bounds[u + 1]]]
        x = np.histogram(tu, gb)[0]
        g[u] = _gini_counts(x)[0]
        mu = x.mean()
        gx[u] = g[u] / (ive(0, 2 * mu) + ive(1, 2 * mu))
        v = duration * rng.random((K, n_spk[u]))
        idx = np.minimum(np.searchsorted(gb, v, side="right") - 1, nbin - 1)
        cnt = np.bincount((idx + nbin * np.arange(K)[:, None]).ravel(),
                          minlength=K * nbin).reshape(K, nbin)
        gn = _gini_counts(cnt)
        gz[u] = (g[u] - gn.mean()) / max(std1(gn), 1e-6)
    return pd.DataFrame({"Unit": units, "NSpikes": n_spk, "Rate": n_spk / duration,
                         "Coupling": cc, "CouplingZ": cz, "Gini": g, "GiniRatio": gx,
                         "GiniZ": gz})


def isoutlier_median(x: np.ndarray, factor: float) -> np.ndarray:
    """MATLAB ``isoutlier(x, "median", ThresholdFactor=factor)``."""
    x = np.asarray(x, dtype=float)
    center = np.nanmedian(x) if np.any(~np.isnan(x)) else np.nan
    madfactor = -1 / (np.sqrt(2) * erfcinv(1.5))
    amad = madfactor * (np.nanmedian(np.abs(x - center)) if np.any(~np.isnan(x)) else np.nan)
    return (x > center + factor * amad) | (x < center - factor * amad)


def gain_map(t, Nv, edges, min_frac) -> np.ndarray:
    """Per-window log-likelihood gain of a two-Gaussian split of log10 ISI_N at every bin edge."""
    nb = edges.size - 1
    c = (edges[:-1] + edges[1:]) / 2
    w = edges[1] - edges[0]
    vmin = w ** 2 / 12
    G = np.full((len(Nv), nb), np.nan)
    floor_v = 10.0 ** edges[0]
    for i, N in enumerate(Nv):
        N = int(N)
        if t.size <= N:
            continue
        h = _hist_logspan(t, N, edges, floor_v).astype(float)
        H = h.sum()
        if H == 0:
            continue
        p = h / H
        P1 = np.cumsum(p)
        m1 = np.cumsum(p * c)
        q1 = np.cumsum(p * c ** 2)
        P2 = 1 - P1
        m2 = m1[-1] - m1
        q2 = q1[-1] - q1
        P1e = np.maximum(P1, EPS)
        P2e = np.maximum(P2, EPS)
        v1 = np.maximum(q1 / P1e - (m1 / P1e) ** 2, vmin)
        v2 = np.maximum(q2 / P2e - (m2 / P2e) ** 2, vmin)
        vT = max(q1[-1] - m1[-1] ** 2, vmin)
        g = 0.5 * np.log(vT) - (P1 * 0.5 * np.log(v1) + P2 * 0.5 * np.log(v2)) \
            + P1 * np.log(P1e) + P2 * np.log(P2e)
        m = max(min_frac, 50 / H)
        g[(P1 < m) | (P2 < m)] = np.nan
        G[i] = g
    return G


def level_basins(A: np.ndarray, minz: float, frac: float):
    """Levels of the map A (NaN = outside): maxima whose prominence is >= max(minz, frac x height).

    Returns ``lab`` (level index per cell, 0 = none, 1-based), ``peak`` (row, col of each level's
    maximum, 0-based) and ``prom``.
    """
    nr, nc = A.shape
    v = A.ravel(order="F").astype(float)
    ok = np.isfinite(v)
    order = np.argsort(-v, kind="stable")
    order = order[ok[order]].astype(np.int64)
    pk, closed, pr, root = _flood(order, np.where(ok, v, 0.0), nr, nc, float(minz), float(frac))
    rts = np.unique(root[root >= 0])
    rts = rts[v[pk[rts]] >= minz]
    for q in rts[~closed[rts]]:
        pr[q] = v[pk[q]] - np.min(v[root == q])
    rts = rts[pr[rts] >= np.maximum(minz, frac * v[pk[rts]])]
    rts = rts[np.argsort(-v[pk[rts]], kind="stable")]
    lab = np.zeros(v.size, np.int64)
    for L, q in enumerate(rts, start=1):
        lab[root == q] = L
    peak = pk[rts]
    return (lab.reshape((nr, nc), order="F"),
            np.column_stack([peak % nr, peak // nr]) if peak.size else np.zeros((0, 2), int),
            pr[rts])


def _prev_same_list(iu, n_units):
    return _prev_same(np.ascontiguousarray(iu, dtype=np.int64), n_units)


def _recruited(nu, rate, T, min_units, minz, chunk=2000):
    """Bursts recruiting >= min_units units and minz SD more than expected by chance."""
    nu = np.asarray(nu, dtype=float)
    T = np.asarray(T, dtype=float)
    out = np.zeros(nu.size, bool)
    for s in range(0, nu.size, chunk):
        sl = slice(s, s + chunk)
        p = 1 - np.exp(-rate[:, None] * T[None, sl])
        E = p.sum(axis=0)
        V = (p * (1 - p)).sum(axis=0)
        out[sl] = (nu[sl] >= min_units) & (nu[sl] - E >= minz * np.sqrt(V))
    return out


def _core_duration(t, i0, i1):
    n = i1 - i0
    return t[i0 + mround(0.9 * n).astype(np.int64)] - t[i0 + mround(0.1 * n).astype(np.int64)]


def _pop_rate(t, duration, bin, sm):
    eb = colon(0.0, bin, duration + bin)
    r = movmean_shrink(np.histogram(t, eb)[0].astype(float), sm) / bin
    c = eb[:-1] + bin / 2
    return r, c, eb


def _bg_level(r):
    bg = r[r <= prctile(r, 80)]
    return float(np.mean(bg) + 3 * std1(bg))


def _contiguity(r, c, level, B, minquiet, minactive):
    """q = qin x qgap x cov: how well the bursts B match continuous above-background activity."""
    nb = B.shape[1]
    if nb == 0:
        return 0.0, 0.0, 0.0, 0.0
    bin = c[1] - c[0]
    s, f = runs(r <= level)
    long = (f - s + 1) >= minquiet
    qs, qf = c[s[long]], c[f[long]]
    b1, b2 = B[0], B[1]
    if qs.size:
        ix = np.searchsorted(qs, b1, side="right")
        in_q = np.zeros(nb, bool)
        has = ix < qs.size
        in_q[has] = qf[ix[has]] < b2[has]
        # runs are sorted and disjoint: the first run starting after the burst start is the
        # one that can end before the burst end
    else:
        in_q = np.zeros(nb, bool)
    qin = float(np.mean(~in_q))
    qgap = 1.0
    cov = 1.0
    if nb > 1:
        qgap = float(np.mean(_quiet_gaps(qs, qf, b1, b2, (minquiet - 1) * bin)))
    s, f = runs(r > level)
    act = (f - s + 1) >= minactive
    if act.any():
        pk = np.array([r[s[k]:f[k] + 1].max() for k in range(s.size)])
        act = act & (pk >= 0.25 * prctile(pk[act], 90))
        as_, af = c[s[act]], c[f[act]]
        w = (f[act] - s[act] + 1).astype(float)
        covered = _overlap_count(np.vstack([as_, af]), B) > 0
        cov = float(w[covered].sum() / w.sum())
    return qin * qgap * cov, qin, qgap, cov


def _refine_edges(t, B, duration, r, c, eb, sm=5):
    nbr = B.shape[1]
    if nbr == 0:
        return B, np.full(0, np.nan)
    inb = _mark(c, B[0] - 0.1, B[1] + 0.1)
    level = np.inf
    if np.sum(~inb) >= 10:
        level = float(np.mean(r[~inb]) + 2 * std1(r[~inb]))
    return _refine_loop(r, c, eb, np.ascontiguousarray(B), level, sm, 0.05)


def _same_events(A, B):
    na, nb = A.shape[1], B.shape[1]
    if min(na, nb) / max(na, nb) < 0.8:
        return False
    return (np.mean(_overlap_count(A, B) > 0) >= 0.8) and (np.mean(_overlap_count(B, A) > 0) >= 0.8)


def _split_gain(x, cls):
    x = np.asarray(x, dtype=float)
    cls = np.asarray(cls, bool)
    n = x.size
    P1 = cls.mean()
    P2 = 1 - P1
    v1 = max(np.var(x[cls]), 1e-6)
    v2 = max(np.var(x[~cls]), 1e-6)
    vT = max(np.var(x), 1e-6)
    g = 0.5 * np.log(vT) - (P1 * 0.5 * np.log(v1) + P2 * 0.5 * np.log(v2)) \
        + P1 * np.log(P1) + P2 * np.log(P2)
    return np.nan if n < 6 else g


def _ki_gain(X):
    """Best two-Gaussian minimum-error split of every row of X (NaN if no split is allowed)."""
    X = np.sort(np.atleast_2d(X), axis=1)
    K, n = X.shape
    m = max(3, int(np.ceil(0.05 * n)))
    k = np.arange(m, n - m + 1)
    if k.size == 0:
        return np.full(K, np.nan)
    s1 = np.cumsum(X, axis=1)
    q1 = np.cumsum(X ** 2, axis=1)
    P1 = k / n
    P2 = 1 - P1
    s1k, q1k = s1[:, k - 1], q1[:, k - 1]
    v1 = np.maximum(q1k / k - (s1k / k) ** 2, 1e-6)
    v2 = np.maximum((q1[:, -1:] - q1k) / (n - k) - ((s1[:, -1:] - s1k) / (n - k)) ** 2, 1e-6)
    vT = np.maximum(q1[:, -1] / n - (s1[:, -1] / n) ** 2, 1e-6)
    g = 0.5 * np.log(vT)[:, None] - (P1 * 0.5 * np.log(v1) + P2 * 0.5 * np.log(v2)) \
        + P1 * np.log(P1) + P2 * np.log(P2)
    return g.max(axis=1)


def _split_gap_test(fine, coarse, o: DetectOptions, rng):
    """Does the coarser scale bridge short gaps between the finer bursts and not long ones."""
    z = gain = np.nan
    gaps = fine[0, 1:] - fine[1, :-1]
    idx = _first_containing(np.ascontiguousarray(fine), np.ascontiguousarray(coarse))
    bridged = (idx[:-1] == idx[1:]) & (idx[:-1] >= 0)
    ok = gaps > 0
    gaps = np.log10(gaps[ok])
    bridged = bridged[ok]
    if (bridged.sum() < 3 or (~bridged).sum() < 3
            or np.mean(gaps[bridged]) >= np.mean(gaps[~bridged])):
        return z, gain
    gain = _split_gain(gaps, bridged)
    K = 100
    m = np.mean(10.0 ** gaps)
    u = np.maximum(rng.random((K, gaps.size)), np.finfo(float).tiny)
    g0 = _ki_gain(np.log10(-m * np.log(u)))
    z = (gain - np.mean(g0)) / max(std1(g0), 1e-6)
    gain = gain - np.mean(g0)
    return z, gain


def _background_trains(t, iu, n_units, B, pad, duration, K, rng):
    """K surrogate trains of the background outside the bursts B (+- pad), bursts cut out."""
    lo = np.maximum(B[0] - pad, 0.0)
    hi = np.minimum(B[1] + pad, duration)
    o = np.argsort(lo, kind="stable")
    lo, hi = lo[o], hi[o]
    L, H = [lo[0]], [hi[0]]
    for i in range(1, lo.size):
        if lo[i] <= H[-1]:
            H[-1] = max(H[-1], hi[i])
        else:
            L.append(lo[i])
            H.append(hi[i])
    L, H = np.array(L), np.array(H)
    cut = np.concatenate(([0.0], np.cumsum(H - L)))
    T = duration - cut[-1]
    if T <= 0:
        return []
    ns = np.searchsorted(L, t, side="right")
    inside = ns >= 1
    inside[inside] = t[inside] <= H[ns[inside] - 1]
    tc = t[~inside] - cut[ns[~inside]]
    uk = iu[~inside]
    sur = []
    for _ in range(K):
        shift = T * rng.random(n_units)
        v = np.mod(tc + shift[uk], T)
        o = np.argsort(v, kind="stable")
        sur.append((v[o], _prev_same_list(uk[o], n_units), uk[o], T))
    return sur


def _isin(t, N, thr, edge_isi):
    i0, i1 = _isin_runs(t, int(N), float(thr), float(edge_isi))
    return i0, i1


def _chance_bursts(sur, N, thr, min_units, minz, n_units):
    n = 0
    for ts, prev, u, T in sur:
        i0, i1 = _isin(ts, N, thr, np.nan)
        if i0.size == 0:
            continue
        n += _recruited(_run_units(prev, i0, i1), _unit_rates(ts, u, n_units, i0, i1, T),
                        _core_duration(ts, i0, i1), min_units, minz).sum()
    return n / max(len(sur), 1)


def _split_bursts(B, t, iu, prev, n_units, r, c, duration, minq, level, min_units, minz):
    """Split bursts at silences relative to their own peak (superbursts)."""
    nb = B.shape[1]
    if nb == 0:
        return np.zeros((2, 0)), np.zeros(0, int), np.zeros((2, 0))
    i0 = np.searchsorted(t, B[0], side="left")
    i1 = np.searchsorted(t, B[1], side="right") - 1
    rate = _unit_rates(t, iu, n_units, i0.astype(np.int64), i1.astype(np.int64), duration)
    inb = _mark(c, B[0] - 0.1, B[1] + 0.1)
    base = median_mat(r[~inb])
    if np.isnan(base):
        base = 0.0
    pieces, sb_of, SB = [], [], []
    for k in range(nb):
        a = np.searchsorted(c, B[0, k], side="left")
        b = np.searchsorted(c, B[1, k], side="right")
        rw = r[a:b]
        P = B[:, k:k + 1]
        if rw.size > minq:
            th = base + level * (rw.max() - base)
            s, f = runs(rw < th)
            long = ((f - s + 1) >= minq) & (s > 0) & (f < rw.size - 1)
            if long.any():
                cut = (c[a + s[long]] + c[a + f[long]]) / 2
                lo = np.concatenate(([B[0, k]], cut))
                hi = np.concatenate((cut, [B[1, k]]))
                cols = []
                for q in np.flatnonzero(hi > lo):
                    j0 = np.searchsorted(t, lo[q], side="left")
                    j1 = np.searchsorted(t, hi[q], side="right") - 1
                    if j1 <= j0:
                        continue
                    jj0, jj1 = np.array([j0]), np.array([j1])
                    if _recruited(_run_units(prev, jj0, jj1), rate,
                                  _core_duration(t, jj0, jj1), min_units, minz)[0]:
                        cols.append([t[j0], t[j1]])
                P = np.array(cols).T if cols else B[:, k:k + 1]
        if P.shape[1] >= 2:
            SB.append([P[0, 0], P[1, -1]])
            sb_of.extend([len(SB) - 1] * P.shape[1])
        else:
            sb_of.append(-1)
        pieces.append(P)
    return (np.hstack(pieces), np.array(sb_of, dtype=int),
            np.array(SB).T if SB else np.zeros((2, 0)))


def empty_bursts(shape_level: float) -> dict:
    z = np.zeros(0)
    return {"T_start": z, "T_end": z.copy(), "T_peak": z.copy(), "Onset": z.copy(),
            "Offset": z.copy(), "Duration": z.copy(), "Rise": z.copy(), "Fall": z.copy(),
            "FWHM": z.copy(), "PeakRate": z.copy(), "ShapeLevel": shape_level,
            "NUnits": z.copy(), "NSpikes": z.copy(), "Superburst": np.zeros(0, int),
            "best_N": np.nan, "best_ISI_N": np.nan, "Method": "ISINJoint"}


def _empty_info() -> dict:
    return {"Gate": False, "Scales": pd.DataFrame(), "ScaleBursts": [], "ScalePeaks": [],
            "RejectedScales": pd.DataFrame(), "MinBurstUnits": np.nan, "Units": pd.DataFrame(),
            "Landscape": {}, "Levels": pd.DataFrame(), "Superbursts": np.zeros((2, 0))}


def detect_network_bursts(spike_times, spike_units, duration: float,
                          opts: DetectOptions | None = None, rng=None, inject: dict | None = None):
    """Network bursts by ISI_N with N and the threshold chosen jointly against surrogates.

    ``spike_units`` are unit labels (any integers). Returns ``(bursts, info)`` as MATLAB
    ``detectNetworkBursts``; ``bursts["Superburst"]`` is 0-based (-1 = not in a superburst),
    ``info["Units"]["Unit"]`` holds the unit labels, ``Level`` columns count from 1.
    ``inject`` may hold ``removed`` (bool per row of ``info["Units"]``) and ``null_stats``
    ((mean, SD) of the surrogates' best gain per N) to replace the random-dependent steps.
    """
    o = opts or DetectOptions()
    if o.tonic_method not in TONIC_METHODS:
        raise ValueError(f"Unknown tonic method {o.tonic_method!r}")
    if duration <= 0:
        raise ValueError("duration must be positive")
    rng = np.random.default_rng(1) if rng is None else rng
    inject = inject or {}
    spike_times = np.asarray(spike_times, dtype=float).ravel()
    spike_units = np.asarray(spike_units).ravel().astype(np.int64)
    order = np.argsort(spike_times, kind="stable")
    spike_times, spike_units = spike_times[order], spike_units[order]
    bursts = empty_bursts(o.shape_level)
    info = _empty_info()

    # fixed parameters: plain ISI_N on all spikes
    if o.n is not None or o.threshold is not None:
        if o.n is None or o.threshold is None:
            raise ValueError("Give both n and threshold for fixed-parameter ISI_N.")
        i0, i1 = _isin(spike_times, o.n, o.threshold, np.nan)
        bursts["T_start"], bursts["T_end"] = spike_times[i0], spike_times[i1]
        bursts["best_N"], bursts["best_ISI_N"], bursts["Method"] = o.n, o.threshold, "ISIN"
        info["Gate"] = np.nan
        return bursts, info

    # 1. uncoupled / tonic units
    if spike_times.size == 0:
        return bursts, info
    U = unit_metrics(spike_times, spike_units, duration, o, rng)
    cz, gz = U["CouplingZ"].to_numpy(), U["GiniZ"].to_numpy()
    with np.errstate(invalid="ignore"):
        m = o.tonic_method
        if m == "coupling":
            rm = cz < o.min_z
        elif m == "gini":
            rm = gz < o.min_z
        elif m == "regular":
            rm = gz < -o.min_z
        elif m == "coupling+regular":
            rm = (cz < o.min_z) | (gz < -o.min_z)
        elif m == "either":
            rm = (cz < o.min_z) | (gz < o.min_z)
        elif m == "both":
            rm = (cz < o.min_z) & (gz < o.min_z)
        elif m == "legacy":
            if o.firing_rates is None or o.cv_isi is None:
                raise ValueError('tonic_method "legacy" needs firing_rates and cv_isi')
            fr = np.asarray(o.firing_rates, float).ravel()
            cv = np.asarray(o.cv_isi, float).ravel()
            tonic = np.flatnonzero(isoutlier_median(fr, 1) & (fr > np.median(fr))
                                   & (cv < np.mean(cv)))
            rm = np.isin(U["Unit"].to_numpy(), tonic)
        else:
            rm = np.zeros(len(U), bool)
    floor_hz = o.tonic_min_rate
    if isinstance(floor_hz, str) and floor_hz == "median":
        rates = U["Rate"].to_numpy()[U["NSpikes"].to_numpy() >= o.min_unit_spikes]
        floor_hz = median_mat(rates)
    info["TonicMinRate"] = floor_hz
    removed = rm & (U["NSpikes"].to_numpy() >= o.min_unit_spikes) & (U["Rate"].to_numpy() >= floor_hz)
    if "removed" in inject:
        removed = np.asarray(inject["removed"], bool)
    U["Removed"] = removed
    info["Units"] = U
    keep_units = U["Unit"].to_numpy()[~removed]
    k = np.isin(spike_units, keep_units)
    t, su = spike_times[k], spike_units[k]
    n_kept = np.unique(su).size
    min_units = o.min_burst_units
    if min_units is None:
        min_units = max(5, int(np.ceil(0.1 * np.sum(U["NSpikes"].to_numpy() >= o.min_unit_spikes))))
    info["MinBurstUnits"] = min_units
    if n_kept < min_units or t.size < 100:
        return bursts, info

    # 2. G(N, t) of the data and of the surrogates
    Nv = o.n_values
    if Nv is None:
        n_lo = max(3, min_units)
        top = max(2 * n_lo, min(20 * n_kept, t.size / 20))
        Nv = np.unique(mround(10.0 ** np.linspace(np.log10(n_lo), np.log10(top), 30)))
    Nv = np.asarray(Nv, dtype=float)
    nN = Nv.size
    edges = np.arange(np.floor(np.log10(1e-4) / o.log_bin),
                      np.ceil(np.log10(duration) / o.log_bin) + 1) * o.log_bin
    G = gain_map(t, Nv, edges, o.min_class_fraction)
    S = o.n_surrogates
    iu = np.unique(su, return_inverse=True)[1].astype(np.int64)
    n_units_kept = int(iu.max()) + 1
    g_sur = np.zeros(G.shape)
    if "null_stats" in inject:
        mu0, sd0 = (np.asarray(a, float) for a in inject["null_stats"])
    else:
        null_max = np.full((S, nN), np.nan)
        for s in range(S):
            shift = duration * rng.random(n_units_kept)
            ts = np.sort(np.mod(t + shift[iu], duration))
            Gs = gain_map(ts, Nv, edges, o.min_class_fraction)
            with np.errstate(all="ignore"):
                null_max[s] = np.where(np.isnan(Gs).all(axis=1), np.nan, np.nanmax(
                    np.where(np.isnan(Gs), -np.inf, Gs), axis=1))
            g_sur += np.where(np.isnan(Gs), 0.0, Gs) / S
        with np.errstate(all="ignore"):
            cnt = (~np.isnan(null_max)).sum(axis=0)
            mu0 = np.where(cnt > 0, np.nansum(null_max, axis=0) / np.maximum(cnt, 1), np.nan)
            sd = np.array([std1(null_max[~np.isnan(null_max[:, j]), j]) if cnt[j] > 0 else np.nan
                           for j in range(nN)])
        sd0 = np.fmax(sd, 1e-6)
    centers = edges[:-1] + o.log_bin / 2
    info["Landscape"] = {"N": Nv, "LogT": centers, "Gain": G, "GainSurrogateMean": g_sur,
                         "NullMaxMean": mu0, "NullMaxSD": sd0}

    # 3. levels: distinct maxima of the significance map
    Z = (G - mu0[:, None]) / sd0[:, None]
    Zs = movmean_shrink(Z, 3, omitnan=True)
    Zs[np.isnan(G)] = np.nan
    with np.errstate(invalid="ignore"):
        sig = (Z >= o.min_z) & (G - mu0[:, None] >= o.min_effect)
    lab, lvl_peak, lvl_prom = level_basins(Zs, o.min_z, o.level_prominence)
    nl = lvl_prom.size
    cand = []
    for L in range(1, nl + 1):
        for n in range(nN):
            cols = np.flatnonzero((lab[n] == L) & sig[n])
            if cols.size == 0:
                continue
            cand.append((n, cols[int(np.argmax(Zs[n, cols]))], L))
    if not cand:
        return bursts, info
    cand = np.array(cand, dtype=int)

    rr, cc, eb_pop = _pop_rate(t, duration, 0.005, 5)
    lvl = _bg_level(rr)
    minq = max(1, int(mround(o.min_quiet_gap / 0.005)))
    nc = cand.shape[0]
    thr = 10.0 ** edges[cand[:, 1] + 1]
    cz_ = Z[cand[:, 0], cand[:, 1]]
    cg = G[cand[:, 0], cand[:, 1]]
    cs = cg - mu0[cand[:, 0]]
    valid = np.zeros(nc, bool)
    Braw, Bref, Pk = [None] * nc, [None] * nc, [None] * nc
    nbur = np.zeros(nc)
    mu = np.full(nc, np.nan)
    mx = np.full(nc, np.nan)
    q4 = np.full((nc, 4), np.nan)
    rej = []
    prev = _prev_same_list(iu, n_units_kept)
    for c in range(nc):
        N = int(Nv[cand[c, 0]])
        x = np.log10(np.maximum(t[N - 1:] - t[:t.size - N + 1], 1e-6))
        lt = np.log10(thr[c])
        lo_m, hi_m = x <= lt, x > lt
        if lo_m.any() and hi_m.any():
            edge_isi = 10 ** ((np.mean(x[lo_m]) + np.mean(x[hi_m])) / 2) / (N - 1)
        else:
            edge_isi = thr[c] / (N - 1)
        i0, i1 = _isin(t, N, thr[c], edge_isi)
        nu_b = _run_units(prev, i0, i1)
        ok_b = _recruited(nu_b, _unit_rates(t, iu, n_units_kept, i0, i1, duration),
                          _core_duration(t, i0, i1) if i0.size else np.zeros(0), min_units, o.min_z) \
            if i0.size else np.zeros(0, bool)
        mu[c] = median_mat(nu_b)
        mx[c] = np.mean(ok_b) if ok_b.size else np.nan
        if not ok_b.any():
            rej.append((N, thr[c], cs[c], cz_[c], i0.size, mu[c], cand[c, 2], "units"))
            continue
        B = np.vstack([t[i0[ok_b]], t[i1[ok_b]]])
        if B.shape[1] < 5:
            rej.append((N, thr[c], cs[c], cz_[c], B.shape[1], mu[c], cand[c, 2],
                        "too few bursts"))
            continue
        valid[c] = True
        Braw[c] = B
        nbur[c] = B.shape[1]
        Bref[c], Pk[c] = _refine_edges(t, B, duration, rr, cc, eb_pop)
        q4[c] = _contiguity(rr, cc, lvl, Bref[c], minq, 2 * 5)
    if rej:
        info["RejectedScales"] = pd.DataFrame(rej, columns=REJ_COLUMNS)
    if not valid.any():
        return bursts, info

    # 4. the burst level, its operating point and the other levels
    chance = np.full(nc, np.nan)

    def get_chance(c):
        sur = _background_trains(t, iu, n_units_kept, Bref[c], 0.05, duration, 5, rng)
        return _chance_bursts(sur, int(Nv[cand[c, 0]]), thr[c], min_units, o.min_z, n_units_kept)

    rep = np.full(nl, -1, int)
    tol = np.full(nl, np.nan)
    for L in range(1, nl + 1):
        k = np.flatnonzero(valid & (cand[:, 2] == L))
        if k.size == 0:
            continue
        k = k[q4[k, 0] >= q4[k, 0].max() - 0.05]
        for c in k:
            chance[c] = get_chance(c)
        oo = np.lexsort((-q4[k, 0], chance[k] / nbur[k]))
        c = k[oo[0]]
        if chance[c] <= 0.25 * nbur[c]:
            rep[L - 1] = c
            tol[L - 1] = max(o.max_chance, chance[c] / nbur[c])
    lv_ok = np.flatnonzero(rep >= 0)
    op = -1
    main_L = -1
    if lv_ok.size:
        if o.main_scale == "score":
            main_L = lv_ok[int(np.argmax(cs[rep[lv_ok]]))]
        else:
            qr = q4[rep[lv_ok]]
            qual = lv_ok[(qr[:, 1] >= 0.5) & (qr[:, 2] >= 0.5) & (qr[:, 3] >= 0.5)]
            if qual.size:
                main_L = qual[int(np.argmin(thr[rep[qual]]))]
            else:
                main_L = lv_ok[int(np.argmax(q4[rep[lv_ok], 0]))]
        R = Braw[rep[main_L]]
        k = np.flatnonzero(valid & (cand[:, 2] == main_L + 1))
        k = k[np.lexsort((Nv[cand[k, 0]], thr[k]))]
        op = rep[main_L]
        for c in k:
            if thr[c] >= thr[op]:
                break
            h = _overlap_count(R, Braw[c])
            if np.mean(h >= 1) < 0.9 or np.mean(h >= 2) > 0.1:
                continue
            if np.isnan(chance[c]):
                chance[c] = get_chance(c)
            if chance[c] <= tol[main_L] * nbur[c]:
                op = c
                break
    with np.errstate(invalid="ignore"):
        tested = np.flatnonzero(~np.isnan(chance) & ~(chance <= tol[cand[:, 2] - 1] * nbur))
    if tested.size:
        extra = pd.DataFrame({"N": Nv[cand[tested, 0]], "Threshold": thr[tested],
                              "Score": cs[tested], "Z": cz_[tested], "NBursts": nbur[tested],
                              "MedianUnits": mu[tested], "Level": cand[tested, 2],
                              "Reason": "chance"})
        info["RejectedScales"] = _concat_rej(info["RejectedScales"], extra)
    if lv_ok.size == 0:
        return bursts, info

    # sub-events: the most significant finer candidate that splits most main bursts
    sub = -1
    kf = np.flatnonzero(valid & (thr < thr[op]))
    if kf.size:
        frac2 = np.array([np.mean(_overlap_count(Braw[op], Braw[c]) >= 2) for c in kf])
        kf = kf[frac2 >= 0.5]
        if kf.size:
            sub = kf[int(np.argmax(cz_[kf]))]
    others = rep[np.setdiff1d(lv_ok, [main_L])]
    others = np.array([c for c in others if not _same_events(Braw[c], Braw[op])], dtype=int)
    if sub >= 0:
        others = np.array([c for c in others
                           if c != sub and not _same_events(Braw[c], Braw[sub])], dtype=int)
    sc = np.concatenate(([op], [sub] if sub >= 0 else [], others)).astype(int)
    nsc = sc.size
    sb = [Bref[c] for c in sc]
    pks = [Pk[c] for c in sc]
    nb_sc = nbur[sc]
    inside_main = np.full(nsc, np.nan)
    contains_main = np.full(nsc, np.nan)
    gap_z = np.full(nsc, np.nan)
    keep_sc = np.ones(nsc, bool)
    for c in range(1, nsc):
        inside_main[c] = np.mean(_within(sb[c], sb[0]))
        contains_main[c] = np.mean(_within(sb[0], sb[c]))
        if max(inside_main[c], contains_main[c]) >= 0.5:
            if contains_main[c] >= inside_main[c]:
                fine, coarse = sb[0], sb[c]
            else:
                fine, coarse = sb[c], sb[0]
            gz_, gg = _split_gap_test(fine, coarse, o, rng)
            gap_z[c] = gz_
            keep_sc[c] = bool(gz_ >= o.min_z and gg >= o.min_effect)
        elif max(np.mean(_overlap_count(sb[c], sb[0]) > 0),
                 np.mean(_overlap_count(sb[0], sb[c]) > 0)) >= 0.2:
            keep_sc[c] = False
    info["Gate"] = True
    refN = np.full(nl, np.nan)
    refT = np.full(nl, np.nan)
    refQ = np.full((nl, 4), np.nan)
    refNB = np.full(nl, np.nan)
    refF = np.full(nl, np.nan)
    okr = rep >= 0
    refN[okr] = Nv[cand[rep[okr], 0]]
    refT[okr] = thr[rep[okr]]
    refQ[okr] = q4[rep[okr]]
    refNB[okr] = nbur[rep[okr]]
    refF[okr] = chance[rep[okr]] / nbur[rep[okr]]
    levels = pd.DataFrame({
        "Level": np.arange(1, nl + 1), "PeakN": Nv[lvl_peak[:, 0]],
        "PeakThreshold": 10.0 ** (centers[lvl_peak[:, 1]] + o.log_bin / 2),
        "PeakZ": Zs[lvl_peak[:, 0], lvl_peak[:, 1]], "Prominence": lvl_prom,
        "RefN": refN, "RefThreshold": refT, "RefNBursts": refNB, "ChanceShare": refF,
        "Contiguity": refQ[:, 0], "NoQuietInside": refQ[:, 1], "QuietGaps": refQ[:, 2],
        "Coverage": refQ[:, 3], "Main": np.arange(nl) == main_L})
    info["Levels"] = levels[~levels["RefN"].isna()].reset_index(drop=True)
    if (~keep_sc).any():
        r_ = np.flatnonzero(~keep_sc)
        extra = pd.DataFrame({"N": Nv[cand[sc[r_], 0]], "Threshold": thr[sc[r_]],
                              "Score": cs[sc[r_]], "Z": cz_[sc[r_]], "NBursts": nb_sc[r_],
                              "MedianUnits": mu[sc[r_]], "Level": cand[sc[r_], 2],
                              "Reason": "no grouping"})
        info["RejectedScales"] = _concat_rej(info["RejectedScales"], extra)
    sc, keep = sc[keep_sc], keep_sc
    sb = [b for b, kk in zip(sb, keep) if kk]
    pks = [p for p, kk in zip(pks, keep) if kk]
    nb_sc = nb_sc[keep]
    scales = pd.DataFrame({
        "N": Nv[cand[sc, 0]], "Threshold": thr[sc], "Gain": cg[sc], "Score": cs[sc],
        "Z": cz_[sc], "NBursts": nb_sc, "MedianUnits": mu[sc], "RecruitedShare": mx[sc],
        "Contiguity": q4[sc, 0], "Level": cand[sc, 2], "Inside": inside_main[keep],
        "Contains": contains_main[keep], "GapZ": gap_z[keep]})
    raw = []
    for c in range(sc.size):
        i0, i1 = _isin(t, Nv[cand[sc[c], 0]], thr[sc[c]], np.nan)
        A = Braw[sc[c]]
        r0, r1 = t[i0], t[i1]
        ok_r = (_overlap_count(np.vstack([r0, r1]), A) > 0) if i0.size else np.zeros(0, bool)
        raw.append(np.vstack([r0[ok_r], r1[ok_r]]))
    raw0, sb_of, superbursts = _split_bursts(raw[0], t, iu, prev, n_units_kept, rr, cc, duration,
                                             minq, o.split_level, min_units, o.min_z)
    raw[0] = raw0
    scales.loc[0, "NBursts"] = raw0.shape[1]
    info["Scales"] = scales
    info["ScaleBursts"] = raw
    info["ScalePeaks"] = pks
    info["Superbursts"] = superbursts
    bursts["T_start"], bursts["T_end"], bursts["Superburst"] = raw0[0], raw0[1], sb_of
    sh = burst_shape(spike_times, bursts["T_start"], bursts["T_end"], duration, level=o.shape_level)
    for key, col in (("T_peak", "Peak"), ("Onset", "Onset"), ("Offset", "Offset"),
                     ("Duration", "Duration"), ("Rise", "Rise"), ("Fall", "Fall"),
                     ("FWHM", "FWHM"), ("PeakRate", "PeakRate")):
        bursts[key] = sh[col].to_numpy()
    nb_ = bursts["T_start"].size
    nun, nsp = np.full(nb_, np.nan), np.full(nb_, np.nan)
    for kb in np.flatnonzero(np.isfinite(bursts["Onset"]) & np.isfinite(bursts["Offset"])):
        j0 = np.searchsorted(t, bursts["Onset"][kb], side="left")
        j1 = np.searchsorted(t, bursts["Offset"][kb], side="right")
        nun[kb] = np.unique(su[j0:j1]).size
        nsp[kb] = j1 - j0
    bursts["NUnits"], bursts["NSpikes"] = nun, nsp
    bursts["best_N"] = float(Nv[cand[sc[0], 0]])
    bursts["best_ISI_N"] = float(thr[sc[0]])
    return bursts, info


def _concat_rej(a: pd.DataFrame, b: pd.DataFrame) -> pd.DataFrame:
    if a.empty:
        return b.reset_index(drop=True)
    return pd.concat([a, b], ignore_index=True)
