"""Burst-event E/I metrics (MATLAB ``burstEIMetrics``, ``burstUnitTiming``, ``burstRhythm``,
``computeCellTypeBurstEI`` and ``cellTypeBurstFeatureNames``).

All functions take spike times in seconds and integer unit indices ``0..U-1`` (MATLAB:
``1..U``) with ``labels`` of length ``U`` (1 = excitatory, 2 = inhibitory, NaN = left out of
both populations). Bursts are dicts with ``Onset``, ``Offset``, ``T_peak`` and optionally
``Superburst`` as returned by ``detect_network_bursts``: superburst ids are 0-based and ``-1``
marks a burst outside any superburst (MATLAB: 1-based, 0 = none). Times of bursts are those of
their onset and offset, not of the first and last spike of a run, so the labels play no part in
finding or timing them.

The rate-matched null (random "I" sets with as many units per firing-rate stratum as the I
population has) draws from ``numpy.random.Generator``; MATLAB's random streams cannot be
reproduced, so null columns agree with MATLAB only in distribution.
"""

from __future__ import annotations

import copy
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field
from scipy.ndimage import convolve1d
from scipy.signal import find_peaks

from ..features._bursts_detect import colon, mround

EPS = float(np.finfo(float).eps)

# burstEIMetrics: metric names in output order
BURST_EI_METRICS = (
    "IFoldIn", "EFoldIn", "IEContrastIn", "IFoldPre", "EFoldPre", "IEContrastPre",
    "IFoldPost", "EFoldPost", "IEContrastPost", "ILeadTime", "IEMaxTime", "IEMinTime",
    "ITerminal", "ITerminalVsIn", "IAfterPeak", "IAfterPeakTime", "EAfterPeak", "IAfterRel",
    "EAfterRel", "AntiPhase")
# burstUnitTiming: per-unit measures
UNIT_TIMING_MEASURES = ("Latency", "Participation", "PreRatio", "InRatio", "PostRatio")
TIMING_COLUMNS = ("Unit", "NSpikes", "Rate") + UNIT_TIMING_MEASURES
METRIC_COLUMNS = ("Metric", "Value", "NullMedian", "NullLow", "NullHigh", "PLower", "PUpper")
ALIGNMENTS = ("Onset", "Peak", "Offset")


# --------------------------------------------------------------------------------------------
# parameters and results
# --------------------------------------------------------------------------------------------

class BurstEIParams(BaseModel):
    """Options of ``burst_ei_metrics`` (MATLAB ``burstEIMetrics`` options, MATLAB defaults)."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    pre_window: float = 0.3
    post_window: float = 0.3
    margin: float = 0.5
    bin_size: float = Field(default=0.01, gt=0)
    window: tuple[float, float] = (-1.5, 1.5)
    smooth_bins: int = Field(default=3, ge=1)
    lead_window: tuple[float, float] = (-0.5, 0.05)
    min_window: tuple[float, float] = (-0.2, 0.3)
    terminal_window: tuple[float, float] = (-0.05, 0.2)
    after_window: tuple[float, float] = (0.02, 0.3)
    min_between: float = 10.0
    n_null: int = Field(default=200, ge=0)
    null_strata: int = Field(default=5, ge=1)
    min_units: int = 3
    min_bursts: int = 5
    min_inner_bursts: int = 5


class UnitTimingParams(BaseModel):
    """Options of ``burst_unit_timing`` (MATLAB ``burstUnitTiming``)."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    pre_window: float = 0.3
    post_window: float = 0.3


class RhythmParams(BaseModel):
    """Options of ``burst_rhythm`` (MATLAB ``burstRhythm`` options, MATLAB defaults)."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    bin_size: float = Field(default=0.002, gt=0)
    smooth_sigma: float = Field(default=0.025, gt=0)
    locked_window: tuple[float, float] = (-0.1, 0.3)
    freq_lags: tuple[float, float] = (0.025, 0.2)
    min_bursts: int = 10
    min_units: int = 3
    shared_window: float = Field(default=0.25, gt=0)
    n_splits: int = Field(default=5, ge=1)
    n_shift: int = Field(default=20, ge=1)
    band: tuple[float, float] = (5.0, 60.0)
    nfft: int = Field(default=1000, ge=2)


@dataclass
class BurstEIResult:
    """Result of :func:`burst_ei_metrics` (MATLAB struct ``R``).

    ``metrics``: one row per metric (Metric, Value, NullMedian, NullLow, NullHigh, PLower,
    PUpper); ``rates``: per population (index I, E) mean rate in Hz per unit of the In, Pre,
    Post and Between epochs; ``traces``: per alignment (Onset, Peak, Offset) Time, I, E, IE,
    IENullLow, IENullHigh; ``units``: per unit Unit (0-based), Label, Rate, In, Pre, Post,
    Between. ``rates``, ``traces`` and ``units`` are empty if ``valid`` is False.
    """

    valid: bool
    metrics: pd.DataFrame
    rates: pd.DataFrame
    traces: dict[str, dict[str, np.ndarray]]
    n_bursts: int
    n_i: int
    n_e: int
    n_inner_bursts: int = 0
    units: pd.DataFrame = field(default_factory=pd.DataFrame)


@dataclass
class BurstRhythmResult:
    """Result of :func:`burst_rhythm`.

    ``locked``: per group Group, NUnits, NBursts, SplitR, Reliability, P, Freq; ``shared``:
    per pair Pair, NBursts, PeakFreq, PeakExcess, P, Lag, Coh5_15, Coh15_30, Coh30_60;
    ``traces``: per group Time, Mean, Fast; ``spectra``: ``Freq`` and per pair the
    shift-corrected coherency.
    """

    locked: pd.DataFrame
    shared: pd.DataFrame
    traces: dict[str, dict[str, np.ndarray]]
    spectra: dict[str, np.ndarray]


# --------------------------------------------------------------------------------------------
# small MATLAB-compatible helpers
# --------------------------------------------------------------------------------------------

def movmean(x: np.ndarray, w: int, omitnan: bool = False) -> np.ndarray:
    """MATLAB ``movmean(x, w)`` over the last axis: centred window that shrinks at the ends.

    An even window takes ``w / 2`` points before and ``w / 2 - 1`` after the current one.
    ``omitnan`` averages the non-NaN values of each window (NaN if there are none).
    """
    x = np.asarray(x, dtype=float)
    before = w // 2 if w % 2 == 0 else (w - 1) // 2
    after = w // 2 - 1 if w % 2 == 0 else (w - 1) // 2
    n = x.shape[-1]
    nanm = np.isnan(x) if omitnan else np.zeros(x.shape, bool)
    xs = np.where(nanm, 0.0, x)
    s = np.zeros(x.shape)
    cnt = np.zeros(x.shape)
    for k in range(-before, after + 1):
        lo, hi = max(0, -k), min(n, n - k)  # destination range
        if hi > lo:
            s[..., lo:hi] += xs[..., lo + k:hi + k]
            cnt[..., lo:hi] += ~nanm[..., lo + k:hi + k]
    with np.errstate(invalid="ignore", divide="ignore"):
        return s / cnt


def _dv(a, b):
    """``a ./ b``, NaN where b is not positive or not finite (undefined fold)."""
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    with np.errstate(all="ignore"):
        r = a / b
    bad = ~(b > 0) | ~np.isfinite(b)
    r = np.where(bad, np.nan, r)
    return r[()] if r.ndim == 0 else r


def _nanpercentile_cols(x: np.ndarray, q: float) -> np.ndarray:
    """MATLAB ``prctile(x, q, 1)``: Hazen percentile per column, NaN ignored."""
    out = np.full(x.shape[1], np.nan)
    for j in range(x.shape[1]):
        c = x[:, j]
        c = c[~np.isnan(c)]
        if c.size:
            out[j] = np.percentile(c, q, method="hazen")
    return out


def _nanmedian_cols(x: np.ndarray) -> np.ndarray:
    """MATLAB ``median(x, 1, 'omitnan')``."""
    out = np.full(x.shape[1], np.nan)
    for j in range(x.shape[1]):
        c = x[:, j]
        c = c[~np.isnan(c)]
        if c.size:
            out[j] = np.median(c)
    return out


def _nanmean_rows(x: np.ndarray) -> np.ndarray:
    """MATLAB ``mean(x, 1, 'omitnan')`` of a matrix (NaN for an all-NaN column)."""
    ok = ~np.isnan(x)
    n = ok.sum(axis=0)
    s = np.where(ok, x, 0.0).sum(axis=0)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(n > 0, s / n, np.nan)


def _as_rng(rng) -> np.random.Generator:
    """Generator from a seed, an existing generator (used as is) or None (seed 1, as MATLAB)."""
    if isinstance(rng, np.random.Generator):
        return rng
    return np.random.default_rng(1 if rng is None else rng)


def _grid_mask(iv0: np.ndarray, iv1: np.ndarray, dt: float, ng: int) -> np.ndarray:
    """Bool grid (``ng`` bins of ``dt``) covering the union of the intervals ``[iv0, iv1]``."""
    a = np.maximum(np.floor(iv0 / dt), 0).astype(np.int64)
    b = np.minimum(np.floor(iv1 / dt), ng).astype(np.int64)
    v = b > a
    d = np.bincount(a[v], minlength=ng + 1) - np.bincount(b[v], minlength=ng + 1)
    return np.cumsum(d[:ng]) > 0


def _unit_counts(su: np.ndarray, sel: np.ndarray, n_units: int) -> np.ndarray:
    return np.bincount(su[sel], minlength=n_units).astype(float)


def _burst_arrays(bursts: Mapping, key: str) -> np.ndarray:
    return np.asarray(bursts[key] if key in bursts else [], dtype=float).ravel()


def _aligned_rates(st: np.ndarray, su: np.ndarray, t0: np.ndarray, edges: np.ndarray,
                   n_units: int) -> np.ndarray:
    """[unit, bin] mean rate (Hz) of each unit around the times ``t0`` (``alignedRates``)."""
    order = np.argsort(st, kind="stable")
    ss, uu = st[order], su[order]
    nb = edges.size - 1
    binw = edges[1] - edges[0]
    counts = np.zeros(n_units * nb)
    for t in t0:
        i0 = np.searchsorted(ss, t + edges[0], side="left")
        i1 = np.searchsorted(ss, t + edges[-1], side="left")  # exclusive: spikes < t + edge end
        if i1 <= i0:
            continue
        b = np.clip(np.floor((ss[i0:i1] - t - edges[0]) / binw), 0, nb - 1).astype(np.int64)
        counts += np.bincount(uu[i0:i1] * nb + b, minlength=n_units * nb)
    return counts.reshape(n_units, nb) / (t0.size * binw)


# --------------------------------------------------------------------------------------------
# rate-matched null sets
# --------------------------------------------------------------------------------------------

def _rate_strata(rate_labelled: np.ndarray, n_strata: int) -> np.ndarray:
    """0-based firing-rate stratum of each labelled unit (quantile edges, ties merged).

    MATLAB: ``discretize(rate, unique([-inf, q(2:end-1), inf]))`` with ``q`` the Hazen
    percentiles ``prctile(rate, linspace(0, 100, n_strata + 1))``.
    """
    q = np.percentile(rate_labelled, np.linspace(0, 100, n_strata + 1), method="hazen")
    edges = np.unique(np.concatenate([[-np.inf], q[1:-1], [np.inf]]))
    return np.searchsorted(edges, rate_labelled, side="right") - 1


def _null_sets(rng: np.random.Generator, labelled: np.ndarray, stratum: np.ndarray,
               is_i: np.ndarray, n_units: int, n_null: int) -> list[np.ndarray]:
    """Random "I" sets with as many units in each stratum as the I population has there."""
    sets = []
    strata = np.unique(stratum)
    for _ in range(n_null):
        s_i = np.zeros(n_units, bool)
        for s in strata:
            pool = labelled[stratum == s]
            n_s = int(is_i[pool].sum())
            if n_s > 0:
                s_i[pool[rng.permutation(pool.size)[:min(n_s, pool.size)]]] = True
        sets.append(s_i)
    return sets


# --------------------------------------------------------------------------------------------
# burstEIMetrics
# --------------------------------------------------------------------------------------------

def _after_peak(x: np.ndarray, zero: int, after: np.ndarray, time: np.ndarray):
    """Largest rise of ``x`` within the after-window above its running minimum since the peak."""
    nz = np.flatnonzero(after)
    if nz.size == 0 or nz[-1] < zero:
        return 0.0, np.nan
    k = np.arange(zero, nz[-1] + 1)
    rise = x[k] - np.minimum.accumulate(x[k])
    rise[~after[k]] = -np.inf
    j = int(np.argmax(rise))
    h, t = rise[j], time[k[j]]
    if h <= 0:
        return 0.0, np.nan
    return float(h), float(t)


def _metrics_of(is_i, is_e, rates, tr, gap_c, ins_c, P):
    """All metrics of one I / E split; ``ie``: smoothed I/E trace per alignment."""
    r_i = rates[is_i].mean(axis=0)
    r_e = rates[is_e].mean(axis=0)  # In, Pre, Post, Between
    f_i = _dv(r_i[:3], r_i[3])
    f_e = _dv(r_e[:3], r_e[3])  # NaN without a Between rate
    i_tr, e_tr, ie = {}, {}, {}
    for f in ALIGNMENTS:
        i_tr[f] = movmean(tr[f][is_i].mean(axis=0), P["sm"])
        e_tr[f] = movmean(tr[f][is_e].mean(axis=0), P["sm"])
        ie[f] = _dv(i_tr[f], e_tr[f])  # NaN without E activity
    t = P["time"]
    k = int(np.argmax(np.where(P["lead"], i_tr["Onset"], -1.0)))
    lead = t[k]
    x = np.where(P["lead"], ie["Onset"], np.nan)
    iemax = np.nan if np.all(np.isnan(x)) else t[int(np.nanargmax(x))]
    x = np.where(P["minw"], ie["Peak"], np.nan)
    iemin = np.nan if np.all(np.isnan(x)) else t[int(np.nanargmin(x))]
    term = np.max(i_tr["Offset"][P["term"]])
    ia, ta = _after_peak(i_tr["Peak"], P["zero"], P["after"], t)
    ea, _ = _after_peak(e_tr["Peak"], P["zero"], P["after"], t)
    anti = np.nan
    if gap_c is not None:
        anti = _dv(_dv(gap_c[is_i].mean(), ins_c[is_i].mean()),
                   _dv(gap_c[is_e].mean(), ins_c[is_e].mean()))
    v = np.array([
        f_i[0], f_e[0], _dv(f_i[0], f_e[0]), f_i[1], f_e[1], _dv(f_i[1], f_e[1]),
        f_i[2], f_e[2], _dv(f_i[2], f_e[2]), lead, iemax, iemin,
        _dv(term, r_i[3]), _dv(term, r_i[0]), _dv(ia, r_i[3]), ta, _dv(ea, r_e[3]),
        _dv(ia, np.max(i_tr["Peak"]) - np.min(i_tr["Peak"])),
        _dv(ea, np.max(e_tr["Peak"]) - np.min(e_tr["Peak"])), anti], dtype=float)
    return v, ie


def _empty_metrics() -> pd.DataFrame:
    n = len(BURST_EI_METRICS)
    return pd.DataFrame({"Metric": list(BURST_EI_METRICS),
                         **{c: np.full(n, np.nan) for c in METRIC_COLUMNS[1:]}})


def burst_ei_metrics(spike_times, spike_units, labels, bursts: Mapping, duration: float,
                     params: BurstEIParams | None = None, rng=None) -> BurstEIResult:
    """E / I population activity around network bursts, against a rate-matched null.

    Port of MATLAB ``burstEIMetrics``. Every unit's firing is summarised once (epoch rates from
    each burst's own onset and offset: In, Pre, Post and Between; burst-aligned mean rates at
    onset, peak and offset), so any population, and every null draw, is an average over units.
    Folds are relative to the population's own Between rate and NaN when the interburst
    reference is shorter than ``min_between``; I / E ratios are taken after averaging.

    Null: ``n_null`` random "I" sets with the same number of units in each firing-rate stratum
    (``null_strata`` quantiles of the labelled units' rates) drawn from all labelled units; the
    other labelled units are E. ``rng``: Generator or integer seed (default seed 1). Too few
    bursts or units give ``valid=False`` and NaN metrics.

    Parameters
    ----------
    spike_times, spike_units
        Spike times (s) and unit indices ``0..U-1``; others are dropped.
    labels
        ``[U]``: 1 = excitatory, 2 = inhibitory, NaN = left out of both populations.
    bursts
        ``Onset``, ``Offset``, ``T_peak`` and optionally ``Superburst`` (0-based, -1 = none).
    duration
        Recording duration (s).
    """
    p = params or BurstEIParams()
    st_all = np.asarray(spike_times, dtype=float).ravel()
    su_all = np.asarray(spike_units).ravel().astype(np.int64)
    labels = np.asarray(labels, dtype=float).ravel()
    n_units = labels.size
    is_i, is_e = labels == 2, labels == 1
    lab = is_i | is_e
    on, off, pk = (_burst_arrays(bursts, k) for k in ("Onset", "Offset", "T_peak"))
    ok = np.isfinite(on) & np.isfinite(off) & np.isfinite(pk) & (off >= on)
    sb = np.full(on.size, -1, dtype=np.int64)
    if "Superburst" in bursts and np.size(bursts["Superburst"]):
        sb = np.asarray(bursts["Superburst"]).ravel().astype(np.int64)
    on, off, pk, sb = on[ok], off[ok], pk[ok], sb[ok]
    empty = BurstEIResult(False, _empty_metrics(), pd.DataFrame(), {}, int(ok.sum()),
                          int(is_i.sum()), int(is_e.sum()))
    if on.size < p.min_bursts or is_i.sum() < p.min_units or is_e.sum() < p.min_units:
        return empty
    rng = _as_rng(rng)
    keep = (su_all >= 0) & (su_all < n_units) & (st_all >= 0) & (st_all < duration)
    st, su = st_all[keep], su_all[keep]

    # -- per-unit epoch rates on a 1 ms grid ------------------------------------------------
    dt = 1e-3
    ng = int(np.ceil(duration / dt))
    in_m = _grid_mask(on, off, dt, ng)
    pre_m = _grid_mask(on - p.pre_window, on, dt, ng) & ~in_m
    post_m = _grid_mask(off, off + p.post_window, dt, ng) & ~in_m & ~pre_m
    bet_m = ~_grid_mask(on - p.margin, off + p.margin, dt, ng)
    gi = np.minimum(np.floor(st / dt).astype(np.int64), ng - 1)
    rates = np.zeros((n_units, 4))
    for e, m in enumerate((in_m, pre_m, post_m, bet_m)):
        rates[:, e] = _unit_counts(su, m[gi], n_units) / max(m.sum() * dt, EPS)
    if bet_m.sum() * dt < p.min_between:
        rates[:, 3] = np.nan  # too little interburst time
    rate_all = np.bincount(su, minlength=n_units) / duration

    # -- per-unit aligned mean traces -------------------------------------------------------
    edges = colon(p.window[0], p.bin_size, p.window[1])
    time = edges[:-1] + p.bin_size / 2
    tr = {"Onset": _aligned_rates(st, su, on, edges, n_units),
          "Peak": _aligned_rates(st, su, pk, edges, n_units),
          "Offset": _aligned_rates(st, su, off, edges, n_units)}

    # -- superbursts: gaps between consecutive bursts of one superburst ---------------------
    inner = np.concatenate([[False], (sb[1:] >= 0) & (sb[1:] == sb[:-1])])
    gap_c = ins_c = None
    if inner.sum() >= p.min_inner_bursts:
        k = np.flatnonzero(inner)
        g0, g1 = off[k - 1], on[k]
        wide = g1 > g0
        g_m = _grid_mask(g0[wide], g1[wide], dt, ng)
        i_m = _grid_mask(on[k], off[k], dt, ng)
        gap_c = _unit_counts(su, g_m[gi], n_units) / max(g_m.sum() * dt, EPS)
        ins_c = _unit_counts(su, i_m[gi], n_units) / max(i_m.sum() * dt, EPS)

    after = (time >= p.after_window[0]) & (time <= p.after_window[1])
    P = {"time": time, "sm": p.smooth_bins,
         "lead": (time >= p.lead_window[0]) & (time <= p.lead_window[1]),
         "minw": (time >= p.min_window[0]) & (time <= p.min_window[1]),
         "term": (time >= p.terminal_window[0]) & (time <= p.terminal_window[1]),
         "after": after, "zero": int(np.argmax(time >= 0))}
    val, trv = _metrics_of(is_i, is_e, rates, tr, gap_c, ins_c, P)

    # -- rate-matched null ------------------------------------------------------------------
    li = np.flatnonzero(lab)
    stratum = _rate_strata(rate_all[li], p.null_strata)
    nullv = np.full((p.n_null, len(BURST_EI_METRICS)), np.nan)
    nullie = {f: np.full((p.n_null, time.size), np.nan) for f in ALIGNMENTS}
    for r, s_i in enumerate(_null_sets(rng, li, stratum, is_i, n_units, p.n_null)):
        nullv[r], tn = _metrics_of(s_i, lab & ~s_i, rates, tr, gap_c, ins_c, P)
        for f in ALIGNMENTS:
            nullie[f][r] = tn[f]

    # -- output -----------------------------------------------------------------------------
    with np.errstate(invalid="ignore"):
        pl = np.mean(nullv <= val, axis=0) if p.n_null else np.full(val.size, np.nan)
        pu = np.mean(nullv >= val, axis=0) if p.n_null else np.full(val.size, np.nan)
    pl[np.isnan(val)] = np.nan
    pu[np.isnan(val)] = np.nan
    metrics = pd.DataFrame({
        "Metric": list(BURST_EI_METRICS), "Value": val, "NullMedian": _nanmedian_cols(nullv),
        "NullLow": _nanpercentile_cols(nullv, 2.5), "NullHigh": _nanpercentile_cols(nullv, 97.5),
        "PLower": pl, "PUpper": pu})
    pop = lambda sel: rates[sel].mean(axis=0)  # noqa: E731
    rate_table = pd.DataFrame([pop(is_i), pop(is_e)], index=["I", "E"],
                              columns=["In", "Pre", "Post", "Between"])
    traces = {f: {"Time": time, "I": tr[f][is_i].mean(axis=0), "E": tr[f][is_e].mean(axis=0),
                  "IE": trv[f], "IENullLow": _nanpercentile_cols(nullie[f], 2.5),
                  "IENullHigh": _nanpercentile_cols(nullie[f], 97.5)} for f in ALIGNMENTS}
    lb = labels.copy()
    lb[~lab] = np.nan
    units = pd.DataFrame({"Unit": np.arange(n_units), "Label": lb, "Rate": rate_all,
                          "In": rates[:, 0], "Pre": rates[:, 1], "Post": rates[:, 2],
                          "Between": rates[:, 3]})
    return BurstEIResult(True, metrics, rate_table, traces, int(ok.sum()), int(is_i.sum()),
                         int(is_e.sum()), int(inner.sum()), units)


# --------------------------------------------------------------------------------------------
# burstUnitTiming
# --------------------------------------------------------------------------------------------

def burst_unit_timing(spike_times, spike_units, bursts: Mapping, duration: float,
                      params: UnitTimingParams | None = None,
                      n_units: int | None = None) -> pd.DataFrame:
    """Each unit's firing relative to network burst onsets (MATLAB ``burstUnitTiming``).

    Per unit, over the bursts with a finite onset and offset: ``Latency`` (median over bursts
    of the first spike in ``[Onset - pre_window, Offset]`` relative to onset; bursts without
    one do not count), ``Participation`` (share of bursts with a spike in ``[Onset, Offset]``)
    and ``PreRatio`` / ``InRatio`` / ``PostRatio`` (rate before onset outside every burst, in
    the burst, after offset outside bursts and Pre windows, over the unit's mean rate). Defined
    per unit, so labels can be applied afterwards.

    Returns one row per unit ``0..n_units-1`` (default: highest unit index + 1) with columns
    Unit, NSpikes, Rate, Latency, Participation, PreRatio, InRatio, PostRatio.
    """
    p = params or UnitTimingParams()
    st_all = np.asarray(spike_times, dtype=float).ravel()
    su_all = np.asarray(spike_units).ravel().astype(np.int64)
    if n_units is None:
        n_units = int(su_all.max()) + 1 if su_all.size else 0
    on, off = _burst_arrays(bursts, "Onset"), _burst_arrays(bursts, "Offset")
    ok = np.isfinite(on) & np.isfinite(off) & (off >= on)
    on, off = on[ok], off[ok]
    nb = on.size
    keep = (su_all >= 0) & (su_all < n_units)
    st, su = st_all[keep], su_all[keep]
    nsp = np.bincount(su, minlength=n_units).astype(float)
    rate = nsp / duration
    lat = np.full(n_units, np.nan)
    part = np.full(n_units, np.nan)
    pre = np.full(n_units, np.nan)
    inr = np.full(n_units, np.nan)
    post = np.full(n_units, np.nan)
    if nb > 0:
        order = np.argsort(st, kind="stable")
        ss, uu = st[order], su[order]
        first = np.full((n_units, nb), np.nan)
        hit = np.zeros((n_units, nb), bool)
        for k in range(nb):
            i0 = np.searchsorted(ss, on[k] - p.pre_window, side="left")
            i1 = np.searchsorted(ss, off[k], side="right")  # exclusive
            if i0 >= ss.size or i1 <= i0:
                continue
            t, u = ss[i0:i1], uu[i0:i1]
            uq, ia = np.unique(u, return_index=True)  # time-sorted: first spike per unit
            first[uq, k] = t[ia] - on[k]
            hit[np.unique(u[t >= on[k]]), k] = True
        lat = _nanmedian_cols(first.T)
        part = hit.mean(axis=1)
        dt = 1e-3
        ng = int(np.ceil(duration / dt))
        gi = np.clip(np.floor(st / dt).astype(np.int64), 0, ng - 1)
        in_m = _grid_mask(on, off, dt, ng)
        pre_m = _grid_mask(on - p.pre_window, on, dt, ng) & ~in_m
        post_m = _grid_mask(off, off + p.post_window, dt, ng) & ~in_m & ~pre_m

        def ratio(m):
            return _unit_counts(su, m[gi], n_units) / max(m.sum() * dt, EPS) / np.maximum(rate, EPS)

        pre, inr, post = ratio(pre_m), ratio(in_m), ratio(post_m)
        none = nsp == 0
        pre[none] = inr[none] = post[none] = np.nan
    return pd.DataFrame({"Unit": np.arange(n_units), "NSpikes": nsp, "Rate": rate, "Latency": lat,
                         "Participation": part, "PreRatio": pre, "InRatio": inr,
                         "PostRatio": post})


# --------------------------------------------------------------------------------------------
# burstRhythm
# --------------------------------------------------------------------------------------------

def _counts_around(t: np.ndarray, t0: np.ndarray, start: float, nbins: int, dt: float) -> np.ndarray:
    """[burst, bin] spike counts of the sorted times ``t`` in ``nbins`` bins from ``t0 + start``."""
    c = np.zeros((t0.size, nbins))
    for k in range(t0.size):
        a = t0[k] + start
        i0 = np.searchsorted(t, a, side="left")
        i1 = np.searchsorted(t, a + nbins * dt, side="left")
        if i1 <= i0:
            continue
        b = np.clip(np.floor((t[i0:i1] - a) / dt), 0, nbins - 1).astype(np.int64)
        c[k] = np.bincount(b, minlength=nbins)
    return c


def pearson(a: np.ndarray, b: np.ndarray) -> float:
    """Pearson correlation (NaN for a constant vector)."""
    a, b = a - a.mean(), b - b.mean()
    d = np.sqrt(np.sum(a * a) * np.sum(b * b))
    return float(np.sum(a * b) / d) if d > 0 else np.nan


def _peak_stat(r: np.ndarray, f: np.ndarray, band: np.ndarray) -> tuple[float, float]:
    """Strongest local maximum of the 3-point smoothed ``r`` in band, as height above its
    3-8 Hz surround (``peakStat``)."""
    r = movmean(r, 3)
    pf, best = np.nan, -np.inf
    for j in np.flatnonzero(band):
        if j == 0 or j == r.size - 1 or r[j] < r[j - 1] or r[j] < r[j + 1]:
            continue
        d = np.abs(f - f[j])
        sur = (d >= 3) & (d <= 8)
        if not sur.any():
            continue
        e = r[j] - r[sur].mean()
        if e > best:
            best, pf = e, f[j]
    return float(pf), float(max(best, 0.0))


def burst_rhythm(spike_times, spike_units, groups: Mapping[str, np.ndarray], bursts: Mapping,
                 params: RhythmParams | None = None,
                 pairs: Sequence[Sequence[str]] | None = None, rng=None) -> BurstRhythmResult:
    """Fast structure inside network bursts (MATLAB ``burstRhythm``).

    1. Locked: per group, the population rate averaged over bursts aligned at ``T_peak`` and its
       fast part (minus a Gaussian smooth); split-half reliability of the odd and even bursts
       inside ``locked_window`` with a circular-shift P, and the frequency of the highest
       autocorrelation peak of the fast part within ``freq_lags``.
    2. Shared, not locked: for bursts lasting at least ``shared_window``, the cross-spectrum of
       the counts of two disjoint unit sets minus a shift predictor (set A of burst k with set
       B of burst k + j), normalised to coherency; the peak in ``band`` as height above its
       surround, with P among the shifted pairings and the lag of the second set (> 0 = lags).

    ``groups``: name -> bool mask over units. ``pairs``: sequence of ``(group_a, group_b)`` or
    ``(group,)`` (random halves, ``n_splits`` draws); default one halves entry per group.
    ``rng``: Generator or seed (default 1), used by the halves only.
    """
    p = params or RhythmParams()
    rng = _as_rng(rng)
    dt = p.bin_size
    sg = p.smooth_sigma / dt
    h = int(np.ceil(4 * sg))
    g = np.exp(-0.5 * (np.arange(-h, h + 1) / sg) ** 2)
    g /= g.sum()
    groups = {k: np.asarray(v, bool).ravel() for k, v in groups.items()}
    n_units = len(next(iter(groups.values()))) if groups else 0
    st_all = np.asarray(spike_times, dtype=float).ravel()
    su_all = np.asarray(spike_units).ravel().astype(np.int64)
    keep = (su_all >= 0) & (su_all < n_units)
    order = np.argsort(st_all[keep], kind="stable")
    ss, uu = st_all[keep][order], su_all[keep][order]

    def smooth_of(x):
        return convolve1d(np.asarray(x, dtype=float), g, axis=0, mode="constant")

    # -- 1. locked --------------------------------------------------------------------------
    pk = _burst_arrays(bursts, "T_peak")
    pk = pk[np.isfinite(pk)]
    w_half = int(mround(max(abs(p.locked_window[0]), abs(p.locked_window[1])) / dt)
                 + mround(4 * sg))
    tw = np.arange(-w_half, w_half + 1) * dt
    win = (tw >= p.locked_window[0]) & (tw <= p.locked_window[1])
    n_win = 2 * w_half + 1
    ones_sm = smooth_of(np.ones(n_win))

    def fast(x):
        return x - smooth_of(x) / ones_sm

    rows, traces = [], {}
    for name, sel in groups.items():
        n_sel = int(sel.sum())
        if n_sel < p.min_units or pk.size < p.min_bursts:
            rows.append((name, n_sel, pk.size) + (np.nan,) * 4)
            continue
        c = _counts_around(ss[sel[uu]], pk, -w_half * dt, n_win, dt) / n_sel / dt
        a1 = fast(c[0::2].mean(axis=0))[win]
        a2 = fast(c[1::2].mean(axis=0))[win]
        af = fast(c.mean(axis=0))
        r = pearson(a1, a2)
        nw = a1.size
        lo = float(mround(0.02 / dt))
        sh = np.unique(mround(np.linspace(lo, max(float(mround(nw / 2)), lo), 100))).astype(int)
        rn = np.array([pearson(a1, np.roll(a2, k)) for k in sh])
        x = af[win] - af[win].mean()
        den = float(np.sum(x * x))
        ac = np.correlate(x, x, mode="full")[x.size:] / den if den > 0 else np.zeros(x.size - 1)
        lag = np.arange(1, ac.size + 1) * dt
        okl = (lag >= p.freq_lags[0]) & (lag <= p.freq_lags[1])
        fq = np.nan
        if okl.sum() >= 3:
            pl, _ = find_peaks(ac[okl])
            if pl.size:
                j = int(np.argmax(ac[okl][pl]))
                fq = 1.0 / lag[okl][pl[j]]
        # MATLAB: P = 0 for an undefined r (NaN >= NaN is false); here undefined stays NaN
        p_val = float(np.mean(rn >= r)) if np.isfinite(r) else np.nan
        rows.append((name, n_sel, pk.size, r, 2 * r / (1 + r), p_val, fq))
        traces[name] = {"Time": tw, "Mean": c.mean(axis=0), "Fast": af}
    locked = pd.DataFrame(rows, columns=["Group", "NUnits", "NBursts", "SplitR", "Reliability",
                                         "P", "Freq"])

    # -- 2. shared, not locked ----------------------------------------------------------------
    n = int(mround(p.shared_window / dt))
    nf = p.nfft
    f = np.arange(nf // 2 + 1) / (nf * dt)
    band = (f >= p.band[0]) & (f <= p.band[1])
    on, off = _burst_arrays(bursts, "Onset"), _burst_arrays(bursts, "Offset")
    on = on[np.isfinite(on) & np.isfinite(off) & (off - on >= p.shared_window)]
    nb = on.size
    ns = min(p.n_shift, nb - 1)
    ec = smooth_of(np.ones(n))
    hw = 0.5 - 0.5 * np.cos(2 * np.pi * np.arange(n) / (n - 1))

    def spec(x):  # x: [n, burst]
        return np.fft.fft((x - convolve1d(x, g, axis=0, mode="constant") / ec[:, None])
                          * hw[:, None], nf, axis=0)

    if pairs is None:
        pairs = [(k,) for k in groups]
    rows, spectra = [], {"Freq": f}
    for pr in pairs:
        pr = tuple(pr)
        name = f"{pr[0]} halves" if len(pr) == 1 else "-".join(pr)
        need = p.min_units * (2 if len(pr) == 1 else 1)
        if nb < p.min_bursts or ns < 2 or any(groups[q].sum() < need for q in pr):
            rows.append((name, nb) + (np.nan,) * 7)
            continue
        if len(pr) == 1:
            idx = np.flatnonzero(groups[pr[0]])
            splits = []
            for _ in range(p.n_splits):
                hm = np.zeros(n_units, bool)
                hm[idx[rng.permutation(idx.size)[:idx.size // 2]]] = True
                splits.append((hm, groups[pr[0]] & ~hm))
        else:
            splits = [(groups[pr[0]], groups[pr[1]])]
        c_real = np.zeros(f.size, dtype=complex)
        c_sh = np.zeros((f.size, ns), dtype=complex)
        for ma, mb in splits:
            fa = spec(_counts_around(ss[ma[uu]], on, 0.0, n, dt).T)[:f.size]
            fb = spec(_counts_around(ss[mb[uu]], on, 0.0, n, dt).T)[:f.size]
            nrm = np.sqrt(np.mean(np.abs(fa) ** 2, axis=1) * np.mean(np.abs(fb) ** 2, axis=1))
            nrm[nrm == 0] = np.inf
            c_real += np.mean(fa * np.conj(fb), axis=1) / nrm / len(splits)
            for j in range(1, ns + 1):
                c_sh[:, j - 1] += (np.mean(fa * np.conj(fb[:, np.roll(np.arange(nb), j)]), axis=1)
                                   / nrm / len(splits))
        d = c_real - c_sh.mean(axis=1)
        pf, pe = _peak_stat(d.real, f, band)
        pn = np.array([_peak_stat((c_sh[:, j] - np.delete(c_sh, j, axis=1).mean(axis=1)).real,
                                  f, band)[1] for j in range(ns)])
        lagv = np.nan
        if np.isfinite(pf):
            lagv = float(np.angle(d[f == pf][0]) / (2 * np.pi * pf))

        def band_mean(a, b):
            return float(np.mean(d.real[(f >= a) & (f <= b)]))

        rows.append((name, nb, pf, pe, float(np.mean(pn >= pe)), lagv, band_mean(5, 15),
                     band_mean(15, 30), band_mean(30, 60)))
        spectra[name] = d
    shared = pd.DataFrame(rows, columns=["Pair", "NBursts", "PeakFreq", "PeakExcess", "P", "Lag",
                                         "Coh5_15", "Coh15_30", "Coh30_60"])
    return BurstRhythmResult(locked, shared, traces, spectra)


# --------------------------------------------------------------------------------------------
# computeCellTypeBurstEI
# --------------------------------------------------------------------------------------------

def cell_type_burst_feature_names() -> tuple[list[str], list[str], list[str]]:
    """Column names written by :func:`compute_cell_type_burst_ei` (``cellTypeBurstFeatureNames``).

    Returns ``(network_names, unit_names, metric_names)``: ``BurstEI_<metric>[_Excess]`` and
    ``BurstUnit<x>_E / _I / _IminusE / _IminusE_Excess`` (x = the unit timing measures);
    ``BurstUnit<x>``; and the ``burst_ei_metrics`` metric names.
    """
    metrics = list(BURST_EI_METRICS)
    ei = [c for m in metrics for c in (f"BurstEI_{m}", f"BurstEI_{m}_Excess")]
    bu = [f"BurstUnit{x}{s}" for x in UNIT_TIMING_MEASURES
          for s in ("_E", "_I", "_IminusE", "_IminusE_Excess")]
    return ei + bu, [f"BurstUnit{x}" for x in UNIT_TIMING_MEASURES], metrics


def timing_null_differences(timing: pd.DataFrame, labels, n_null: int, n_strata: int,
                            rng: np.random.Generator) -> np.ndarray:
    """I minus E mean of each timing measure for random "I" sets matched in firing rate.

    ``[n_null, measure]``; the null of the ``_IminusE_Excess`` columns of
    :func:`compute_cell_type_burst_ei`.
    """
    labels = np.asarray(labels, dtype=float).ravel()
    n_units = labels.size
    is_i, is_e = labels == 2, labels == 1
    lab = is_i | is_e
    li = np.flatnonzero(lab)
    x = timing[list(UNIT_TIMING_MEASURES)].to_numpy(float)
    out = np.full((n_null, x.shape[1]), np.nan)
    if li.size == 0:
        return out
    stratum = _rate_strata(timing["Rate"].to_numpy(float)[li], n_strata)
    for r, s_i in enumerate(_null_sets(rng, li, stratum, is_i, n_units, n_null)):
        out[r] = _nanmean_rows(x[s_i]) - _nanmean_rows(x[lab & ~s_i])
    return out


def compute_cell_type_burst_ei(spike_times, spike_units, labels, bursts: Mapping, duration: float,
                               params: BurstEIParams | None = None, seed=1
                               ) -> tuple[pd.DataFrame, pd.DataFrame]:
    """E / I burst features of one recording, against a rate-matched null.

    Port of MATLAB ``computeCellTypeBurstEI``. Returns ``(network_table, unit_table)``:
    ``network_table`` has one row with ``BurstEI_<m>`` (every ``burst_ei_metrics`` metric) and
    ``_Excess`` (value minus the null median), and per timing measure x the E and I means, their
    difference and its excess over the same rate-matched random I sets. ``unit_table`` has one
    row per unit (label-free ``BurstUnit<x>`` columns). The ``_Excess`` columns are what the
    labels add beyond firing rate. Too few bursts or units of either type give NaN network
    features.

    Only ``min_units``, ``min_bursts``, ``n_null`` and ``null_strata`` of ``params`` are used by
    MATLAB; the others are passed on to ``burst_ei_metrics`` here. ``seed``: integer or
    Generator; both nulls start from the same stream, so they use the same random I sets.
    """
    p = params or BurstEIParams()
    labels = np.asarray(labels, dtype=float).ravel()
    n_units = labels.size
    net_names, unit_names, metric_names = cell_type_burst_feature_names()
    net = dict.fromkeys(net_names, np.nan)
    timing = burst_unit_timing(spike_times, spike_units, bursts, duration, n_units=n_units)
    unit_table = pd.DataFrame({f"BurstUnit{x}": timing[x].to_numpy() for x in UNIT_TIMING_MEASURES})
    rng_timing = copy.deepcopy(seed) if isinstance(seed, np.random.Generator) \
        else np.random.default_rng(seed)
    res = burst_ei_metrics(spike_times, spike_units, labels, bursts, duration, p, rng=seed)
    if res.valid:
        m = res.metrics.set_index("Metric")
        for name in metric_names:
            net[f"BurstEI_{name}"] = m.at[name, "Value"]
            net[f"BurstEI_{name}_Excess"] = m.at[name, "Value"] - m.at[name, "NullMedian"]
        is_i, is_e = labels == 2, labels == 1
        null_diff = timing_null_differences(timing, labels, p.n_null, p.null_strata, rng_timing)
        x = timing[list(UNIT_TIMING_MEASURES)].to_numpy(float)
        m_e, m_i = _nanmean_rows(x[is_e]), _nanmean_rows(x[is_i])
        d = m_i - m_e
        null_med = _nanmedian_cols(null_diff)
        for k, name in enumerate(UNIT_TIMING_MEASURES):
            base = f"BurstUnit{name}"
            net[f"{base}_E"], net[f"{base}_I"] = m_e[k], m_i[k]
            net[f"{base}_IminusE"] = d[k]
            net[f"{base}_IminusE_Excess"] = d[k] - null_med[k]
    return pd.DataFrame([net], columns=net_names), unit_table
