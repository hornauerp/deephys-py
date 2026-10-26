"""Responsive units: the ground truth of the cell-type pipeline.

Port of MATLAB ``CellTypeClassifier.identifyResponsiveUnits`` (methods ``full_curve``,
``two_window``, ``metadata``, ``control_calibrated``) and ``bootstrapFiringRateResponse``.

``full_curve`` (default), per culture with at least ``min_recordings`` recordings:

1. monotonicity: Spearman rho(dose, firing rate) beyond ``monotonicity_threshold``;
2. effect size: fold change baseline -> highest dose (rates floored at ``fr_floor``);
3. confirmation: permutation test of baseline vs highest-dose spike counts.

Cultures with fewer recordings use ``two_window`` (lowest vs highest dose recording).

Counts contract: ``counts(unit_key, recording_id, bin_size_s)`` returns the spike counts of
consecutive bins ``[k*bin, (k+1)*bin)`` from the recording start (MATLAB ``histcounts`` on
``0:bin:duration``); more bins than ``floor(duration/bin)`` are truncated.

Differences from MATLAB: the bootstrap is seeded (``make_rng(seed, "responders", ...)``); the
permutations are drawn with numpy, so p-values agree statistically, not bit-wise; the
Jarque-Bera check uses the asymptotic chi-square p-value (it only matters for
``confirmation_alpha < 1e-3``); FDR counts units, MATLAB counts table rows.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Literal

import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict
from scipy import stats as sps

from ..ml.stats import fdr_correction, ranksum, tiedrank
from ..pipeline.rng import make_rng

Direction = Literal["increase", "decrease", "both"]
Method = Literal["full_curve", "two_window", "metadata", "control_calibrated"]
CountsFn = Callable[[str, str, float], Any]


class ResponseRule(BaseModel):
    """One perturbation: cultures whose ``field`` equals ``value`` respond in ``direction``."""

    model_config = ConfigDict(frozen=True)

    field: str
    value: Any
    direction: Direction


class ResponderParams(BaseModel):
    """Mirror of ``Parameters.Bootstrap`` in MATLAB (defaults identical)."""

    model_config = ConfigDict(frozen=True)

    method: Method = "full_curve"
    direction: Direction = "increase"
    # metadata
    label_field: str = ""
    responsive_value: Any = ""
    # control_calibrated
    control_filter: tuple[str, Any] | None = None
    control_quantile: float = 0.01
    calibrated_alpha: float = 0.01
    high_doses: int = 2
    target_fdr: float | None = None
    baseline_dose: float | None = None  # None: lowest finite dose of each culture
    # two_window
    pre_group_value: float | None = None
    post_group_value: float | None = None
    pre_cutout: tuple[float, float] | None = None
    post_cutout: tuple[float, float] | None = None
    min_recordings: int = 4
    bin_size: float = 20.0
    n_iter: int = 1000
    alpha: float = 1e-3
    # full_curve
    monotonicity_threshold: float = 0.75
    min_fold_change: float = 1.5
    confirmation_alpha: float = 1e-3
    confirmation_n_iter: int = 1000
    fr_floor: float = 0.01
    confirm: bool = True  # False: stage 3 skipped, stage-2 candidates are responders
    # all
    response_rules: tuple[ResponseRule, ...] = ()
    min_responsive_strength: float = 0.0
    use_fdr: bool = False
    fdr_level: float = 0.05
    unit_wise_permutation: bool = True
    network_correction: bool = True


# ---------------------------------------------------------------------------
# Bootstrap permutation test
# ---------------------------------------------------------------------------

@dataclass
class BootstrapResult:
    increase: np.ndarray  # unit indices
    decrease: np.ndarray
    unchanged: np.ndarray
    strength: np.ndarray  # |emp_diff| / null std
    p_values: np.ndarray
    network_gain: float  # NaN without correction
    n_non_normal: int
    frac_non_normal: float


def _null_distribution(full: np.ndarray, n_bins: int, n_total: int, unit_wise: bool,
                       rng: np.random.Generator) -> np.ndarray:
    """(units, n_total) mean(first n_bins of a permutation) - mean(rest)."""
    n_units = full.shape[0]
    out = np.empty((n_units, n_total))
    if unit_wise:
        for u in range(n_units):
            tile = np.broadcast_to(full[u], (n_total, 2 * n_bins)).copy()
            perm = rng.permuted(tile, axis=1)
            out[u] = perm[:, :n_bins].mean(axis=1) - perm[:, n_bins:].mean(axis=1)
    else:
        idx = rng.permuted(np.tile(np.arange(2 * n_bins), (n_total, 1)), axis=1)
        for u in range(n_units):
            v = full[u][idx]
            out[u] = v[:, :n_bins].mean(axis=1) - v[:, n_bins:].mean(axis=1)
    return out


def normal_null_test(null: np.ndarray, emp_diff: np.ndarray, alpha: float,
                     use_empirical: np.ndarray | None = None):
    """Per-unit decision of a null sample (units x draws) against ``emp_diff``.

    Normal fit (mean, unbiased std) with two-tailed bounds at ``alpha``, or empirical quantiles
    for flagged units. Returns (increase mask, decrease mask, p-values).
    """
    n_units, total = null.shape
    inc = np.zeros(n_units, bool)
    dec = np.zeros(n_units, bool)
    p = np.full(n_units, np.nan)
    if use_empirical is None:
        use_empirical = np.zeros(n_units, bool)
    for u in range(n_units):
        x = null[u]
        if np.all(x == x[0]):
            p[u] = 1.0
            continue
        e = emp_diff[u]
        if use_empirical[u]:
            s = np.sort(x)
            hi = s[min(max(1, int(np.floor((1 - alpha / 2) * total + 0.5))), total) - 1]
            lo = s[max(1, int(np.floor(alpha / 2 * total + 0.5))) - 1]
            p[u] = min(1.0, 2 * min((1 + np.sum(x >= e)) / (1 + total),
                                    (1 + np.sum(x <= e)) / (1 + total)))
        else:
            mu, sd = x.mean(), x.std(ddof=1)
            hi = mu + sd * sps.norm.isf(alpha / 2)
            lo = mu + sd * sps.norm.ppf(alpha / 2)
            p[u] = 2 * min(sps.norm.cdf(e, mu, sd), sps.norm.sf(e, mu, sd))
        if e > hi:
            inc[u] = True
        elif e < lo:
            dec[u] = True
    return inc, dec, p


def bootstrap_firing_rate_response(pre_mat, post_mat, n_iter: int = 1000, alpha: float = 1e-10,
                                   *, unit_wise_permutation: bool = False,
                                   network_correction: bool = False,
                                   rng: np.random.Generator | None = None) -> BootstrapResult:
    """Port of ``bootstrapFiringRateResponse`` (fixed iteration count, at least 500 as in MATLAB).

    pre_mat/post_mat: (units, bins) spike counts. The empirical post-pre mean difference is
    compared with a Normal fitted to the permutation null (bins permuted between windows,
    independently per unit when ``unit_wise_permutation``). ``network_correction`` divides the
    post window by the population's median fold change (half-spike pseudo-count) first.
    """
    pre = np.asarray(pre_mat, float)
    post = np.asarray(post_mat, float)
    if pre.shape != post.shape:
        raise ValueError("pre_mat and post_mat must have the same shape")
    if rng is None:
        rng = np.random.default_rng()
    n_units, n_bins = pre.shape
    full = np.concatenate([pre, post], axis=1)
    pre_mean, post_mean = pre.mean(axis=1), post.mean(axis=1)
    emp = post_mean - pre_mean
    gain = np.nan
    if network_correction:
        active = (pre_mean > 0) | (post_mean > 0)
        if active.any():
            pseudo = 0.5 / n_bins
            gain = float(np.exp(np.median(np.log((post_mean[active] + pseudo)
                                                 / (pre_mean[active] + pseudo)))))
            full[:, n_bins:] /= gain
            emp = post_mean / gain - pre_mean
    total = max(int(n_iter), 500)
    null = _null_distribution(full, n_bins, total, unit_wise_permutation, rng)

    non_normal = np.zeros(n_units, bool)
    for u in range(n_units):
        x = null[u]
        if x.size >= 4 and x.std() > 0:
            non_normal[u] = sps.jarque_bera(x).pvalue < 0.05
    n_nn = int(non_normal.sum())
    frac = n_nn / max(n_units, 1)
    use_emp = non_normal & (frac > 0.2) & (alpha < 1e-3)

    inc, dec, p = normal_null_test(null, emp, alpha, use_emp)
    sd = null.std(axis=1, ddof=1)
    sd[sd == 0] = 1.0
    strength = np.abs(emp) / sd
    idx = np.arange(n_units)
    return BootstrapResult(idx[inc], idx[dec], idx[~inc & ~dec], strength, p, gain, n_nn, frac)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def spearman_rho(x, y) -> float:
    """Spearman correlation as MATLAB ``corr(..., 'Type', 'Spearman')`` (NaN if constant)."""
    rx, _ = tiedrank(x)
    ry, _ = tiedrank(y)
    rx = rx - rx.mean()
    ry = ry - ry.mean()
    den = np.sqrt((rx**2).sum() * (ry**2).sum())
    if den == 0 or not np.isfinite(den):
        return np.nan
    return float((rx * ry).sum() / den)


def _fold_change(base, high, direction: str, floor: float):
    b = np.maximum(base, floor)
    h = np.maximum(high, floor)
    # np.maximum propagates NaN, as MATLAB max with NaN does not: restore it
    b = np.where(np.isnan(base), np.nan, b)
    h = np.where(np.isnan(high), np.nan, h)
    with np.errstate(invalid="ignore"):
        if direction == "increase":
            return h / b
        if direction == "decrease":
            return b / h
        return np.fmax(h / b, b / h)


def _counts_matrix(counts: CountsFn, keys, rec: str, bin_size: float, start: int, n_bins: int):
    rows = []
    for k in keys:
        c = np.asarray(counts(k, rec, bin_size), float).ravel()
        if c.size < start + n_bins:
            raise ValueError(f"counts({k!r}, {rec!r}) returned {c.size} bins, need {start + n_bins}")
        rows.append(c[start:start + n_bins])
    return np.vstack(rows) if rows else np.zeros((0, n_bins))


def _numeric_dose(s: pd.Series) -> np.ndarray:
    return pd.to_numeric(s, errors="coerce").to_numpy(float)


def _same(a, b) -> bool:
    try:
        if not isinstance(a, str) and not isinstance(b, str):
            return bool(a == b)
    except Exception:
        pass
    return str(a) == str(b)


def _empty_result(units: pd.Index) -> pd.DataFrame:
    return pd.DataFrame({
        "responsive": False, "direction": "none", "strength": 0.0, "rho": np.nan,
        "fold_change": np.nan, "p_value": np.nan, "stage": "untested", "method": "",
        "network_gain": np.nan, "counterexample": False, "rule": 0,
    }, index=units)


def _rec_table(d: pd.DataFrame):
    """Recordings of one culture in order of appearance, with their dose."""
    recs = pd.unique(d["recording_id"])
    first = d.drop_duplicates("recording_id").set_index("recording_id").loc[recs]
    return list(recs), _numeric_dose(first["dose"])


def _set(res: pd.DataFrame, units, **cols):
    for k, v in cols.items():
        res.loc[units, k] = v


# ---------------------------------------------------------------------------
# full_curve
# ---------------------------------------------------------------------------

def _full_curve(d, params, direction, counts, rng, res):
    recs, dose = _rec_table(d)
    valid = np.isfinite(dose)
    units = list(pd.unique(d["unit_key"]))
    if valid.sum() < 2 or len(np.unique(dose[valid])) < 2:
        _set(res, units, stage="no_dose_range")
        return
    vrecs = [r for r, v in zip(recs, valid) if v]
    gv = dose[valid]
    fr = (d.drop_duplicates(["unit_key", "recording_id"])
          .pivot(index="unit_key", columns="recording_id", values="firing_rate")
          .reindex(index=units, columns=vrecs).to_numpy(float))
    n_u = len(units)

    rho = np.full(n_u, np.nan)
    for i in range(n_u):
        ok = ~np.isnan(fr[i])
        if ok.all() or ok.sum() >= 4:
            rho[i] = spearman_rho(gv[ok], fr[i][ok])
    thr = params.monotonicity_threshold
    pass1 = {"increase": rho >= thr, "decrease": rho <= -thr, "both": np.abs(rho) >= thr}[direction]
    pass1 &= ~np.isnan(rho)

    b_col, m_col = int(np.argmin(gv)), int(np.argmax(gv))
    base, high = fr[:, b_col], fr[:, m_col]
    fc = _fold_change(base, high, direction, params.fr_floor)
    with np.errstate(invalid="ignore"):
        pass2 = pass1 & (fc >= params.min_fold_change) & ~np.isnan(base) & ~np.isnan(high)

    pass3 = pass2.copy()
    boot_inc = np.zeros(n_u, bool)
    boot_dec = np.zeros(n_u, bool)
    pvals = np.full(n_u, np.nan)
    gain = np.nan
    if pass2.any() and params.confirm:
        if counts is None:
            raise ValueError("full_curve confirmation needs a `counts` callable (or confirm=False)")
        b_rec, m_rec = vrecs[b_col], vrecs[m_col]
        rows = d.drop_duplicates(["unit_key", "recording_id"]).set_index(["unit_key", "recording_id"])
        tested = [i for i, u in enumerate(units) if (u, b_rec) in rows.index and (u, m_rec) in rows.index]
        pass3 = np.zeros(n_u, bool)
        if tested:
            u0 = units[tested[0]]
            n_bins = int(np.floor(min(rows.loc[(u0, b_rec), "duration_s"],
                                      rows.loc[(u0, m_rec), "duration_s"]) / params.bin_size + 1e-9))
            if n_bins > 0:
                keys = [units[i] for i in tested]
                pre = _counts_matrix(counts, keys, b_rec, params.bin_size, 0, n_bins)
                post = _counts_matrix(counts, keys, m_rec, params.bin_size, 0, n_bins)
                r = bootstrap_firing_rate_response(
                    pre, post, params.confirmation_n_iter, params.confirmation_alpha,
                    unit_wise_permutation=params.unit_wise_permutation,
                    network_correction=params.network_correction, rng=rng)
                gain = r.network_gain
                is_inc = np.zeros(len(tested), bool)
                is_dec = np.zeros(len(tested), bool)
                is_inc[r.increase] = True
                is_dec[r.decrease] = True
                for ki, i in enumerate(tested):
                    if not pass2[i]:
                        continue
                    pvals[i] = r.p_values[ki]
                    pass3[i] = {"increase": is_inc[ki], "decrease": is_dec[ki],
                                "both": is_inc[ki] or is_dec[ki]}[direction]
                    boot_inc[i], boot_dec[i] = is_inc[ki], is_dec[ki]

    stage = np.where(~pass1, "monotonicity", np.where(~pass2, "fold_change",
                                                      np.where(~pass3, "bootstrap", "passed")))
    flag_dec = np.zeros(n_u, bool)
    flag_inc = np.zeros(n_u, bool)
    for i in np.flatnonzero(pass3):
        if direction == "both":
            if boot_inc[i]:
                flag_inc[i] = True
            elif boot_dec[i]:
                flag_dec[i] = True
            elif rho[i] > 0:
                flag_inc[i] = True
            else:
                flag_dec[i] = True
        elif direction == "increase":
            flag_inc[i] = True
        else:
            flag_dec[i] = True
    dirs = np.where(flag_inc, "increase", np.where(flag_dec, "decrease", "none"))
    res.loc[units, "responsive"] = flag_inc | flag_dec
    res.loc[units, "direction"] = dirs
    res.loc[units, "strength"] = np.abs(rho)
    res.loc[units, "rho"] = rho
    res.loc[units, "fold_change"] = fc
    res.loc[units, "p_value"] = pvals
    res.loc[units, "stage"] = stage
    res.loc[units, "network_gain"] = gain


# ---------------------------------------------------------------------------
# two_window
# ---------------------------------------------------------------------------

def _window_start(cut, bin_size):
    if cut is None:
        return 0.0
    s = float(cut[0])
    if abs(s / bin_size - round(s / bin_size)) > 1e-9:
        raise ValueError("cutout start must be a multiple of bin_size when counts are binned from 0")
    return s


def _two_window(d, params, direction, counts, rng, res):
    recs, dose = _rec_table(d)
    units = list(pd.unique(d["unit_key"]))
    ok = np.isfinite(dose)
    if not ok.any():
        return
    sel = np.where(ok, dose, np.nan)
    if params.pre_group_value is not None:
        hit = np.flatnonzero(ok & (dose == params.pre_group_value))
        pre_i = hit[0] if hit.size else None
    else:
        pre_i = int(np.nanargmin(sel))
    if params.post_group_value is not None:
        hit = np.flatnonzero(ok & (dose == params.post_group_value))
        post_i = hit[0] if hit.size else None
    else:
        post_i = int(np.nanargmax(sel))
    if pre_i is None or post_i is None or pre_i == post_i:
        return
    pre_rec, post_rec = recs[pre_i], recs[post_i]
    rows = d.drop_duplicates(["unit_key", "recording_id"]).set_index(["unit_key", "recording_id"])
    tested = [u for u in units if (u, pre_rec) in rows.index and (u, post_rec) in rows.index]
    if not tested:
        return
    if counts is None:
        raise ValueError("two_window needs a `counts` callable")
    bin_size = params.bin_size
    pre_dur = rows.loc[(tested[0], pre_rec), "duration_s"]
    post_dur = rows.loc[(tested[0], post_rec), "duration_s"]
    pre_win = params.pre_cutout if params.pre_cutout is not None else (0.0, pre_dur)
    post_win = params.post_cutout if params.post_cutout is not None else (0.0, post_dur)
    n_bins = int(np.floor(min(pre_win[1] - pre_win[0], post_win[1] - post_win[0]) / bin_size + 1e-9))
    if n_bins <= 0:
        return
    s_pre = int(round(_window_start(params.pre_cutout, bin_size) / bin_size))
    s_post = int(round(_window_start(params.post_cutout, bin_size) / bin_size))
    pre = _counts_matrix(counts, tested, pre_rec, bin_size, s_pre, n_bins)
    post = _counts_matrix(counts, tested, post_rec, bin_size, s_post, n_bins)
    r = bootstrap_firing_rate_response(pre, post, params.n_iter, params.alpha,
                                       unit_wise_permutation=params.unit_wise_permutation,
                                       network_correction=params.network_correction, rng=rng)
    inc = np.zeros(len(tested), bool)
    dec = np.zeros(len(tested), bool)
    inc[r.increase] = True
    dec[r.decrease] = True
    flag = {"increase": inc, "decrease": dec, "both": inc | dec}[direction]
    dirs = np.where(flag, np.where(inc, "increase", "decrease"), "none")
    if direction != "both":
        dirs = np.where(flag, direction, "none")
    fr_pre = np.array([rows.loc[(u, pre_rec), "firing_rate"] for u in tested], float)
    fr_post = np.array([rows.loc[(u, post_rec), "firing_rate"] for u in tested], float)
    res.loc[tested, "responsive"] = flag
    res.loc[tested, "direction"] = dirs
    res.loc[tested, "strength"] = r.strength
    res.loc[tested, "p_value"] = r.p_values
    res.loc[tested, "fold_change"] = _fold_change(fr_pre, fr_post, direction, params.fr_floor)
    res.loc[tested, "stage"] = np.where(flag, "passed", "bootstrap")
    res.loc[tested, "network_gain"] = r.network_gain


# ---------------------------------------------------------------------------
# control_calibrated
# ---------------------------------------------------------------------------

def _quantile_hazen(x, q):
    return float(np.quantile(x, q, method="hazen"))


def _fdr_threshold(x, sig, is_ctrl, target):
    tr = ~is_ctrl
    cand = np.sort(np.unique(x[tr & sig]))[::-1]
    thr = x.max() + 1
    n_c, n_t = is_ctrl.sum(), tr.sum()
    for t in cand:
        above = (x >= t) & sig
        fdr = (np.sum(above & is_ctrl) / n_c) / max(np.sum(above & tr) / n_t, np.finfo(float).eps)
        if fdr <= target:
            thr = t - abs(np.spacing(t))
    return thr


def calibrate_calls(lfcc, p, is_ctrl, q, alpha, target_fdr=None):
    """Port of ``calibrateCalls``: thresholds from control-culture tails (or a target FDR)."""
    lfcc = np.asarray(lfcc, float)
    p = np.asarray(p, float)
    is_ctrl = np.asarray(is_ctrl, bool)
    if not is_ctrl.any():
        raise ValueError("control_calibrated needs control-culture units")
    with np.errstate(invalid="ignore"):
        sig = p < alpha
    if target_fdr is None or np.isnan(target_fdr):
        ctrl = lfcc[is_ctrl]
        thr_inc, thr_dec = _quantile_hazen(ctrl, 1 - q), _quantile_hazen(ctrl, q)
    else:
        thr_inc = _fdr_threshold(lfcc, sig, is_ctrl, target_fdr)
        thr_dec = -_fdr_threshold(-lfcc, sig, is_ctrl, target_fdr)
    inc = (lfcc > thr_inc) & sig
    dec = (lfcc < thr_dec) & sig
    tr = ~is_ctrl
    eps = np.finfo(float).eps
    info = {"thr_inc": thr_inc, "thr_dec": thr_dec, "q": q, "alpha": alpha,
            "target_fdr": target_fdr, "n_control": int(is_ctrl.sum()), "n_treated": int(tr.sum()),
            "rate_inc_control": inc[is_ctrl].mean(), "rate_inc_treated": inc[tr].mean() if tr.any() else np.nan,
            "rate_dec_control": dec[is_ctrl].mean(), "rate_dec_treated": dec[tr].mean() if tr.any() else np.nan}
    info["fdr_inc"] = min(1.0, info["rate_inc_control"] / max(info["rate_inc_treated"], eps))
    info["fdr_dec"] = min(1.0, info["rate_dec_control"] / max(info["rate_dec_treated"], eps))
    return inc, dec, info


def _control_cultures(rates, params, controls):
    cultures = list(pd.unique(rates["culture"]))
    if controls is not None:
        c = pd.Series(controls).astype(bool)
        if set(c.index) <= set(cultures):
            return {k for k in c.index if c[k]}
        cmap = rates.drop_duplicates("unit_key").set_index("unit_key")["culture"]
        return {cmap[k] for k in c.index if c[k] and k in cmap.index}
    if params.control_filter is None:
        raise ValueError("control_calibrated needs `controls` or params.control_filter")
    field, val = params.control_filter
    hit = rates[field].map(lambda v: _same(v, val))
    return set(rates.loc[hit, "culture"])


def _calibrated_table(rates, params, cultures, counts):
    if counts is None:
        raise ValueError("control_calibrated needs a `counts` callable")
    bin_size = params.bin_size
    out = []
    for c in cultures:
        d = rates[rates["culture"] == c]
        recs, dose = _rec_table(d)
        fin = np.isfinite(dose)
        if not fin.any():
            continue
        b0 = params.baseline_dose if params.baseline_dose is not None else dose[fin].min()
        base = [r for r, g, f in zip(recs, dose, fin) if f and g == b0]
        doses = np.unique(dose[fin & (dose > b0)])
        if not base or len(doses) < params.high_doses:
            continue
        top = doses[-params.high_doses:]
        high = [r for r, g, f in zip(recs, dose, fin) if f and g in top]
        rows = d.drop_duplicates(["unit_key", "recording_id"]).set_index(["unit_key", "recording_id"])
        nb = lambda u, r: int(np.floor(rows.loc[(u, r), "duration_s"] / bin_size + 1e-9))  # noqa: E731
        recs_c = []
        for u in pd.unique(d.loc[d["recording_id"] == base[0], "unit_key"]):
            if not all((u, h) in rows.index for h in high):
                continue
            cb = np.asarray(counts(u, base[0], bin_size), float).ravel()[:nb(u, base[0])]
            ch = np.concatenate([np.asarray(counts(u, h, bin_size), float).ravel()[:nb(u, h)]
                                 for h in high])
            if cb.size == 0 or ch.size == 0:
                continue
            r0, rh = cb.mean() / bin_size, ch.mean() / bin_size
            lfc = np.log2((rh + 0.5 / (ch.size * bin_size)) / (r0 + 0.5 / (cb.size * bin_size)))
            recs_c.append((u, r0, rh, lfc, cb, ch))
        if not recs_c:
            continue
        drift = float(np.median([x[3] for x in recs_c]))
        for u, r0, rh, lfc, cb, ch in recs_c:
            with np.errstate(all="ignore"):
                p = ranksum(ch / 2**drift, cb).p
            out.append({"unit_key": u, "culture": c, "fr0": r0, "frhigh": rh, "lfc": lfc,
                        "lfcc": lfc - drift, "p": p, "drift": drift})
    cols = ["unit_key", "culture", "fr0", "frhigh", "lfc", "lfcc", "p", "drift"]
    return pd.DataFrame(out, columns=cols)


def _control_calibrated(rates, params, direction, counts, controls, treated_mask, res):
    ctrl = _control_cultures(rates, params, controls)
    cultures = list(pd.unique(rates["culture"]))
    treated = [c for c in cultures if c not in ctrl and treated_mask(c)]
    sel = [c for c in treated] + [c for c in cultures if c in ctrl]
    T = _calibrated_table(rates, params, sel, counts)
    is_ctrl = T["culture"].isin(ctrl).to_numpy()
    inc, dec, info = calibrate_calls(T["lfcc"], T["p"], is_ctrl, params.control_quantile,
                                     params.calibrated_alpha, params.target_fdr)
    call = {"increase": inc, "decrease": dec, "both": inc | dec}[direction] & ~is_ctrl
    keys = T["unit_key"].to_numpy()
    res.loc[keys, "fold_change"] = 2.0 ** T["lfc"].to_numpy()
    res.loc[keys, "p_value"] = T["p"].to_numpy()
    res.loc[keys, "strength"] = T["lfcc"].to_numpy()
    res.loc[keys, "network_gain"] = 2.0 ** T["drift"].to_numpy()
    res.loc[keys, "responsive"] = call
    res.loc[keys, "direction"] = np.where(call, np.where(dec, "decrease", "increase"), "none")
    res.loc[keys, "stage"] = np.where(is_ctrl, "control", np.where(call, "passed", "calibrated_threshold"))
    res.attrs["calibration"] = info
    res.attrs["calibration_table"] = T


# ---------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------

def _validate_inputs(rates):
    need = {"unit_key", "culture", "recording_id", "dose", "firing_rate", "duration_s"}
    miss = need - set(rates.columns)
    if miss:
        raise ValueError(f"rates is missing columns {sorted(miss)}")
    n_cult = rates.groupby("unit_key")["culture"].nunique()
    if (n_cult > 1).any():
        raise ValueError("a unit_key appears in more than one culture")


def _call_single(rates, params, direction, counts, seed, controls, meta_filter, key):
    units = pd.Index(pd.unique(rates["unit_key"]), name="unit_key")
    res = _empty_result(units)
    method = params.method
    if method == "metadata":
        if not params.label_field or params.responsive_value in ("", None):
            raise ValueError("metadata method needs label_field and responsive_value")
        if params.label_field not in rates.columns:
            raise ValueError(f"label_field {params.label_field!r} not in rates")
        lab = rates.drop_duplicates("unit_key").set_index("unit_key")[params.label_field].reindex(units)
        resp = lab.map(lambda v: (not pd.isna(v)) and _same(v, params.responsive_value))
        ce = lab.map(lambda v: (not pd.isna(v)) and str(v) not in ("", "NaN")) & ~resp
        res["responsive"] = resp.to_numpy()
        res["strength"] = resp.to_numpy().astype(float)
        res["counterexample"] = ce.to_numpy()
        res["stage"] = np.where(resp, "passed", "metadata")
        res["method"] = "metadata"
        return res

    def culture_ok(c):
        if meta_filter is None:
            return True
        field, val = meta_filter
        return _same(rates.loc[rates["culture"] == c, field].iloc[0], val)

    if method == "control_calibrated":
        res["method"] = "control_calibrated"
        _control_calibrated(rates, params, direction, counts, controls, culture_ok, res)
        return res

    for c in pd.unique(rates["culture"]):
        d = rates[rates["culture"] == c]
        cu = pd.unique(d["unit_key"])
        if not culture_ok(c):
            res.loc[cu, "stage"] = "filtered"
            continue
        n_recs = d["recording_id"].nunique()
        full = method == "full_curve" and n_recs >= params.min_recordings
        res.loc[cu, "method"] = "full_curve" if full else "two_window"
        rng = make_rng(seed, "responders", str(c), *key)
        if full:
            _full_curve(d, params, direction, counts, rng, res)
        else:
            _two_window(d, params, direction, counts, rng, res)

    if params.use_fdr:
        p = res["p_value"].to_numpy(float)
        if (~np.isnan(p)).sum() >= 2:
            sig = fdr_correction(p) <= params.fdr_level
            demote = res["responsive"].to_numpy(bool) & ~sig
            res.loc[demote, "responsive"] = False
            res.loc[demote, "direction"] = "none"
            res.loc[demote, "stage"] = "fdr"
    if params.min_responsive_strength > 0:
        with np.errstate(invalid="ignore"):
            weak = res["responsive"].to_numpy(bool) & (res["strength"].to_numpy(float)
                                                       < params.min_responsive_strength)
        res.loc[weak, "responsive"] = False
        res.loc[weak, "direction"] = "none"
        res.loc[weak, "stage"] = "strength"
    return res


def call_responders(rates: pd.DataFrame, params: ResponderParams, counts: CountsFn | None = None,
                    seed: int = 0, controls: pd.Series | None = None,
                    metadata_filter: tuple[str, Any] | None = None) -> pd.DataFrame:
    """Responsive units from a dose series.

    ``rates``: one row per (unit_key, recording) with unit_key, culture, recording_id, dose,
    firing_rate (Hz), duration_s and any metadata columns (rules, filters, label_field).
    ``counts``: callable(unit_key, recording_id, bin_size_s) -> spike counts per bin (module
    docstring). ``controls``: boolean Series of control cultures (index = culture, or unit_key)
    for ``control_calibrated``; otherwise ``params.control_filter`` selects them from ``rates``.
    ``metadata_filter`` = (column, value) restricts the cultures tested (first row's value).

    Returns a frame indexed by unit_key: responsive, direction, strength (|rho| for full_curve,
    bootstrap effect size for two_window, drift-corrected log2 fold change for
    control_calibrated), rho, fold_change, p_value, stage (what rejected the unit: monotonicity,
    fold_change, bootstrap, fdr, strength, ...; ``passed`` for responders), method (per culture,
    after the fallback), network_gain (culture's median fold change used by NetworkCorrection),
    counterexample (metadata method), rule (1-based response rule, 0 none).
    """
    _validate_inputs(rates)
    if not params.response_rules or params.method == "metadata":
        if params.response_rules and metadata_filter is not None:
            raise ValueError("pass either metadata_filter or response_rules")
        return _call_single(rates, params, params.direction, counts, seed, controls,
                            metadata_filter, ())
    if metadata_filter is not None:
        raise ValueError("pass either metadata_filter or response_rules")
    frames = []
    for r, rule in enumerate(params.response_rules, start=1):
        frames.append(_call_single(rates, params, rule.direction, counts, seed, controls,
                                   (rule.field, rule.value), ("rule", r)))
    resp = np.vstack([f["responsive"].to_numpy(bool) for f in frames])
    rule = np.where(resp.any(axis=0), resp.argmax(axis=0) + 1, 0)
    untouched = np.vstack([f["stage"].to_numpy() != "filtered" for f in frames])
    chosen = np.where(rule > 0, rule - 1, untouched.argmax(axis=0))
    strength = np.zeros(resp.shape[1])
    for f, rl in zip(frames, params.response_rules):
        s = f["strength"].to_numpy(float) * (-1 if rl.direction == "decrease" else 1)
        fill = (strength == 0) & ~np.isnan(s)
        strength[fill] = s[fill]
    out = frames[0].copy()
    for col in out.columns:
        stack = np.vstack([f[col].to_numpy(object) for f in frames])
        out[col] = stack[chosen, np.arange(stack.shape[1])]
    out["responsive"] = (rule > 0)
    out["rule"] = rule
    out["strength"] = strength
    out["counterexample"] = out["counterexample"].astype(bool)
    out.attrs["rules"] = [f.attrs for f in frames]
    return out
