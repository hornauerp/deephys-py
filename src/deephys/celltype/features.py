"""Cell-type feature building (MATLAB ``buildFeatureMatrix`` and ``buildNormalizedFeatures``).

Units are rows throughout (MATLAB stores them as columns). The feature vector of a unit is its
ACG bins followed by its waveform samples, both on grids fixed by :class:`FeatureParams`:

1. waveforms are aligned to their trough, interpolated onto ``[-pre, +post]`` ms at the target
   rate (makima) and scaled to a maximum absolute value of 1;
2. ACGs are cropped / re-binned to the target window, optionally smoothed (label-free width),
   and scaled to their peak (or to the uncorrelated baseline);
3. features are z-scored within groups (optionally against reference units), missing values are
   filled with the group mean, then z-scored globally, constant columns are dropped, columns are
   scaled by their maximum absolute value, and each group (ACG, waveform) is weighted by
   ``sqrt(weight / n_columns)``.

Everything needed to put external units into the same space is kept in
:class:`CellTypeFeatures`; :func:`transform_external` applies it. The feature length is fixed by
the parameters whatever the sampling rate or length of the input waveforms. Short waveforms are
padded by their edge values (``"edge"``, default) or zeros; ``"trim"`` narrows the window to the
shortest unit and therefore produces data-dependent lengths, which cannot be matched by units
from another dataset (external units reuse the training window).
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np
from pydantic import BaseModel, ConfigDict
from scipy.interpolate import Akima1DInterpolator
from scipy.ndimage import convolve1d

from deephys.features.acg import compute_acg, round_half_away
from deephys.ml.normalize import zscore_by_group

__all__ = [
    "CellTypeFeatures",
    "FeatureParams",
    "NormalizationStats",
    "adapt_acgs",
    "build_features",
    "finite_columns",
    "harmonize_acgs",
    "harmonize_waveforms",
    "normalize_acgs",
    "select_acg_smoothing",
    "smooth_acgs",
    "transform_external",
]

SMOOTHING_GRID_MS = (0.0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 4.0)


class FeatureParams(BaseModel):
    """Feature definition; defaults are those of the MATLAB classifier except ``acg_smoothing``.

    ``acg_smoothing``: Gaussian width in ms (0 = none, the default) or "auto" for MATLAB's
    label-free split-half choice. Baseline ACGs from full parent sortings carry enough pairs
    that smoothing lowered the separation of independently validated responders.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    waveform_target_sampling_rate: float = 120000.0
    waveform_pre_trough_ms: float = 1.0
    waveform_post_trough_ms: float = 2.0
    waveform_edge_mode: Literal["zero", "edge", "trim"] = "edge"
    acg_bin_size: float = 0.0005
    acg_lag: float = 0.1
    acg_smoothing: float | Literal["auto"] = 0.0
    acg_normalization: Literal["peak", "baseline"] = "peak"
    acg_weight: float = 1.0
    waveform_weight: float = 1.0
    normalization_var: str = "ChipID"  # name of the grouping column the caller passes as groups
    normalization_reference: tuple[str, Any] | None = None  # (field, value) defining reference units
    min_reference_units: int = 20
    feature_selection: bool = False
    min_variance_percentile: float = 10.0
    max_correlation: float = 0.99

    @property
    def n_acg_bins(self) -> int:
        return int(round_half_away(2 * self.acg_lag / self.acg_bin_size)) + 1

    def window_samples(self) -> tuple[int, int]:
        """Samples before and after the trough on the output grid."""
        sr = self.waveform_target_sampling_rate
        return (int(round_half_away(self.waveform_pre_trough_ms * sr / 1000)),
                int(round_half_away(self.waveform_post_trough_ms * sr / 1000)))


# ------------------------------------------------------------------ waveforms


def _unit_waveforms(waveforms) -> list[np.ndarray]:
    """One 1-D array per unit; trailing NaN (padding of shorter units) removed."""
    if isinstance(waveforms, np.ndarray) and waveforms.ndim == 2:
        rows = [waveforms[i] for i in range(waveforms.shape[0])]
    else:
        rows = [np.asarray(w) for w in waveforms]
    out = []
    for w in rows:
        w = np.asarray(w, dtype=float).ravel()
        ok = np.flatnonzero(~np.isnan(w))
        out.append(w[: ok[-1] + 1] if ok.size else w[:0])
    return out


def _sampling_rates(sampling_rate, n: int) -> np.ndarray:
    sr = np.asarray(sampling_rate, dtype=float).ravel()
    if sr.size == 1:
        sr = np.repeat(sr, n)
    if sr.size != n:
        raise ValueError(f"sampling_rate must be a scalar or have one value per unit ({n}), got {sr.size}")
    return sr


def _harmonize_waveforms(wfs, sr, params: FeatureParams, window=None):
    target = params.waveform_target_sampling_rate
    dt_out = 1000.0 / target
    n_pre, n_post = params.window_samples()
    mode = params.waveform_edge_mode
    if window is not None:
        n_pre, n_post = window
        if mode == "trim":
            mode = "edge"
    elif mode == "trim":
        pre_ms, post_ms = params.waveform_pre_trough_ms, params.waveform_post_trough_ms
        for w, s in zip(wfs, sr):
            if w.size == 0 or np.all(w == 0):
                continue
            k = int(np.nanargmin(w))
            pre_ms = min(pre_ms, k * 1000.0 / s)
            post_ms = min(post_ms, (w.size - 1 - k) * 1000.0 / s)
        n_pre = int(round_half_away(pre_ms * target / 1000))
        n_post = int(round_half_away(post_ms * target / 1000))
    n_out = n_pre + n_post + 1
    t_out = np.arange(-n_pre, n_post + 1) * dt_out
    out = np.full((len(wfs), n_out), np.nan)
    coverage = np.full(len(wfs), np.nan)
    for u, w in enumerate(wfs):
        if w.size == 0 or np.all(w == 0):
            continue
        dt_in = 1000.0 / sr[u]
        trough = int(np.nanargmin(w))
        t_in = (np.arange(w.size) - trough) * dt_in
        in_range = (t_out >= t_in[0]) & (t_out <= t_in[-1])
        if in_range.sum() < 3:
            warnings.warn(
                f"unit {u}: waveform too short ({t_in[-1] - t_in[0]:.2f} ms available, "
                f"[{-n_pre * dt_out:.2f}, {n_post * dt_out:.2f}] ms requested); features set to NaN",
                stacklevel=3,
            )
            coverage[u] = 0.0
            continue
        v = np.zeros(n_out)
        if w.size >= 3:
            v[in_range] = Akima1DInterpolator(t_in, w, method="makima")(t_out[in_range])
        else:
            v[in_range] = np.interp(t_out[in_range], t_in, w)
        if not in_range.all() and mode == "edge":
            idx = np.flatnonzero(in_range)
            v[: idx[0]] = v[idx[0]]
            v[idx[-1] + 1 :] = v[idx[-1]]
        coverage[u] = in_range.mean()
        amp = np.max(np.abs(v))
        if amp > 0:
            out[u] = v / amp
    return out, t_out, coverage, (n_pre, n_post)


def harmonize_waveforms(waveforms, sampling_rate, params: FeatureParams | None = None):
    """Waveforms on the fixed output grid ``(W [n, m], t_ms)`` (MATLAB ``buildFeatureMatrix``).

    ``waveforms``: list of 1-D arrays (any length) or ``[n, samples]`` with trailing-NaN padding;
    ``sampling_rate``: Hz, scalar or one value per unit. Polarity is negative (trough = minimum).
    Units that are empty, all zero, flat after interpolation or cover fewer than three output
    samples get NaN rows. ``t_ms`` is relative to the trough. In ``"trim"`` mode the grid is
    narrowed to the shortest unit.
    """
    params = params or FeatureParams()
    wfs = _unit_waveforms(waveforms)
    sr = _sampling_rates(sampling_rate, len(wfs))
    W, t, _, _ = _harmonize_waveforms(wfs, sr, params)
    return W, t


# ----------------------------------------------------------------------- ACGs


def adapt_acgs(acgs, from_bin_size, from_lag, to_bin_size, to_lag):
    """Crop (and re-bin by an integer factor) bin-centred ACGs; ``None`` if not derivable.

    Mirrors ``CellTypeClassifier.adaptACG``. ``acgs`` is ``[n, bins]`` of counts.
    """
    a = np.asarray(acgs, dtype=float)
    if to_lag > from_lag + 1e-12:
        return None
    k = to_bin_size / from_bin_size
    if k < 1 - 1e-9 or abs(k - round(k)) > 1e-9:
        return None
    k = int(round(k))
    n_from = a.shape[1]
    if n_from != int(round_half_away(2 * from_lag / from_bin_size)) + 1:
        return None
    if k > 1:
        kernel = np.r_[0.5, np.ones(k - 1), 0.5] if k % 2 == 0 else np.ones(k)
        a = convolve1d(a, kernel, axis=1, mode="constant", cval=0.0)
    centre = (n_from - 1) // 2
    m = int(round_half_away(to_lag / to_bin_size))
    return a[:, centre + np.arange(-m, m + 1) * k]


def harmonize_acgs(acgs, bin_size, lag, params: FeatureParams | None = None):
    """ACG counts ``[n, bins]`` on the target grid of ``params`` (``[n, params.n_acg_bins]``).

    ACGs on the target grid pass unchanged; wider or finer ones are cropped / re-binned when the
    target is derivable (integer bin ratio), otherwise a ``ValueError`` explains the mismatch.
    The central peak is not removed. Normalisation is separate (:func:`normalize_acgs`).
    """
    params = params or FeatureParams()
    a = np.atleast_2d(np.asarray(acgs, dtype=float))
    expected = int(round_half_away(2 * lag / bin_size)) + 1
    if a.shape[1] != expected:
        raise ValueError(
            f"ACG bin count mismatch: {a.shape[1]} bins but bin_size={bin_size} s, lag={lag} s imply {expected}"
        )
    same = abs(bin_size - params.acg_bin_size) < 1e-12 and abs(lag - params.acg_lag) < 1e-12
    if same:
        return a
    out = adapt_acgs(a, bin_size, lag, params.acg_bin_size, params.acg_lag)
    if out is None:
        raise ValueError(
            f"ACGs (bin {bin_size} s, lag {lag} s) cannot be adapted to the feature grid "
            f"(bin {params.acg_bin_size} s, lag {params.acg_lag} s): the target must be a narrower "
            "window and an integer multiple of the bin size. Recompute ACGs from spike times."
        )
    return out


def _smooth(a: np.ndarray, sigma_bins: float) -> np.ndarray:
    if a.size == 0 or sigma_bins <= 0:
        return a
    nb = a.shape[1]
    if nb % 2 == 0:
        raise ValueError("ACGs need an odd number of bins (bin-centred zero lag)")
    c = (nb - 1) // 2
    h = int(np.ceil(4 * sigma_bins))
    k = np.exp(-0.5 * (np.arange(-h, h + 1) / sigma_bins) ** 2)
    k /= k.sum()
    centre = a[:, c].copy()
    x = a.copy()
    x[:, c] = 0
    w = np.ones(nb)
    w[c] = 0
    s = convolve1d(x, k, axis=1, mode="constant", cval=0.0)
    sw = convolve1d(w, k, mode="constant", cval=0.0)
    out = s / np.maximum(sw, np.finfo(float).eps)
    out[:, c] = centre
    return out


def smooth_acgs(acgs, sigma_ms: float, bin_size: float) -> np.ndarray:
    """Gaussian smoothing along the lag axis; the zero-lag bin is excluded and kept as is."""
    a = np.atleast_2d(np.asarray(acgs, dtype=float))
    return _smooth(a, sigma_ms / 1000 / bin_size)


def normalize_acgs(acgs, mode: str = "peak") -> np.ndarray:
    """Peak (maximum) or baseline (mean of the outer fifth of the lags) normalisation; non-finite -> 0."""
    a = np.atleast_2d(np.asarray(acgs, dtype=float))
    with np.errstate(invalid="ignore", divide="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        if mode == "baseline":
            nb = a.shape[1]
            n_tail = max(1, int(round_half_away(0.2 * (nb - 1) / 2)))
            tail = np.r_[0:n_tail, nb - n_tail : nb]
            out = a / a[:, tail].mean(axis=1, keepdims=True)
        elif mode == "peak":
            out = a / np.nanmax(a, axis=1, keepdims=True)
        else:
            raise ValueError("mode must be 'peak' or 'baseline'")
    out[~np.isfinite(out)] = 0.0
    return out


def select_acg_smoothing(spike_trains, acgs_used=None, bin_size: float = 0.0005, lag: float = 0.1,
                         sampling_rate: float = 20000.0):
    """Label-free ACG smoothing width by split-half prediction (``selectACGSmoothing``).

    Each train (>= 200 spikes, at most 1000 evenly spaced) is split into alternating 10 s blocks;
    the smoothed ACG of one half predicts the other (squared error of sum-normalised ACGs). The
    best grid width is scaled by ``(pairs_half / pairs_used) ** (1/5)`` (median over units) to
    the ACGs ``acgs_used`` (``[n_trains, bins]`` counts) that will be smoothed. ``sampling_rate``
    is the spike-time grid of the ACG engine (MATLAB uses its 20 kHz default here).
    Deterministic. Returns ``(sigma_ms, info)``.
    """
    grid = np.array(SMOOTHING_GRID_MS)
    trains = [np.asarray(s, dtype=float).ravel() for s in spike_trains]
    use = np.flatnonzero([s.size >= 200 for s in trains])
    if use.size > 1000:
        pos = round_half_away(np.linspace(1, use.size, 1000)).astype(int) - 1
        use = use[pos]
    nb = int(round_half_away(2 * lag / bin_size)) + 1
    c = (nb - 1) // 2
    A, B, rows = [], [], []
    pairs_half = np.full(use.size, np.nan)
    for i, u in enumerate(use):
        st = np.sort(trains[u])
        blk = np.mod(np.floor(st / 10), 2) == 0
        a = compute_acg(st[blk], bin_size, lag, sampling_rate)
        b = compute_acg(st[~blk], bin_size, lag, sampling_rate)
        a[c] = 0
        b[c] = 0
        if a.sum() == 0 or b.sum() == 0:
            continue
        pairs_half[i] = (a.sum() + b.sum()) / 2
        A.append(a / a.sum())
        B.append(b / b.sum())
        rows.append(i)
    err = np.zeros(grid.size)
    if A:
        A, B = np.array(A), np.array(B)
        for g, w in enumerate(grid):
            sb = w / 1000 / bin_size
            err[g] = np.sum((_smooth(A, sb) - B) ** 2) + np.sum((_smooth(B, sb) - A) ** 2)
    sigma_half = float(grid[int(np.argmin(err))])
    scale = 1.0
    if acgs_used is not None and use.size:
        pu = np.array(acgs_used, dtype=float)[use]
        pu[:, c] = 0
        with np.errstate(invalid="ignore", divide="ignore"):
            ratio = pairs_half / pu.sum(axis=1)
        ratio = ratio[np.isfinite(ratio) & (ratio > 0)]
        if ratio.size:
            scale = float(np.median(ratio) ** (1 / 5))
    info = {"grid_ms": grid, "error": err, "sigma_half_ms": sigma_half, "scale": scale,
            "n_units": int(len(rows)), "n_trains": len(trains)}
    return sigma_half * scale, info


# ------------------------------------------------------------- normalisation


@dataclass
class NormalizationStats:
    """Statistics of the global normalisation, enough to transform external units."""

    mu: np.ndarray  # global mean per raw feature (nan-ignoring)
    sigma: np.ndarray  # global SD per raw feature (N-1)
    nan_cols: np.ndarray  # raw features dropped (no variance / all missing)
    scale: np.ndarray  # max |x| of the kept columns after the global z-score
    selection_mask: np.ndarray  # over the kept columns (all True without feature selection)
    feature_names_all: list[str]
    group_stats: dict | None = None  # per-group mean / SD of the group z-score (training units)
    group_normalised: bool = False


def _zscore_columns(X: np.ndarray):
    """MATLAB ``normalize``: nan-ignoring mean / SD (N-1); columns without variance become NaN."""
    n = np.sum(~np.isnan(X), axis=0)
    with np.errstate(invalid="ignore", divide="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        mu = np.where(n > 0, np.nansum(X, axis=0) / n, np.nan)
        var = np.where(n > 1, np.nansum((X - mu) ** 2, axis=0) / (n - 1), np.where(n == 1, 0.0, np.nan))
        sd = np.sqrt(var)
        Z = (X - mu) / sd
    Z[:, sd == 0] = np.nan
    return Z, mu, sd


def _prctile(x: np.ndarray, p: float) -> float:
    xs = np.sort(x[~np.isnan(x)])
    n = xs.size
    if n == 0:
        return np.nan
    pos = p / 100 * n + 0.5  # 1-based position
    if pos <= 1:
        return float(xs[0])
    if pos >= n:
        return float(xs[-1])
    lo = int(np.floor(pos))
    return float(xs[lo - 1] + (pos - lo) * (xs[lo] - xs[lo - 1]))


def _select_features(X: np.ndarray, p: FeatureParams) -> np.ndarray:
    var = np.var(X, axis=0, ddof=1) if X.shape[0] > 1 else np.zeros(X.shape[1])
    low = var <= _prctile(var, p.min_variance_percentile)
    with np.errstate(invalid="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        R = np.abs(np.corrcoef(X, rowvar=False))
    np.fill_diagonal(R, 0)
    adj = R > p.max_correlation
    high = np.zeros(X.shape[1], bool)
    while adj.any():
        n_edges = (adj & ~high[:, None] & ~high[None, :]).sum(axis=1)
        n_edges[high] = 0
        worst = int(np.argmax(n_edges))
        high[worst] = True
        adj[worst, :] = False
        adj[:, worst] = False
    return ~(low | high)


def _is_acg(names) -> np.ndarray:
    return np.array([n.startswith(("FullACG", "ACG")) for n in names], dtype=bool)


def _is_waveform(names) -> np.ndarray:
    return np.array([n.startswith(("Waveform", "ReferenceWaveform")) for n in names], dtype=bool)


def _apply_weights(X: np.ndarray, names, p: FeatureParams) -> np.ndarray:
    X = X.copy()
    for mask, w in ((_is_acg(names), p.acg_weight), (_is_waveform(names), p.waveform_weight)):
        if mask.any():
            X[:, mask] *= np.sqrt(w / mask.sum())
    return X


# -------------------------------------------------------------------- build


@dataclass
class CellTypeFeatures:
    """Feature matrices and everything needed to transform external units identically."""

    X: np.ndarray  # [n, F] final matrix (normalised, selected, group-weighted)
    feature_names: list[str]  # names of the columns of X
    X_normalized: np.ndarray  # X before the group weights
    X_pergroup: np.ndarray  # [n, F_all] after group z-score and missing-value fill
    X_raw: np.ndarray  # [n, F_all] harmonised features (NaN where missing)
    stats: NormalizationStats
    params: FeatureParams
    acg_sigma_ms: float
    smoothing_info: dict
    waveforms: np.ndarray  # [n, m] harmonised waveforms
    acgs: np.ndarray  # [n, bins] smoothed, normalised ACGs
    t_ms: np.ndarray
    window_samples: tuple[int, int]  # samples before / after the trough on the output grid
    waveform_coverage: np.ndarray  # fraction of the window inside each input waveform
    fallback_groups: list[int] = field(default_factory=list)

    @property
    def is_acg(self) -> np.ndarray:
        return _is_acg(self.feature_names)

    @property
    def is_waveform(self) -> np.ndarray:
        return _is_waveform(self.feature_names)


def _check_coverage(cov: np.ndarray, label: str) -> None:
    short = np.isfinite(cov) & (cov < 1)
    if short.any():
        warnings.warn(
            f"{label}: {int(short.sum())}/{cov.size} waveforms do not cover the requested window "
            f"(median coverage {np.nanmedian(cov[short]):.2f}); padded features resemble the "
            "training units less. Check polarity, units and sampling rate.",
            stacklevel=3,
        )


def _raw_features(waveforms, sampling_rate, acgs, bin_size, lag, p, sigma_ms, window=None):
    wfs = _unit_waveforms(waveforms)
    a = np.atleast_2d(np.asarray(acgs, dtype=float))
    if a.shape[0] != len(wfs):
        raise ValueError(f"{len(wfs)} waveforms but {a.shape[0]} ACGs")
    sr = _sampling_rates(sampling_rate, len(wfs))
    W, t, cov, win = _harmonize_waveforms(wfs, sr, p, window)
    a = harmonize_acgs(a, bin_size, lag, p)
    return W, t, cov, win, a


def _names(n_acg: int, n_wf: int) -> list[str]:
    return [f"FullACG{i}" for i in range(1, n_acg + 1)] + [f"Waveform{i}" for i in range(1, n_wf + 1)]


def build_features(waveforms, waveform_sr, acgs, acg_bin_size, acg_lag, norm_groups=None,
                   params: FeatureParams | None = None, reference_mask=None,
                   spike_trains=None) -> CellTypeFeatures:
    """Feature matrix for the graph from raw waveforms and ACG counts (one row per unit).

    ``norm_groups`` (one label per unit, e.g. chip) switches on the per-group z-score;
    ``reference_mask`` restricts the statistics of each group to its reference units (groups with
    fewer than ``params.min_reference_units`` use all their units). ``spike_trains`` (one per
    unit) are required for ``acg_smoothing="auto"``; the width is then chosen without labels.
    """
    p = params or FeatureParams()
    sm = p.acg_smoothing
    acg_in = np.atleast_2d(np.asarray(acgs, dtype=float))
    W, t, cov, win, a = _raw_features(waveforms, waveform_sr, acg_in, acg_bin_size, acg_lag, p, 0.0)
    n = W.shape[0]
    _check_coverage(cov, "build_features")
    if isinstance(sm, str):
        if spike_trains is None:
            raise ValueError("acg_smoothing='auto' needs spike_trains; pass them or set a width in ms")
        if len(spike_trains) != n:
            raise ValueError("spike_trains needs one entry per unit")
        sigma_ms, info = select_acg_smoothing(spike_trains, a, p.acg_bin_size, p.acg_lag)
    else:
        sigma_ms, info = float(sm), {}
    a_norm = normalize_acgs(smooth_acgs(a, sigma_ms, p.acg_bin_size), p.acg_normalization)
    X_raw = np.hstack([a_norm, W])
    names_all = _names(a_norm.shape[1], W.shape[1])

    missing = np.isnan(X_raw)
    X = X_raw.copy()
    group_stats, fallback = None, []
    if norm_groups is not None:
        g = np.asarray(norm_groups).ravel()
        if g.size != n:
            raise ValueError("norm_groups needs one label per unit")
        ref = None if reference_mask is None else np.asarray(reference_mask, bool).ravel()
        X, fallback, group_stats = zscore_by_group(X, g, ref, p.min_reference_units, constant_as=np.nan)
        X[missing] = 0.0
    else:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            cm = np.nanmean(X, axis=0)
        r, c = np.nonzero(missing)
        X[r, c] = cm[c]
    X_pergroup = X

    Z, mu, sd = _zscore_columns(X_pergroup)
    nan_cols = np.isnan(Z).any(axis=0)
    Z = Z[:, ~nan_cols]
    scale = np.max(np.abs(Z), axis=0) if Z.shape[0] else np.ones(Z.shape[1])
    scale[scale == 0] = 1.0
    Z = Z / scale
    names = [s for s, k in zip(names_all, ~nan_cols) if k]
    if p.feature_selection and Z.shape[1] > 1:
        keep = _select_features(Z, p)
    else:
        keep = np.ones(Z.shape[1], bool)
    Z = Z[:, keep]
    names = [s for s, k in zip(names, keep) if k]
    stats = NormalizationStats(mu, sd, nan_cols, scale, keep, names_all, group_stats, norm_groups is not None)
    return CellTypeFeatures(
        X=_apply_weights(Z, names, p), feature_names=names, X_normalized=Z, X_pergroup=X_pergroup,
        X_raw=X_raw, stats=stats, params=p, acg_sigma_ms=sigma_ms, smoothing_info=info,
        waveforms=W, acgs=a_norm, t_ms=t, window_samples=win, waveform_coverage=cov,
        fallback_groups=list(fallback),
    )


def transform_external(features: CellTypeFeatures, waveforms, waveform_sr, acgs, acg_bin_size,
                       acg_lag, groups=None, per_group: bool | None = None,
                       apply_weights: bool = True) -> np.ndarray:
    """Put external units into the feature space of ``features`` (``classifyExternalUnits``).

    Same harmonisation (training window, ACG smoothing width and normalisation), then the group
    z-score of the training units is mirrored with the external units' own statistics per
    ``groups`` (default one group; ``per_group`` defaults to whether training used groups; without
    it missing values take the training mean), followed by the stored global statistics, column
    removal, scale and selection. Features can be non-finite for constant columns in external
    data: compare with the training matrix via :func:`finite_columns`.
    """
    p, st = features.params, features.stats
    W, _, cov, _, a = _raw_features(waveforms, waveform_sr, acgs, acg_bin_size, acg_lag, p, 0.0,
                                    window=features.window_samples)
    _check_coverage(cov, "transform_external")
    a_norm = normalize_acgs(smooth_acgs(a, features.acg_sigma_ms, p.acg_bin_size), p.acg_normalization)
    X = np.hstack([a_norm, W])
    if X.shape[1] != st.mu.size:
        raise ValueError(f"external data give {X.shape[1]} features, the training units have {st.mu.size}")
    missing = np.isnan(X)
    n = X.shape[0]
    do_group = st.group_normalised if per_group is None else per_group
    if do_group:
        g = np.zeros(n) if groups is None else np.asarray(groups).ravel()
        if g.size != n:
            raise ValueError("groups needs one label per external unit")
        keys = g.astype(str)
        for k in np.unique(keys):
            m = keys == k
            X[m] = _zscore_columns(X[m])[0]
        X[np.isnan(X)] = 0.0
    else:
        r, c = np.nonzero(missing)
        X[r, c] = st.mu[c]
    with np.errstate(invalid="ignore", divide="ignore"):
        X = (X - st.mu) / st.sigma
    X = X[:, ~st.nan_cols] / st.scale
    X = X[:, st.selection_mask]
    return _apply_weights(X, features.feature_names, p) if apply_weights else X


def finite_columns(*matrices: np.ndarray) -> np.ndarray:
    """Columns that are finite in every matrix (drop the rest from both populations)."""
    ok = np.ones(matrices[0].shape[1], bool)
    for M in matrices:
        ok &= np.isfinite(M).all(axis=0)
    return ok
