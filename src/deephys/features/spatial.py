"""Spatial feature family (MATLAB ``computeSpatialFeatures``, ``computeSpatialConnectivityFeatures``,
``computeSpatialBurstFeatures``, ``computeSpatialEIBalance``).

Unit positions are the locations of the reference channels (the channel of each template's
trough). The family is label free; the functions that take cell-type labels (1 excitatory,
2 inhibitory, NaN unclassified) are plain functions with the labels as an argument. As in
MATLAB DeePhys, the E/I-stratified columns exist only with labels (``is_label_column``).
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from scipy.spatial import ConvexHull
from scipy.spatial.distance import pdist, squareform
from scipy.stats import f as f_dist
from scipy.stats import spearmanr

from .activity import _colon
from .common import peak_waveforms
from .registry import FamilyParams, FamilyResult, FeatureContext, register

log = logging.getLogger(__name__)

_EPS = np.finfo(float).eps

# Label-free columns, in MATLAB order
SPATIAL_NETWORK_COLUMNS = (
    "ConvexHullArea", "ChipCoverage", "MeanPairwiseDistance", "CentroidSpread",
    "SpatialFRMoransI", "CenterPeripheryFR_ratio", "SpatialDecayTau", "DistanceFCCorrelation",
    "BurstOriginDispersion", "MeanBurstPropagationSpeed")
RIPLEY_COLUMNS = ("RipleysL_max", "ClusterScale")
SPATIAL_UNIT_COLUMNS = ("DistFromCentroid", "MeanFC_NearNeighbors")
_LABEL_SUFFIXES = ("_E", "_I", "_EE", "_II", "_EI")
_LABEL_COLUMNS = ("SpatialMixingIndex", "FractionExcNN", "FractionInhNN", "BurstOriginExcFraction",
                  "SpatialEIVariability", "SpatialEIMoransI")


class SpatialParams(FamilyParams):
    """Parameters of the ``spatial`` family (MATLAB ``Parameters.SpatialFeatures``)."""

    nn_k: int = 5  # nearest neighbours for the composition and per-unit coupling features
    ripley_enable: bool = False  # Ripley's L (needs >= 10 units)
    ripley_max_radius_um: float = 500.0
    ripley_n_bins: int = 50
    burst_min_units_for_wavefront: int = 5
    kernel_bandwidth_um: float = 100.0  # E/I balance map (labelled function only)
    grid_spacing_um: float = 50.0


# --------------------------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------------------------

def is_label_column(name: str) -> bool:
    """Whether a spatial column needs cell-type labels (MATLAB ``dropLabelColumns``)."""
    return name.endswith(_LABEL_SUFFIXES) or name in _LABEL_COLUMNS


def _hull_area(xy: np.ndarray) -> float:
    xy = np.asarray(xy, dtype=float)
    if xy.shape[0] < 3 or not np.isfinite(xy).all():
        return np.nan
    try:
        return float(ConvexHull(xy).volume)  # 2-D: area
    except Exception:  # collinear or coincident points
        return np.nan


def _mean(x) -> float:
    """MATLAB ``mean(x, 'omitnan')``: NaN for an empty selection."""
    x = np.asarray(x, dtype=float)
    x = x[~np.isnan(x)]
    return float(x.mean()) if x.size else np.nan


def _dist(xy: np.ndarray) -> np.ndarray:
    return squareform(pdist(xy)) if len(xy) > 1 else np.zeros((len(xy), len(xy)))


def _upper(n: int) -> np.ndarray:
    return np.triu(np.ones((n, n), dtype=bool), 1)


def moransi(x: np.ndarray, W: np.ndarray) -> float:
    """Moran's I (MATLAB ``moransI`` helper); NaN with fewer than 4 valid values."""
    x = np.asarray(x, dtype=float).ravel()
    valid = ~np.isnan(x)
    if valid.sum() < 4:
        return np.nan
    Wv = W[np.ix_(valid, valid)]
    z = x[valid] - x[valid].mean()
    s0 = Wv.sum()
    if s0 == 0:
        return np.nan
    with np.errstate(all="ignore"):
        return float(valid.sum() / s0 * (z @ (Wv @ z)) / (z @ z))


def _safe_ratio(numer: float, denom: float) -> float:
    return np.nan if np.isnan(denom) or denom == 0 else float(numer / denom)


def _stable_order(row: np.ndarray) -> np.ndarray:
    return np.argsort(row, kind="stable")  # MATLAB sort is stable


# --------------------------------------------------------------------------------------------
# computeSpatialFeatures
# --------------------------------------------------------------------------------------------

def ripleys_l(xy: np.ndarray, study_area: float, max_radius: float = 500.0,
              n_bins: int = 50) -> tuple[float, float]:
    """Largest absolute deviation of Ripley's L(r) from 0 and the radius where it occurs.

    MATLAB ``computeRipleysK`` without the surrogate envelope (not used for the summary).
    """
    n = len(xy)
    r = np.linspace(0, max_radius, n_bins + 1)[1:]
    D = _dist(xy)
    np.fill_diagonal(D, np.inf)
    counts = np.array([(D <= ri).sum() for ri in r], dtype=float)
    L = np.sqrt(study_area / n ** 2 * counts / np.pi) - r
    a = np.abs(L)
    if np.isnan(a).all():
        return np.nan, float(r[0])
    k = int(np.nanargmax(a))
    return float(a[k]), float(r[k])


def spatial_features(xy: np.ndarray, all_xy: np.ndarray, labels: np.ndarray | None = None,
                     firing_rate: np.ndarray | None = None, nn_k: int = 5,
                     ripley_enable: bool = False, ripley_max_radius: float = 500.0,
                     ripley_n_bins: int = 50) -> tuple[dict[str, float], pd.DataFrame]:
    """Spread, nearest-neighbour composition and firing-rate gradient (``computeSpatialFeatures``).

    ``xy``: unit positions [unit, 2]; ``all_xy``: all electrode positions (chip coverage);
    ``labels``: optional cell-type labels per unit; ``firing_rate``: optional [unit].
    Returns the network features (stratified columns NaN without labels) and a per-unit
    frame with FractionExcNN, FractionInhNN and DistFromCentroid. With fewer than two units
    the network features are empty, as in MATLAB.
    """
    xy = np.asarray(xy, dtype=float).reshape(-1, 2)
    n = len(xy)
    unit = pd.DataFrame({"FractionExcNN": np.full(n, np.nan), "FractionInhNN": np.full(n, np.nan),
                         "DistFromCentroid": np.full(n, np.nan)})
    if n < 2:
        return {}, unit
    labels = None if labels is None else np.asarray(labels, dtype=float).ravel()
    has_labels = labels is not None and labels.size == n and bool(np.any(~np.isnan(labels)))
    exc = np.flatnonzero(labels == 1) if has_labels else np.empty(0, dtype=int)
    inh = np.flatnonzero(labels == 2) if has_labels else np.empty(0, dtype=int)

    nw: dict[str, float] = {}
    D = _dist(xy)
    centroid = xy.mean(axis=0)
    dist_c = np.sqrt(((xy - centroid) ** 2).sum(axis=1))

    # A. spread
    area = _hull_area(xy)
    nw["ConvexHullArea"] = area
    nw["ChipCoverage"] = area / max(_hull_area(all_xy), _EPS)
    nw["MeanPairwiseDistance"] = _mean(D[_upper(n)])
    nw["CentroidSpread"] = _mean(dist_c)
    nw["ConvexHullArea_E"] = _hull_area(xy[exc]) if exc.size >= 3 else np.nan
    nw["ConvexHullArea_I"] = _hull_area(xy[inh]) if inh.size >= 3 else np.nan
    for name, rows, cols, tri in (("EE", exc, exc, True), ("II", inh, inh, True),
                                  ("EI", exc, inh, False)):
        if rows.size == 0 or cols.size == 0:
            nw[f"MeanPairwiseDistance_{name}"] = np.nan
            continue
        sub = D[np.ix_(rows, cols)]
        sub = sub[_upper(len(rows))] if tri else sub.ravel()
        nw[f"MeanPairwiseDistance_{name}"] = _mean(sub)
    for name, idx in (("E", exc), ("I", inh)):
        if idx.size < 2:
            nw[f"CentroidSpread_{name}"] = np.nan
        else:
            sub = xy[idx]
            nw[f"CentroidSpread_{name}"] = _mean(np.sqrt(((sub - sub.mean(axis=0)) ** 2).sum(axis=1)))

    # B. nearest-neighbour composition
    if has_labels and n >= nn_k + 1:
        nn, (fe, fi) = _nn_composition(xy, labels, exc, inh, nn_k)
        nw.update(nn)
        unit["FractionExcNN"] = fe
        unit["FractionInhNN"] = fi
    else:
        nw.update({"SpatialMixingIndex": np.nan, "MeanFractionExcNN_E": np.nan,
                   "MeanFractionExcNN_I": np.nan})

    # E. firing-rate gradient
    unit["DistFromCentroid"] = dist_c
    if firing_rate is not None:
        nw.update(_fr_gradient(np.asarray(firing_rate, dtype=float), xy, dist_c, exc, inh))

    # G. Ripley's L
    if ripley_enable and n >= 10:
        nw["RipleysL_max"], nw["ClusterScale"] = ripleys_l(xy, area, ripley_max_radius, ripley_n_bins)
        for name, idx in (("E", exc), ("I", inh)):
            if idx.size >= 10:
                nw[f"RipleysL_max_{name}"], nw[f"ClusterScale_{name}"] = ripleys_l(
                    xy[idx], area, ripley_max_radius, ripley_n_bins)
            else:
                nw[f"RipleysL_max_{name}"] = nw[f"ClusterScale_{name}"] = np.nan
    return nw, unit


def _nn_composition(xy, labels, exc, inh, k):
    n = len(xy)
    D = _dist(xy)
    np.fill_diagonal(D, np.inf)
    fe = np.full(n, np.nan)
    fi = np.full(n, np.nan)
    for u in range(n):
        nl = labels[_stable_order(D[u])[:k]]
        ok = ~np.isnan(nl)
        if ok.sum() == 0:
            continue
        fe[u] = (nl[ok] == 1).sum() / ok.sum()
        fi[u] = (nl[ok] == 2).sum() / ok.sum()
    nw = {"SpatialMixingIndex": np.nan, "MeanFractionExcNN_E": np.nan, "MeanFractionExcNN_I": np.nan}
    labeled = ~np.isnan(labels)
    if labeled.any():
        like = np.where(labels == 1, fe, fi)
        unlike = 1 - like[labeled]
        n_e, n_i = (labels == 1).sum(), (labels == 2).sum()
        n_l = n_e + n_i
        # Relative to random labels of the same composition: 2 nE nI / (n (n - 1))
        expected = 2 * n_e * n_i / max(n_l * (n_l - 1), 1)
        if expected > 0:
            nw["SpatialMixingIndex"] = _mean(unlike) / expected
    if exc.size:
        nw["MeanFractionExcNN_E"] = _mean(fe[exc])
    if inh.size:
        nw["MeanFractionExcNN_I"] = _mean(fe[inh])
    return nw, (fe, fi)


def _fr_gradient(fr, xy, dist_c, exc, inh):
    # Moran's I of log10 rate with inverse-distance weights. Units on the same electrode get
    # the weight of half the smallest non-zero distance.
    D = _dist(xy)
    np.fill_diagonal(D, np.inf)
    pos = D[D > 0]
    if pos.size:
        D[D == 0] = pos.min() / 2
    with np.errstate(divide="ignore"):
        W = 1.0 / D
    W[np.isinf(W)] = 0.0
    with np.errstate(divide="ignore", invalid="ignore"):
        log_fr = np.log10(fr)
    log_fr[~(fr > 0)] = np.nan
    nw = {"SpatialFRMoransI": moransi(log_fr, W)}

    med = np.median(dist_c)
    center = dist_c <= med
    periph = dist_c > med
    nw["CenterPeripheryFR_ratio"] = _safe_ratio(_mean(fr[center]), _mean(fr[periph]))
    for name, idx in (("E", exc), ("I", inh)):
        key = f"CenterPeripheryFR_ratio_{name}"
        nw[key] = np.nan
        if idx.size:
            c = np.intersect1d(idx, np.flatnonzero(center))
            p = np.intersect1d(idx, np.flatnonzero(periph))
            nw[key] = _safe_ratio(_mean(fr[c]), _mean(fr[p]))
    return nw


# --------------------------------------------------------------------------------------------
# computeSpatialConnectivityFeatures
# --------------------------------------------------------------------------------------------

def _profile_sse(log_tau: float, d: np.ndarray, w: np.ndarray) -> tuple[float, float]:
    X = np.column_stack([np.exp(-d / np.exp(log_tau)), np.ones_like(d)])
    b = np.linalg.lstsq(X, w, rcond=None)[0]
    return float(((w - X @ b) ** 2).sum()), float(b[0])


def fit_exp_decay(d: np.ndarray, w: np.ndarray) -> float:
    """Decay length tau of the least-squares fit ``w = a exp(-d/tau) + c`` (MATLAB ``fitExpDecay``).

    Profile search over log tau between the smallest and largest distance. NaN when the
    coupling does not decay (a <= 0), the decay does not beat a constant (F-test p >= 0.05)
    or tau reaches either end of the measured distances.
    """
    d = np.asarray(d, dtype=float).ravel()
    w = np.asarray(w, dtype=float).ravel()
    if d.size < 4 or np.ptp(d) == 0:
        return np.nan
    lo, hi = np.log(max(d.min(), _EPS)), np.log(d.max())
    grid = np.linspace(lo, hi, 60)
    s = np.array([_profile_sse(g, d, w)[0] for g in grid])
    k = int(np.argmin(s))
    res = minimize_scalar(lambda lt: _profile_sse(lt, d, w)[0], method="bounded",
                          bounds=(grid[max(k - 1, 0)], grid[min(k + 1, len(grid) - 1)]),
                          options={"xatol": 1e-4})
    lt = float(res.x)
    tol = 1e-3 * (hi - lo)
    if lt >= hi - tol or lt <= lo + tol:
        return np.nan
    s1, a = _profile_sse(lt, d, w)
    n = w.size
    s0 = ((w - w.mean()) ** 2).sum()
    if n <= 3 or s1 <= 0:
        return np.nan
    p = f_dist.sf(((s0 - s1) / 2) / (s1 / (n - 3)), 2, n - 3)
    return float(np.exp(lt)) if a > 0 and p < 0.05 else np.nan


def _pair_decay(D, W, rows, cols, tri):
    if rows.size == 0 or cols.size == 0:
        return np.nan
    d = D[np.ix_(rows, cols)]
    w = W[np.ix_(rows, cols)]
    if tri and np.array_equal(rows, cols):
        m = _upper(len(rows))
        d, w = d[m], w[m]
    else:
        d, w = d.ravel(), w.ravel()
    ok = ~np.isnan(w) & ~np.isnan(d) & (d > 0)
    return fit_exp_decay(d[ok], w[ok]) if ok.sum() >= 5 else np.nan


def spatial_connectivity_features(xy: np.ndarray, wu: np.ndarray | None,
                                  labels: np.ndarray | None = None,
                                  nn_k: int = 5) -> tuple[dict[str, float], np.ndarray]:
    """Distance dependence of STTC coupling (``computeSpatialConnectivityFeatures``).

    ``wu``: weighted undirected STTC matrix [unit, unit]. Returns SpatialDecayTau (+ _EE, _II,
    _EI with labels), DistanceFCCorrelation and the per-unit mean coupling with the ``nn_k``
    nearest units (MeanFC_NearNeighbors).
    """
    xy = np.asarray(xy, dtype=float).reshape(-1, 2)
    n = len(xy)
    nw = {"SpatialDecayTau": np.nan, "SpatialDecayTau_EE": np.nan, "SpatialDecayTau_II": np.nan,
          "SpatialDecayTau_EI": np.nan, "DistanceFCCorrelation": np.nan}
    nn = np.full(n, np.nan)
    wu = None if wu is None else np.asarray(wu, dtype=float)
    if wu is None or wu.size == 0 or wu.shape[0] != n:
        return nw, nn
    D = _dist(xy)
    m = _upper(n)
    d, w = D[m], wu[m]
    ok = ~np.isnan(w) & ~np.isnan(d) & (d > 0)
    if ok.sum() >= 5:
        dd, ww = d[ok], w[ok]
        if np.ptp(dd) > 0 and np.ptp(ww) > 0:
            nw["DistanceFCCorrelation"] = float(np.corrcoef(dd, ww)[0, 1])
        nw["SpatialDecayTau"] = fit_exp_decay(dd, ww)
    if labels is not None and np.asarray(labels).size == n:
        lab = np.asarray(labels, dtype=float).ravel()
        exc, inh = np.flatnonzero(lab == 1), np.flatnonzero(lab == 2)
        nw["SpatialDecayTau_EE"] = _pair_decay(D, wu, exc, exc, True)
        nw["SpatialDecayTau_II"] = _pair_decay(D, wu, inh, inh, True)
        nw["SpatialDecayTau_EI"] = _pair_decay(D, wu, exc, inh, False)
    Dn = D.copy()
    np.fill_diagonal(Dn, np.inf)
    k = min(nn_k, n - 1)
    for u in range(n):
        nn[u] = _mean(wu[u, _stable_order(Dn[u])[:k]])
    return nw, nn


# --------------------------------------------------------------------------------------------
# computeSpatialBurstFeatures
# --------------------------------------------------------------------------------------------

def spatial_burst_features(xy: np.ndarray, unit_spikes: list[np.ndarray], t_start, t_end,
                           labels: np.ndarray | None = None,
                           min_units: int = 5) -> dict[str, float]:
    """Origin dispersion and propagation speed of network bursts (``computeSpatialBurstFeatures``).

    ``unit_spikes``: spike times per unit (rows of ``xy``). The origin of a burst is the unit
    with the earliest first spike. The speed (um/ms) is 1 / median latency-distance slope over
    bursts, reported only with a significant positive latency gradient (Spearman, p < 0.05,
    pooled over bursts). BurstOriginExcFraction needs ``labels``.
    """
    nw = {"BurstOriginDispersion": np.nan, "MeanBurstPropagationSpeed": np.nan,
          "BurstOriginExcFraction": np.nan}
    xy = np.asarray(xy, dtype=float).reshape(-1, 2)
    t_start = np.asarray(t_start, dtype=float).ravel()
    t_end = np.asarray(t_end, dtype=float).ravel()
    n_units, n_bursts = len(xy), t_start.size
    if n_bursts == 0 or n_units < min_units:
        return nw
    lab = None if labels is None else np.asarray(labels, dtype=float).ravel()
    has_labels = lab is not None and lab.size == n_units

    origin = np.full((n_bursts, 2), np.nan)
    slopes = np.full(n_bursts, np.nan)
    pooled: list[np.ndarray] = []
    origin_exc = np.full(n_bursts, np.nan)
    for b in range(n_bursts):
        t0, t1 = t_start[b], t_end[b]
        first = np.full(n_units, np.nan)
        for u in range(n_units):
            st = unit_spikes[u]
            inb = st[(st >= t0) & (st <= t1)]
            if inb.size:
                first[u] = inb.min() - t0
        part = np.flatnonzero(~np.isnan(first))
        if part.size < min_units:
            continue
        ou = int(np.nanargmin(first))
        origin[b] = xy[ou]
        if has_labels and not np.isnan(lab[ou]):
            origin_exc[b] = float(lab[ou] == 1)
        dists = np.sqrt(((xy[part] - origin[b]) ** 2).sum(axis=1))
        lats = first[part]
        moving = dists > 0
        if moving.sum() < 3:
            continue
        slopes[b] = np.polyfit(dists[moving], lats[moving] * 1000, 1)[0]  # ms per um
        pooled.append(np.column_stack([dists[moving], lats[moving]]))

    valid = ~np.isnan(origin).any(axis=1)
    if valid.sum() >= 2:
        c = origin[valid].mean(axis=0)
        nw["BurstOriginDispersion"] = float(np.sqrt(((origin[valid] - c) ** 2).sum(axis=1)).mean())

    med = np.nanmedian(slopes) if (~np.isnan(slopes)).any() else np.nan
    P = np.vstack(pooled) if pooled else np.empty((0, 2))
    if not np.isnan(med) and med > 0 and P.shape[0] >= 5:
        with np.errstate(all="ignore"):
            rho, p = spearmanr(P[:, 0], P[:, 1])
        if rho > 0 and p < 0.05:
            nw["MeanBurstPropagationSpeed"] = float(1 / med)

    ok = ~np.isnan(origin_exc)
    if ok.any():
        nw["BurstOriginExcFraction"] = float(origin_exc[ok].sum() / ok.sum())
    return nw


# --------------------------------------------------------------------------------------------
# computeSpatialEIBalance (needs labels)
# --------------------------------------------------------------------------------------------

def spatial_ei_balance(xy: np.ndarray, labels: np.ndarray, kernel_bandwidth: float = 100.0,
                       grid_spacing: float = 50.0) -> tuple[dict[str, float], dict]:
    """Spatial variability and autocorrelation of the E/I balance (``computeSpatialEIBalance``).

    SpatialEIVariability: SD of the kernel-smoothed local excitatory fraction over a grid.
    SpatialEIMoransI: Moran's I of the labels (inhibitory = 1), inverse-distance weights
    between units, units on one electrode excluded. Returns the features and the map
    (``grid_x``, ``grid_y``, ``exc_fraction`` as [y, x] arrays, ``unit_xy``, ``unit_labels``).
    """
    nw = {"SpatialEIVariability": np.nan, "SpatialEIMoransI": np.nan}
    viz: dict = {}
    xy = np.asarray(xy, dtype=float).reshape(-1, 2)
    lab = np.asarray(labels, dtype=float).ravel()
    exc, inh = lab == 1, lab == 2
    if exc.sum() < 2 or inh.sum() < 2:
        return nw, viz
    gx = _colon(xy[:, 0].min(), grid_spacing, xy[:, 0].max())
    gy = _colon(xy[:, 1].min(), grid_spacing, xy[:, 1].max())
    if gx.size < 2 or gy.size < 2:
        return nw, viz
    GX, GY = np.meshgrid(gx, gy)
    pts = np.column_stack([GX.ravel(order="F"), GY.ravel(order="F")])
    d2 = ((xy[None, :, :] - pts[:, None, :]) ** 2).sum(axis=2)
    w = np.exp(-d2 / (2 * kernel_bandwidth ** 2))
    ed, idn = (w * exc).sum(axis=1), (w * inh).sum(axis=1)
    tot = ed + idn
    ok = tot > 1e-6
    frac = np.full(len(pts), np.nan)
    frac[ok] = ed[ok] / tot[ok]
    vals = frac[ok]
    nw["SpatialEIVariability"] = (float(vals.std(ddof=1)) if vals.size > 1
                                  else (0.0 if vals.size else np.nan))

    cls = exc | inh
    D = _dist(xy[cls])
    with np.errstate(divide="ignore"):
        W = 1.0 / D
    W[~np.isfinite(W)] = 0.0
    nw["SpatialEIMoransI"] = moransi(inh[cls].astype(float), W)
    viz = {"grid_x": GX, "grid_y": GY, "exc_fraction": frac.reshape(GX.shape, order="F"),
           "unit_xy": xy, "unit_labels": lab}
    return nw, viz


# --------------------------------------------------------------------------------------------
# Family
# --------------------------------------------------------------------------------------------

def _unit_positions(ctx: FeatureContext) -> np.ndarray | None:
    if ctx.channel_locations is None or ctx.templates_raw is None:
        return None
    ref, _, _ = peak_waveforms(ctx.templates_raw)
    loc = np.asarray(ctx.channel_locations, dtype=float)
    xy = np.full((len(ref), 2), np.nan)
    ok = (ref >= 0) & (ref < len(loc))
    xy[ok] = loc[ref[ok]]
    return xy


@register("spatial", "1", SpatialParams, level=["unit", "network"],
          depends_on=["activity", "bursts", "sttc"])
def spatial(ctx: FeatureContext, p: SpatialParams) -> FamilyResult:
    """Unit spread on the chip, firing-rate gradient, distance dependence of STTC, burst propagation."""
    xy = _unit_positions(ctx)
    idx = pd.Index(np.asarray(ctx.unit_ids), name="unit_id")
    if xy is None:
        log.warning("spatial: no electrode locations or templates, skipping spatial features")
        return FamilyResult(unit=pd.DataFrame(index=idx), extra={"skipped": "no electrode locations"})

    act = ctx.results.get("activity")
    fr = None
    if act is not None and act.unit is not None and "FiringRate" in act.unit:
        fr = act.unit["FiringRate"].reindex(idx).to_numpy(float)
    nw, unit = spatial_features(xy, ctx.channel_locations, None, fr, p.nn_k, p.ripley_enable,
                                p.ripley_max_radius_um, p.ripley_n_bins)

    sttc = ctx.results.get("sttc")
    conn = (sttc.extra.get("connectivity") if sttc is not None else None) or {}
    c_nw, nn = spatial_connectivity_features(xy, conn.get("wu"), None, p.nn_k)
    nw.update(c_nw)

    bres = ctx.results.get("bursts")
    tab = bres.extra.get("bursts") if bres is not None else None
    t0 = np.empty(0) if tab is None else np.asarray(tab["T_start"], dtype=float)
    t1 = np.empty(0) if tab is None else np.asarray(tab["T_end"], dtype=float)
    trains = [np.asarray(ctx.spike_times.get(int(u), np.empty(0)), dtype=float) for u in ctx.unit_ids]
    nw.update(spatial_burst_features(xy, trains, t0, t1, None, p.burst_min_units_for_wavefront))

    # Fixed columns, NaN where a feature is undefined (MATLAB writes the burst columns for
    # every recording; the others only when computable)
    columns = list(SPATIAL_NETWORK_COLUMNS) + (list(RIPLEY_COLUMNS) if p.ripley_enable else [])
    network = {c: float(nw.get(c, np.nan)) for c in columns}
    unit_out = pd.DataFrame({"DistFromCentroid": unit["DistFromCentroid"].to_numpy(float),
                             "MeanFC_NearNeighbors": nn}, index=idx)
    return FamilyResult(unit=unit_out, network=network)
