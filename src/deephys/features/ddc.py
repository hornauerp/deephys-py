"""Feature family ``ddc``: derivative cross-correlation (DDC) directed connectivity.

Port of MATLAB DeePhys ``computeConnectivityDDC``. Activity is binned to a binary
(bins x units) matrix V and ``DDC = cov(dV, V) / cov(ReLU(V - threshold), V)``, with dV the
central difference of V padded by its column means (matrix right division). Links are
significant when ``|DDC|`` exceeds the percentile of ``|DDC|`` over surrogates in which every
unit's binned activity is circularly shifted independently.
"""

from __future__ import annotations

import warnings

import numpy as np
import scipy.sparse as sp

from ..pipeline.rng import make_rng
from .registry import ArrayFeature, FamilyParams, FamilyResult, FeatureContext, register


class DDCParams(FamilyParams):
    """Parameters of the ``ddc`` family (MATLAB ``Parameters.DDC``)."""

    bin_size: float = 0.001
    threshold: float = 0.0
    n_surrogates: int = 100
    percentile: float = 95.0


def _round_half_away(x: np.ndarray) -> np.ndarray:
    return np.sign(x) * np.floor(np.abs(x) + 0.5)


def _bin_activity(times: np.ndarray, units: np.ndarray, duration: float, bin_size: float,
                  n_units: int) -> tuple[np.ndarray, np.ndarray, int]:
    """Occupied (bin, unit) pairs, 0-based and unique, and the number of bins."""
    n_bins = int(np.ceil(duration / bin_size))
    bins = np.clip(_round_half_away(np.asarray(times, float) / bin_size) + 1, 1, n_bins)
    key = np.unique((bins.astype(np.int64) - 1) * n_units + np.asarray(units, dtype=np.int64))
    return key // n_units, key % n_units, n_bins


def _rcond1(b: np.ndarray) -> float:
    try:
        c = np.linalg.norm(b, 1) * np.linalg.norm(np.linalg.inv(b), 1)
    except np.linalg.LinAlgError:
        return 0.0
    return 0.0 if not np.isfinite(c) or c == 0 else 1.0 / c


def _ddc_core(rows: np.ndarray, cols: np.ndarray, n_bins: int, n_units: int,
              relu_threshold: float) -> np.ndarray:
    """DDC matrix of the binary activity with ones at (rows, cols); NaN if ill-conditioned."""
    n, k = n_bins, n_units
    v = sp.csr_matrix((np.ones(rows.size), (rows, cols)), shape=(n, k))
    mv = np.asarray(v.sum(axis=0)).ravel() / n
    cvv = (v.T @ v).toarray() - n * np.outer(mv, mv)
    cvv /= n - 1
    b = cvv if relu_threshold < 0 else max(1 - relu_threshold, 0) * cvv
    dv = (v[2:] - v[:-2]) * 0.5
    mdv = np.asarray(dv.sum(axis=0)).ravel() / (n - 2)
    ends = np.asarray((v[0] + v[n - 1]).todense()).ravel()
    s = (dv.T @ v[1:-1]).toarray() + np.outer(mdv, ends)
    dcov = (s - n * np.outer(mdv, mv)) / (n - 1)
    if _rcond1(b) < 1e-10:
        return np.full((k, k), np.nan)
    return np.linalg.solve(b.T, dcov.T).T  # dcov / b


def _surrogate_threshold(rows: np.ndarray, cols: np.ndarray, n_bins: int, n_units: int,
                         relu_threshold: float, shifts: np.ndarray, percentile: float) -> np.ndarray:
    """Per-link percentile of |DDC| over surrogates; ``shifts`` is (n_surrogates, n_units)."""
    mats = np.empty((shifts.shape[0], n_units, n_units))
    for s, sh in enumerate(shifts):
        mats[s] = _ddc_core((rows + sh[cols]) % n_bins, cols, n_bins, n_units, relu_threshold)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # all-NaN links
        return np.nanpercentile(np.abs(mats), percentile, axis=0, method="hazen")


def ddc_connectivity(times: np.ndarray, units: np.ndarray, n_units: int, duration: float,
                     p: DDCParams, rng: np.random.Generator) -> dict:
    """The MATLAB ``connectivity`` struct (``wd``, ``wd_sig``, ``bd``, ``threshold``)."""
    zeros = np.zeros((n_units, n_units))
    if n_units < 2 or int(np.ceil(duration / p.bin_size)) < 4:
        return {"wd": zeros, "wd_sig": zeros.copy(), "bd": zeros.copy(),
                "threshold": np.full((n_units, n_units), np.nan), "directed": True}
    rows, cols, n_bins = _bin_activity(times, units, duration, p.bin_size, n_units)
    wd = _ddc_core(rows, cols, n_bins, n_units, p.threshold)
    np.fill_diagonal(wd, 0)
    if np.all(np.isnan(wd[~np.eye(n_units, dtype=bool)])):  # MATLAB tests the zeroed diagonal too, so never fires
        return {"wd": wd, "wd_sig": zeros, "bd": zeros.copy(),
                "threshold": np.full((n_units, n_units), np.nan), "directed": True}
    shifts = rng.integers(1, n_bins + 1, size=(p.n_surrogates, n_units))
    thr = _surrogate_threshold(rows, cols, n_bins, n_units, p.threshold, shifts, p.percentile)
    with np.errstate(invalid="ignore"):
        bd = (np.abs(wd) > thr).astype(float)
    np.fill_diagonal(bd, 0)
    return {"wd": wd, "wd_sig": wd * bd,
            "bd": bd, "threshold": thr, "directed": True}


@register("ddc", "1", DDCParams, level=["network"])
def ddc(ctx: FeatureContext, p: DDCParams) -> FamilyResult:
    """DDC directed connectivity with a circular-shift surrogate test."""
    times, units = ctx.sorted_spikes()
    n = len(ctx.unit_ids)
    conn = ddc_connectivity(times, units, n, ctx.duration, p, make_rng(ctx.seed, "ddc"))
    coords = np.asarray(ctx.unit_ids)
    return FamilyResult(
        network={}, extra={"connectivity": conn},
        arrays={"ddc_wd_sig": ArrayFeature(conn["wd_sig"], coords),
                "ddc_bd": ArrayFeature(conn["bd"], coords)})
