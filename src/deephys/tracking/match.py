"""Template similarity of two units, the building block of unit tracking.

Two recordings of the same neurons can only be compared by their templates: the cosine
similarity of the two templates on the electrodes near the unit's soma (largest peak-to-peak
electrode), in a common window around the alignment sample of each, at the best lag within
``max_lag`` samples. :mod:`deephys.tracking.template` adds candidates, a null threshold and a
one-to-one assignment.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class MatchParams:
    """Template matching settings (``tracking.template`` overrides them)."""

    max_soma_distance_um: float = 35.0  # candidate pairs: somata at most this far apart
    radius_um: float = 100.0  # electrodes within this distance of the soma are compared
    max_lag: int = 2  # samples
    window_ms: tuple[float, float] = (0.5, 1.0)  # before / after the alignment sample
    min_score: float = 0.6  # the threshold is at least this ...
    null_quantile: float = 0.95  # ... and at least this quantile of neighbouring units' scores
    max_log2_amplitude_ratio: float = 1.0  # soma amplitudes differ at most by a factor of 2


def _window(T: np.ndarray, nbefore: int, n_pre: int, n_post: int, lag: int = 0) -> np.ndarray:
    """Samples nbefore + lag - n_pre .. nbefore + lag + n_post (zero-padded at the edges)."""
    out = np.zeros((n_pre + n_post + 1,) + T.shape[1:], np.float64)
    start = nbefore + lag - n_pre
    for i in range(out.shape[0]):
        j = start + i
        if 0 <= j < T.shape[0]:
            out[i] = T[j]
    return out


def _cosine(a: np.ndarray, b: np.ndarray) -> float:
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    return float(a.ravel() @ b.ravel() / (na * nb)) if na > 0 and nb > 0 else np.nan


def template_score(first: np.ndarray, first_nbefore: int, second: np.ndarray,
                   second_nbefore: int, channels: np.ndarray, n_pre: int, n_post: int,
                   max_lag: int) -> float:
    """Best cosine similarity over lags of two templates (samples, channels) on ``channels``
    (columns of both arrays; columns with NaN in ``second`` must be excluded beforehand)."""
    if not len(channels):
        return np.nan
    a = _window(first[:, channels], first_nbefore, n_pre, n_post)
    best = np.nan
    for lag in range(-max_lag, max_lag + 1):
        b = _window(second[:, channels], second_nbefore, n_pre, n_post, lag)
        s = _cosine(a, b)
        if np.isfinite(s) and not s <= best:
            best = s
    return best


def _soma_columns(T: np.ndarray) -> np.ndarray:
    return np.argmax(np.nan_to_num(T).max(axis=1) - np.nan_to_num(T).min(axis=1), axis=1)


def _trough(T: np.ndarray, col: int) -> float:
    return float(-np.nanmin(T[:, col]))
