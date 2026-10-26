"""Helpers shared by feature families."""

from __future__ import annotations

import numpy as np

_EPS = float(np.finfo(float).eps)


def colon(start: float, step: float, stop: float) -> np.ndarray:
    """MATLAB ``start:step:stop`` (``step > 0``) with MATLAB's element values.

    The count is ``round((stop - start) / step)``, one less if that overshoots ``stop`` by more
    than ``2 * eps * max(|start|, |stop|)``; the last element is ``stop`` itself when it lies
    within that tolerance. The first half is ``start + k*step``, the second half ``last -
    k*step`` counted back from the last element, and for an even count the middle element is
    ``(start + last) / 2``. Values on bin edges therefore round as in MATLAB, not as
    ``k*step``. (MATLAB's middle element of an even count occasionally differs from this by
    one ulp; every other element is identical.)
    """
    tol = 2.0 * _EPS * max(abs(start), abs(stop))
    if start == np.floor(start) and step == 1:
        n = int(np.floor(stop) - start)
    elif start == np.floor(start) and step == np.floor(step):
        q = np.floor(start / step)
        n = int(np.floor((stop - (start - q * step)) / step) - q)
    else:
        n = int(np.round((stop - start) / step))
        if start + n * step - stop > tol:
            n -= 1
    if n < 0:
        return np.empty(0)
    last = start + n * step
    if last - stop > -tol:
        last = stop
    out = np.empty(n + 1)
    k = np.arange(n // 2 + 1)
    out[k] = start + k * step
    out[n - k] = last - k * step
    if n % 2 == 0:
        out[n // 2] = (start + last) / 2
    return out


def peak_waveforms(templates: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Reference channel, trough value and normalised waveform of each template.

    As MATLAB DeePhys ``runQC``: the reference channel holds the template's most negative
    sample; the waveform on it is divided by its maximum absolute value (an all-zero
    waveform stays zero). Templates without finite values get channel -1 and NaN.

    Parameters
    ----------
    templates
        ``[unit, sample, channel]``.

    Returns
    -------
    ref_channel [unit] (0-based), trough [unit], norm_wf [unit, sample]
    """
    t = np.asarray(templates, dtype=float)
    n_units, n_samples, _ = t.shape
    finite = np.isfinite(t.reshape(n_units, -1)).any(axis=1)
    # MATLAB min(..., [2 3], 'linear') returns the first minimum in column-major order
    # (sample fastest, then channel): search channel-major to match ties.
    cm = t.transpose(0, 2, 1).reshape(n_units, -1)
    cm = np.where(np.isfinite(cm), cm, np.inf)
    idx = np.argmin(cm, axis=1)
    ref = idx // n_samples
    trough = cm[np.arange(n_units), idx]
    wf = t[np.arange(n_units), :, ref]
    mx = np.max(np.abs(wf), axis=1)
    mx[mx == 0] = 1.0
    norm = wf / mx[:, None]
    ref = np.where(finite, ref, -1)
    trough = np.where(finite, trough, np.nan)
    norm[~finite] = np.nan
    return ref.astype(np.int64), trough, norm
