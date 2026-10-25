"""Helpers shared by feature families."""

from __future__ import annotations

import numpy as np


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
