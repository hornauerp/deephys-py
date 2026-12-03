"""Half-recording templates written by the analyze stage (``templates_halves.npz``)."""

from __future__ import annotations

from typing import Any

import numpy as np


def load_halves(path, name: str) -> dict[str, Any]:
    """A ``templates_halves.npz`` as a dict (``templates``: units, samples, channels, 2;
    ``n_spikes``, ``unit_ids``, ``nbefore``, ``fs``, ``electrode_ids``, ``xy_um``), with
    ``name``."""
    with np.load(path, allow_pickle=False) as z:
        out = {k: z[k] for k in z.files}
    out["name"] = name
    return out


def usable(s: dict[str, Any], min_spikes: int) -> np.ndarray:
    """Units whose two half templates are finite and hold at least ``min_spikes`` spikes each."""
    t = s["templates"]
    finite = np.isfinite(t.reshape(t.shape[0], -1)).all(axis=1) if t.size else np.zeros(0, bool)
    return finite & (np.asarray(s["n_spikes"]).min(axis=1) >= min_spikes)
