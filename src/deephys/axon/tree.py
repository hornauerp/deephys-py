"""Conduction velocity along the reconstructed axon of a scan footprint (axon_tracking).

A regression of distance from the soma against latency over all signal electrodes has no slope
on real footprints: most signal electrodes are scattered and not on the axon. Here the footprint
is reconstructed as a tree (``axon_tracking.graph_reconstruction.reconstruct``), and the velocity
is the slope of latency on the distance along the tree (``axon_tracking.features``).

Columns:

- ``AxonTreeCable``: total length of the tree (mm).
- ``AxonConductionDelay``: latency of the tip furthest along the tree minus the root's (ms).
- ``AxonSlowness``: the slope of latency on path distance (ms/mm). Average it, or log velocity,
  across units rather than velocity: it stays finite for nearly flat latencies.
- ``AxonConductionVelocity``: 1 / slowness (m/s).
- ``ScanTreeResidualSD``: SD of the latencies about that fit (ms).
- ``ScanTipCensoredShare``: share of tips that reach the end of the template window.

Slowness and velocity are reported only for trees of at least ``velocity_min_cable_mm`` and
``velocity_min_delay_ms`` (1 ms, 10 samples at 10 kHz). Below a span of about 1 ms the slowness
of a unit differs strongly between halves of its spikes and from simulated ground truth; above it
the error per unit is still about 15-45 %, so compare groups rather than single units.

The reconstruction settings (``TREE_PARAMS``) are those adopted for iPSC-derived cultures. They are
provisional and may change as the reconstruction is developed further, so the tree is off by
default (``scans.footprint.velocity: tree`` turns it on). On simulated ground truth
this velocity ranks units only moderately well, so treat it as plausible rather than validated.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from .match import N_COLS

N_ROWS = 120

#: Keyword arguments of ``graph_reconstruction.reconstruct``. Arguments not listed keep their defaults.
TREE_PARAMS: dict[str, Any] = {
    "z_min": 2.5, "z_strong": 6.0, "latency_sd_ms": 0.05, "max_ratio": math.inf, "max_coverage": 0.75,
    "bridge_um": 300.0, "min_root_velocity": None, "length_penalty": 0.1, "ridge_refine": True,
    "max_edge_um": 150.0, "min_spur_nodes": "auto", "max_halfwidth_ms": 0.5, "smooth_paths_um": 20.0,
    "bridge_clear_um": 17.5, "trim_tips_tree_rel": 0.75}

TREE_COLUMNS = ("AxonTreeCable", "AxonConductionDelay", "AxonSlowness", "AxonConductionVelocity")
TREE_QC_COLUMNS = ("ScanTreeResidualSD", "ScanTipCensoredShare")


def tree_params(overrides: dict[str, Any] | None = None) -> dict[str, Any]:
    """``TREE_PARAMS`` with ``overrides``. The strings "inf" and "-inf" are read as infinities."""
    out = dict(TREE_PARAMS)
    for k, v in (overrides or {}).items():
        out[k] = float(v) if isinstance(v, str) and v in ("inf", "-inf") else v
    return out


def tree_params_identity(overrides: dict[str, Any] | None = None) -> dict[str, Any]:
    """The resolved settings in a JSON-safe form, with infinities written as strings."""
    return {k: (str(v) if isinstance(v, float) and math.isinf(v) else v)
            for k, v in sorted(tree_params(overrides).items())}


def footprint_grid(electrodes: np.ndarray, values: np.ndarray) -> np.ndarray:
    """Dense (columns, rows, samples) grid of a sparse footprint, where ``values`` has shape (samples, electrodes).
    Electrodes outside the sparse set stay 0, which the reconstruction reads as unrecorded."""
    e = np.asarray(electrodes, np.int64)
    values = np.asarray(values, np.float32)
    grid = np.zeros((N_COLS, N_ROWS, values.shape[0]), np.float32)
    grid[e % N_COLS, e // N_COLS] = values.T
    return grid


def unit_tree_features(electrodes: np.ndarray, values: np.ndarray, sampling_frequency: float, nbefore: int,
                       params: dict[str, Any], min_cable_mm: float = 0.5,
                       min_delay_ms: float = 1.0) -> dict[str, float]:
    """Tree columns of one footprint. ``values`` has shape (samples, electrodes) and is in uV, with
    the spike at sample ``nbefore``."""
    from axon_tracking import features as ft
    from axon_tracking import graph_reconstruction as gr

    out = dict.fromkeys(TREE_COLUMNS + TREE_QC_COLUMNS, np.nan)
    if not len(electrodes):
        out["AxonTreeCable"] = 0.0
        return out
    grid = footprint_grid(electrodes, values)
    fs = float(sampling_frequency)
    result = gr.reconstruct(grid, fs, int(nbefore), **params)
    paths = [np.asarray(p, float) for p in (result[0] if isinstance(result, tuple) else result) if len(p) > 1]
    if not paths:
        out["AxonTreeCable"] = 0.0
        return out
    n_samples = grid.shape[2]
    f = ft.extract_features(paths, grid=None, fs=fs, t0_index=int(nbefore),
                            window_end_ms=(n_samples - 1 - nbefore) * 1000.0 / fs,
                            groups=("size", "conduction"))
    cable, delay, slowness = f.get("cable_mm", np.nan), f.get("conduction_delay_ms", np.nan), \
        f.get("slowness_ms_per_mm", np.nan)
    out.update(AxonTreeCable=float(cable), AxonConductionDelay=float(delay),
               ScanTreeResidualSD=float(f.get("latency_residual_sd_ms", np.nan)),
               ScanTipCensoredShare=float(f.get("tip_censored_share", np.nan)))
    # latencies are multiples of the sample period: a small tolerance keeps exactly min_delay_ms
    if cable >= min_cable_mm and delay >= min_delay_ms - 1e-9 and np.isfinite(slowness):
        out["AxonSlowness"] = float(slowness)
        out["AxonConductionVelocity"] = float(1.0 / slowness) if slowness > 0 else np.nan
    return out
