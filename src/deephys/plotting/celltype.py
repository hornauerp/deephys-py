"""Figures of the cell-type pipeline: class-wise waveforms and ACGs, P(inhibitory).

The functions take a ``CellTypeFeatures`` (or the ``CellTypeResult`` that holds it) and the
labels of its rows (e.g. ``result.units["label"]``, 1 = excitatory, 2 = inhibitory, NaN =
unclassified); they only reshape what the pipeline already computed.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np
import pandas as pd

from ._common import (CELLTYPE_COLORS, E_COLOR, I_COLOR, UNCLASSIFIED_COLOR, category_colors,
                      level_names, clean_axes, get_ax, unique_levels)

__all__ = ["plot_acgs_by_label", "plot_p_inhibitory", "plot_waveforms_by_label"]


def _features_of(obj):
    return obj.features if hasattr(obj, "features") and hasattr(obj, "units") else obj


def _label_array(labels, n: int) -> np.ndarray:
    lab = labels.to_numpy() if isinstance(labels, pd.Series) else np.asarray(labels)
    lab = lab.ravel()
    if len(lab) != n:
        raise ValueError(f"labels has {len(lab)} entries for {n} units")
    return lab


def _plot_by_label(ax, x, mat, labels, *, show_traces: int, include_unclassified: bool,
                   names: Mapping[Any, str] | None, colors: Mapping[Any, Any] | None,
                   seed: int = 0):
    lab = pd.Series(_label_array(labels, len(mat)))
    levels = unique_levels(lab)
    palette = category_colors(levels)
    palette.update(CELLTYPE_COLORS if all(lv in CELLTYPE_COLORS for lv in levels) else {})
    if colors:
        palette.update(colors)
    shown = level_names(levels)
    groups = [(lev, (lab == lev).to_numpy(), palette[lev]) for lev in levels]
    if include_unclassified and lab.isna().any():
        groups.append((None, lab.isna().to_numpy(), UNCLASSIFIED_COLOR))
    rng = np.random.default_rng(seed)
    for lev, m, col in groups:
        sub = mat[m]
        if sub.shape[0] == 0:
            continue
        if show_traces > 0:
            pick = rng.choice(sub.shape[0], size=min(show_traces, sub.shape[0]), replace=False)
            for row in sub[pick]:
                ax.plot(x, row, color=col, lw=0.5, alpha=0.15)
        mean = np.nanmean(sub, axis=0)
        sd = np.nanstd(sub, axis=0, ddof=1) if sub.shape[0] > 1 else np.zeros_like(mean)
        name = "Unclassified" if lev is None else (names or {}).get(lev, shown[lev])
        ax.fill_between(x, mean - sd, mean + sd, color=col, alpha=0.25, lw=0)
        ax.plot(x, mean, color=col, lw=1.6, label=f"{name} (n={sub.shape[0]})")
    ax.legend(frameon=False)
    clean_axes(ax)


def plot_waveforms_by_label(features, labels, ax=None, *, show_traces: int = 0,
                            include_unclassified: bool = False,
                            names: Mapping[Any, str] | None = None,
                            colors: Mapping[Any, Any] | None = None):
    """Mean waveform (line) and SD (band) per class, on the harmonised grid of the features.

    ``features``: ``CellTypeFeatures`` or ``CellTypeResult``; ``labels``: class of every
    feature row (NaN rows are left out unless ``include_unclassified``). ``show_traces``:
    number of thin individual waveforms drawn per class. The waveforms are the amplitude-
    normalised ones that enter the classifier.
    """
    f = _features_of(features)
    ax = get_ax(ax)
    _plot_by_label(ax, np.asarray(f.t_ms, float), np.asarray(f.waveforms, float), labels,
                   show_traces=show_traces, include_unclassified=include_unclassified,
                   names=names, colors=colors)
    ax.set_xlabel("Time from trough (ms)")
    ax.set_ylabel("Normalised amplitude")
    return ax


def plot_acgs_by_label(features, labels, ax=None, *, show_traces: int = 0,
                       include_unclassified: bool = False,
                       names: Mapping[Any, str] | None = None,
                       colors: Mapping[Any, Any] | None = None,
                       max_lag_ms: float | None = None):
    """Mean autocorrelogram (line) and SD (band) per class, as used by the classifier.

    Arguments as :func:`plot_waveforms_by_label`; ``max_lag_ms`` limits the lag axis (the
    default is the whole window of the features).
    """
    f = _features_of(features)
    ax = get_ax(ax)
    acgs = np.asarray(f.acgs, float)
    lags = (np.arange(acgs.shape[1]) - (acgs.shape[1] - 1) / 2) * f.params.acg_bin_size * 1000.0
    _plot_by_label(ax, lags, acgs, labels, show_traces=show_traces,
                   include_unclassified=include_unclassified, names=names, colors=colors)
    if max_lag_ms is not None:
        ax.set_xlim(-max_lag_ms, max_lag_ms)
    else:
        ax.set_xlim(lags[0], lags[-1])
    ax.set_xlabel("Lag (ms)")
    ax.set_ylabel("Normalised ACG")
    return ax


def plot_p_inhibitory(result, ax=None, *, bins: int = 20, threshold: float | None = 0.5):
    """Histogram of P(inhibitory) with the seed units highlighted.

    ``result``: ``CellTypeResult`` or its ``units`` table (columns ``p_inhibitory`` and, for
    the seeds, ``seed``). Bars are stacked: units that are not seeds (grey), excitatory seeds
    (blue) and inhibitory seeds (red). ``threshold``: vertical line (``None`` for none).
    """
    ax = get_ax(ax)
    units = result.units if hasattr(result, "units") else result
    p = pd.to_numeric(units["p_inhibitory"], errors="coerce")
    role = units["seed"].fillna("").astype(str) if "seed" in units else pd.Series("", index=p.index)
    ok = p.notna()
    edges = np.linspace(0.0, 1.0, bins + 1)
    parts = [("Other units", ~role.isin(["inhibitory_seed", "excitatory_seed"]), UNCLASSIFIED_COLOR),
             ("Excitatory seeds", role == "excitatory_seed", E_COLOR),
             ("Inhibitory seeds", role == "inhibitory_seed", I_COLOR)]
    data = [p[ok & m].to_numpy(float) for _, m, _ in parts]
    ax.hist(data, bins=edges, stacked=True, color=[c for *_, c in parts],
            label=[f"{n} (n={len(d)})" for (n, _, _), d in zip(parts, data)])
    if threshold is not None:
        ax.axvline(threshold, color="k", ls=":", lw=0.8)
    ax.set_xlim(0, 1)
    ax.set_xlabel("P(inhibitory)")
    ax.set_ylabel("Units")
    ax.legend(frameon=False)
    clean_axes(ax)
    return ax
