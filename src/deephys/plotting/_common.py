"""Shared helpers of the plotting modules: colours, axes handling, class styling.

matplotlib is imported inside the functions that need it, so importing ``deephys.plotting``
alone does not load it.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from typing import Any

import numpy as np
import pandas as pd

# Excitatory / inhibitory colours of the MATLAB EIAnalyzer plots.
E_COLOR = (0.12, 0.47, 0.71)
I_COLOR = (0.84, 0.19, 0.15)
UNCLASSIFIED_COLOR = (0.60, 0.60, 0.60)

# Okabe-Ito palette (colour-blind safe) for categorical data without a fixed meaning.
CATEGORICAL = ("#0072B2", "#E69F00", "#009E73", "#CC79A7", "#56B4E9", "#D55E00", "#F0E442",
               "#000000")

# Labels of the cell-type pipeline: 1 = excitatory, 2 = inhibitory.
CELLTYPE_NAMES = {1: "Excitatory", 2: "Inhibitory"}
CELLTYPE_COLORS = {1: E_COLOR, 2: I_COLOR}


def get_pyplot():
    """``matplotlib.pyplot``, with a readable error if matplotlib is not installed."""
    try:
        import matplotlib.pyplot as plt
    except ImportError as e:  # pragma: no cover - depends on the environment
        raise ImportError("Plotting needs matplotlib (install the 'plots' extra).") from e
    return plt


def get_ax(ax=None, figsize=None):
    """``ax`` itself, or a new axes in a new figure."""
    if ax is not None:
        return ax
    plt = get_pyplot()
    _, ax = plt.subplots(figsize=figsize)
    return ax


def get_fig(fig=None, figsize=None):
    """``fig`` itself (an existing figure), or a new figure."""
    if fig is not None:
        return fig
    return get_pyplot().figure(figsize=figsize)


def clean_axes(ax) -> None:
    """Open the axes: no top and right spine."""
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def category_colors(categories: Sequence[Any]) -> dict[Any, Any]:
    """Colour of every category: E / I colours for cell-type labels (1 / 2, "E" / "I"), the
    Okabe-Ito palette otherwise (cycled)."""
    cats = list(categories)
    celltype = {1: E_COLOR, 2: I_COLOR, 1.0: E_COLOR, 2.0: I_COLOR,
                "E": E_COLOR, "I": I_COLOR, "excitatory": E_COLOR, "inhibitory": I_COLOR}
    if cats and all(c in celltype for c in cats):
        return {c: celltype[c] for c in cats}
    return {c: CATEGORICAL[i % len(CATEGORICAL)] for i, c in enumerate(cats)}


def level_names(levels: Iterable[Any]) -> dict[Any, str]:
    """Legend text of every level: cell-type codes (levels within {1, 2}) get their names,
    anything else its string form."""
    lev = list(levels)
    celltype = bool(lev) and all(isinstance(v, (int, float, np.integer, np.floating))
                                 and v in CELLTYPE_NAMES for v in lev)
    return {v: (CELLTYPE_NAMES[int(v)] if celltype else str(v)) for v in lev}


def is_categorical(values: np.ndarray | pd.Series, max_levels: int = 12) -> bool:
    """Non-numeric data, booleans, and integer-valued data with few levels are categorical."""
    s = pd.Series(values)
    if isinstance(s.dtype, pd.CategoricalDtype) or s.dtype == bool or s.dtype == object \
            or not pd.api.types.is_numeric_dtype(s):
        return True
    v = s.dropna().to_numpy(float)
    return bool(v.size and np.all(v == np.round(v)) and np.unique(v).size <= max_levels)


def unique_levels(values: Iterable[Any]) -> list[Any]:
    """Sorted non-missing levels (order of appearance if they cannot be sorted)."""
    s = pd.Series(list(values)).dropna()
    try:
        return list(np.sort(s.unique()))
    except TypeError:
        return list(s.unique())
