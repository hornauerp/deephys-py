"""Figures of the ``deephys.ml`` results: embeddings, cross-validation, clusters.

Every function takes the result object of the compute function (``DimReduction``,
``CVResult``, the table of ``cluster_proportions``) and optionally an axes (``ax``) or figure
(``fig``) to draw into; it returns the axes / figure and never shows or saves anything.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import pandas as pd

from ._common import (UNCLASSIFIED_COLOR, category_colors, clean_axes, get_ax,
                      get_fig, is_categorical, level_names, unique_levels)

__all__ = ["plot_cluster_features", "plot_cluster_proportions", "plot_confusion",
           "plot_embedding", "plot_importance", "plot_regression"]


# ------------------------------------------------------------------ embeddings


def plot_embedding(reduction, color=None, ax=None, *, categorical: bool | None = None,
                   s: float = 12.0, alpha: float = 0.8, cmap: str = "viridis",
                   legend: bool = True, title: str | None = None, color_label: str | None = None,
                   colors: Mapping[Any, Any] | None = None):
    """Scatter of a two-dimensional embedding (tutorial ``gscatter`` of the UMAP).

    ``reduction``: a :class:`~deephys.ml.reduce.DimReduction`, or an (N, >=2) array.
    ``color``: one value per row. Categorical data (text, booleans, integers with few levels;
    force with ``categorical``) get one colour and legend entry per level, missing values grey
    ("NA"); numeric data are coloured continuously with a colour bar. ``colors`` maps levels to
    colours. Cell-type codes 1 / 2 are drawn blue / red as in the E / I plots. Axis labels carry
    the method and, for PCA, the explained variance.
    """
    ax = get_ax(ax)
    emb = np.asarray(getattr(reduction, "embedding", reduction), float)
    if emb.ndim != 2 or emb.shape[1] < 2:
        raise ValueError("The embedding needs at least two dimensions")
    x, y = emb[:, 0], emb[:, 1]
    method = getattr(reduction, "method", "Dim")
    if color is None:
        ax.scatter(x, y, s=s, alpha=alpha, color="0.25", linewidths=0)
    else:
        values = pd.Series(color.to_numpy() if isinstance(color, pd.Series)
                           else np.asarray(color).ravel())
        if len(values) != len(x):
            raise ValueError(f"color has {len(values)} entries for {len(x)} points")
        cat = is_categorical(values) if categorical is None else categorical
        if cat:
            levels = unique_levels(values)
            palette = category_colors(levels)
            if colors:
                palette.update(colors)
            names = level_names(levels)
            for lev in levels:
                m = (values == lev).to_numpy()
                ax.scatter(x[m], y[m], s=s, alpha=alpha, color=palette[lev], linewidths=0,
                           label=names[lev])
            na = values.isna().to_numpy()
            if na.any():
                ax.scatter(x[na], y[na], s=s, alpha=alpha, color=UNCLASSIFIED_COLOR,
                           linewidths=0, label="NA")
            if legend:
                ax.legend(frameon=False, title=color_label, markerscale=1.5, loc="best")
        else:
            v = values.to_numpy(float)
            ok = np.isfinite(v)
            if (~ok).any():
                ax.scatter(x[~ok], y[~ok], s=s, alpha=alpha, color=UNCLASSIFIED_COLOR,
                           linewidths=0)
            sc = ax.scatter(x[ok], y[ok], s=s, alpha=alpha, c=v[ok], cmap=cmap, linewidths=0)
            if legend:
                cb = ax.figure.colorbar(sc, ax=ax)
                if color_label:
                    cb.set_label(color_label)
    evr = getattr(reduction, "explained_variance_ratio", None)
    for k, setter in enumerate((ax.set_xlabel, ax.set_ylabel)):
        text = f"{method}{k + 1}"
        if evr is not None and len(evr) > k:
            text += f" ({100 * evr[k]:.1f} %)"
        setter(text)
    ax.set_xticks([])
    ax.set_yticks([])
    clean_axes(ax)
    if title:
        ax.set_title(title)
    return ax


# ------------------------------------------------------------ cross-validation


def _require_task(cv_result, task: str, name: str) -> None:
    if cv_result.task != task:
        raise ValueError(f"{name} needs a {task} result, got {cv_result.task!r}")


def plot_confusion(cv_result, labels: Sequence[Any] | None = None, normalize: bool = True,
                   ax=None, *, cmap: str = "Blues", annotate: bool = True,
                   title: str | None = None):
    """Confusion matrix of the pooled out-of-fold predictions of a classification result.

    Rows are the true classes, columns the predicted ones (counts summed over repeats).
    ``normalize``: each row divided by its sum (recall per class). ``labels`` replace the
    class names of ``cv_result.classes``.
    """
    _require_task(cv_result, "classification", "plot_confusion")
    ax = get_ax(ax)
    summary = cv_result.summary()
    cm = np.asarray(summary["confusion_matrix"], float)
    classes = list(cv_result.classes)
    names = [level_names(classes)[c] for c in classes] if labels is None else list(labels)
    if len(names) != len(cm):
        raise ValueError(f"{len(names)} labels for {len(cm)} classes")
    shown = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1) if normalize else cm
    im = ax.imshow(shown, cmap=cmap, vmin=0, vmax=1 if normalize else None)
    ax.figure.colorbar(im, ax=ax, label="Fraction of true class" if normalize else "Count")
    ax.set_xticks(range(len(names)), names, rotation=45, ha="right")
    ax.set_yticks(range(len(names)), names)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    if annotate:
        top = shown.max() if shown.size else 1
        for i in range(len(cm)):
            for j in range(len(cm)):
                txt = f"{shown[i, j]:.2f}" if normalize else f"{int(cm[i, j])}"
                ax.text(j, i, txt, ha="center", va="center",
                        color="white" if shown[i, j] > 0.6 * top else "black")
    ax.set_title(title or f"Balanced accuracy {summary['balanced_accuracy']:.2f}")
    return ax


def plot_importance(cv_result, top: int = 20, ax=None, *, color: Any = "0.35"):
    """Predictor importance across folds: mean with SD (error bars) of the ``top`` features."""
    ax = get_ax(ax)
    tab = cv_result.importance_table()
    if tab.empty:
        raise ValueError("The result holds no feature importance (fit with importance enabled)")
    tab = tab.head(top)[::-1]
    pos = np.arange(len(tab))
    ax.barh(pos, tab["MeanImportance"], xerr=tab["StdImportance"].fillna(0.0), color=color,
            error_kw={"elinewidth": 0.8, "capsize": 2})
    ax.set_yticks(pos, tab["Feature"])
    ax.axvline(0, color="k", lw=0.6)
    ax.set_xlabel("Importance (mean +- SD over folds)")
    clean_axes(ax)
    return ax


def plot_regression(cv_result, ax=None, *, s: float = 14.0, alpha: float = 0.6,
                    color: Any = "0.25", title: str | None = None):
    """Out-of-fold predicted against true targets with the identity line and the pooled R2."""
    _require_task(cv_result, "regression", "plot_regression")
    ax = get_ax(ax)
    pred = cv_result.predictions()
    ax.scatter(pred["y_true"], pred["y_pred"], s=s, alpha=alpha, color=color, linewidths=0)
    lo = float(min(pred["y_true"].min(), pred["y_pred"].min()))
    hi = float(max(pred["y_true"].max(), pred["y_pred"].max()))
    ax.plot([lo, hi], [lo, hi], "k--", lw=0.8, alpha=0.5)
    ax.set_xlabel("True")
    ax.set_ylabel("Predicted (out of fold)")
    ax.set_title(title or f"R$^2$ = {cv_result.summary()['R2_pooled']:.2f}")
    clean_axes(ax)
    return ax


# ------------------------------------------------------------------- clusters


def plot_cluster_proportions(proportions: pd.DataFrame, groups=None, ax=None, *,
                             colors: Sequence[Any] | None = None, legend: bool = True):
    """Stacked bars of the cluster shares (output of
    :func:`deephys.ml.cluster.cluster_proportions`).

    One bar per row (recording / culture); with ``groups`` (one value per row) the rows of a
    group are averaged and drawn as one bar, in order of first appearance.
    """
    ax = get_ax(ax)
    prop = pd.DataFrame(proportions)
    if groups is not None:
        g = pd.Series(np.asarray(groups).ravel())
        if len(g) != len(prop):
            raise ValueError("groups needs one entry per row of proportions")
        g.index = prop.index
        prop = prop.groupby(g, sort=False).mean().loc[pd.unique(g)]
    cols = list(prop.columns)
    default = category_colors(range(len(cols)))
    palette = list(colors) if colors is not None else [default[i] for i in range(len(cols))]
    x = np.arange(len(prop))
    bottom = np.zeros(len(prop))
    for k, c in enumerate(cols):
        h = prop[c].to_numpy(float)
        ax.bar(x, h, bottom=bottom, color=palette[k % len(palette)], width=0.8,
               label=f"Cluster {c}")
        bottom += h
    many = len(x) > 6
    ax.set_xticks(x, [str(i) for i in prop.index], rotation=45 if many else 0,
                  ha="right" if many else "center")
    ax.set_ylabel("Cluster share")
    ax.set_ylim(0, 1)
    if legend:
        ax.legend(frameon=False, loc="center left", bbox_to_anchor=(1.0, 0.5))
    clean_axes(ax)
    return ax


def plot_cluster_features(unit_table: pd.DataFrame, labels, features: Sequence[str], fig=None, *,
                          ncols: int | None = None, colors: Sequence[Any] | None = None,
                          quantile_limits: tuple[float, float] | None = (0.05, 0.95)):
    """Box plot of every feature per cluster (``plot_unit_cluster_features``).

    One panel per feature in ``features`` (columns of ``unit_table``); ``labels`` is the
    cluster of each row. The y axis is limited to the ``quantile_limits`` of the feature
    (``None`` for the full range). Returns the figure.
    """
    feats = list(features)
    if not feats:
        raise ValueError("No features to plot")
    lab = pd.Series(np.asarray(labels).ravel(), index=unit_table.index)
    if len(lab) != len(unit_table):
        raise ValueError("labels must have one entry per row of unit_table")
    levels = unique_levels(lab)
    default = category_colors(levels)
    palette = list(colors) if colors is not None else [default[lev] for lev in levels]
    n = len(feats)
    ncols = min(n, 4) if ncols is None else ncols
    nrows = int(np.ceil(n / ncols))
    fig = get_fig(fig, figsize=(3.0 * ncols, 2.6 * nrows))
    axes = fig.subplots(nrows, ncols, squeeze=False)
    for ax in axes.ravel()[n:]:
        ax.set_visible(False)
    for ax, f in zip(axes.ravel(), feats):
        x = pd.to_numeric(unit_table[f], errors="coerce")
        data = [x[(lab == lev).to_numpy()].dropna().to_numpy() for lev in levels]
        bp = ax.boxplot(data, positions=range(len(levels)), widths=0.7, patch_artist=True,
                        showfliers=False, medianprops={"color": "k"})
        for patch, c in zip(bp["boxes"], palette):
            patch.set_facecolor(c)
            patch.set_alpha(0.85)
        ax.set_xticks(range(len(levels)), [str(lev) for lev in levels])
        ax.set_title(f, fontsize="medium")
        if quantile_limits is not None and x.notna().any():
            lo, hi = x.quantile(quantile_limits[0]), x.quantile(quantile_limits[1])
            if hi > lo:
                ax.set_ylim(lo, hi)
        clean_axes(ax)
    for ax in axes[-1]:
        ax.set_xlabel("Cluster")
    fig.tight_layout()
    return fig
