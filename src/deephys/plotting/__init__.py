"""Figures built from the diagnostics that compute functions return.

Plot functions take the result objects or tables of the compute modules, draw into an optional
``ax`` (or ``fig``) and return it; they never recompute an analysis, show or save a figure.
They need matplotlib (the ``plots`` extra), which is imported when a figure is drawn.

``ml``        embeddings, cross-validation results, cluster summaries
``celltype``  class-wise waveforms and ACGs, P(inhibitory)
``ei``        E / I burst figures of ``deephys.ei.EIAnalyzer``
"""

from .celltype import plot_acgs_by_label, plot_p_inhibitory, plot_waveforms_by_label
from .ei import plot_burst_ei, plot_burst_raster, plot_ei_traces, plot_network_activity
from .ml import (plot_cluster_features, plot_cluster_proportions, plot_confusion,
                 plot_embedding, plot_importance, plot_regression)

__all__ = [
    "plot_acgs_by_label",
    "plot_burst_ei",
    "plot_burst_raster",
    "plot_cluster_features",
    "plot_cluster_proportions",
    "plot_confusion",
    "plot_ei_traces",
    "plot_embedding",
    "plot_importance",
    "plot_network_activity",
    "plot_p_inhibitory",
    "plot_regression",
    "plot_waveforms_by_label",
]
