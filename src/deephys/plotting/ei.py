"""Figures of the E / I analysis (``deephys.ei.EIAnalyzer``).

Ports of the MATLAB ``EIAnalyzer`` methods ``PlotBurstEI``, ``PlotBurstRaster``,
``PlotNetworkActivity`` and ``PlotEITraces``. They read the results the analyzer already
holds (``burst_ei``, ``network_bursts``, ``activity``, the recordings' spike trains) and
raise if the step that produces them has not been run. Blue is excitatory, red inhibitory,
grey unclassified.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from ._common import E_COLOR, I_COLOR, UNCLASSIFIED_COLOR, clean_axes, get_ax, get_fig

__all__ = ["plot_burst_ei", "plot_burst_raster", "plot_ei_traces", "plot_network_activity"]

BURST_COLOR = (0.84, 0.37, 0.0)
_ALIGNMENTS = ("Onset", "Peak", "Offset")


def _recording_id(analyzer, recording_id: str | None, results: dict, step: str) -> str:
    if not results:
        raise RuntimeError(f"No results: run {step} first.")
    if recording_id is None:
        if len(results) > 1:
            raise ValueError(f"The analyzer holds {len(results)} recordings; "
                             "pass recording_id")
        return next(iter(results))
    if recording_id not in results:
        raise KeyError(f"No result for recording {recording_id!r}; available: {list(results)}")
    return recording_id


def plot_burst_ei(analyzer, recording_id: str | None = None, fig=None, *,
                  xlim: tuple[float, float] = (-0.6, 0.9), title: str | None = None):
    """E and I rates around the network bursts of one recording (``PlotBurstEI``).

    Top row: E (blue) and I (red) rates, each divided by its maximum, aligned at the burst
    onset, peak and offset. Bottom row: I / E (black) with the 95 % band of the rate-matched
    null (grey). ``analyzer``: an ``EIAnalyzer`` after ``compute_burst_ei`` (``recording_id``
    may be omitted for a single recording), or a ``BurstEIResult`` directly. Returns the
    figure.
    """
    if hasattr(analyzer, "burst_ei"):
        rid = _recording_id(analyzer, recording_id, analyzer.burst_ei, "compute_burst_ei()")
        res = analyzer.burst_ei[rid]
        label = analyzer.recordings[rid].culture or rid
    else:
        res, label = analyzer, (recording_id or "")
    if not res.valid:
        raise ValueError(f"Recording {label!r} has too few bursts or units "
                         f"({res.n_bursts} bursts, {res.n_i} I / {res.n_e} E units).")
    fig = get_fig(fig, figsize=(11, 5.2))
    axes = fig.subplots(2, 3, sharex=True, squeeze=False)
    for k, name in enumerate(_ALIGNMENTS):
        tr = res.traces[name]
        t = np.asarray(tr["Time"], float)
        top, bot = axes[0, k], axes[1, k]
        for key, col, lab in (("E", E_COLOR, "E"), ("I", I_COLOR, "I")):
            v = np.asarray(tr[key], float)
            peak = np.nanmax(v) if np.isfinite(v).any() else 0.0
            top.plot(t, v / peak if peak > 0 else v, color=col, lw=1.2, label=lab)
        top.axvline(0, color="k", ls=":", lw=0.8)
        top.set_ylabel("rate / max")
        top.set_title(f"aligned at {name.lower()}")
        if k == 0:
            top.legend(loc="upper left", frameon=False)
        bot.fill_between(t, tr["IENullLow"], tr["IENullHigh"], color="0.85", lw=0)
        bot.plot(t, tr["IE"], color="k", lw=1.2)
        bot.axvline(0, color="k", ls=":", lw=0.8)
        bot.set_ylabel("I / E")
        bot.set_xlabel(f"s from {name.lower()}")
        bot.set_xlim(*xlim)
        clean_axes(top)
        clean_axes(bot)
    fig.suptitle(title or f"{label}: {res.n_bursts} bursts, {res.n_i} I / {res.n_e} E units")
    fig.tight_layout()
    return fig


def plot_burst_raster(analyzer, recording_id: str | None = None, ax=None, *,
                      burst_index: int | None = None, half_window: float = 1.0,
                      marker_size: float = 2.0):
    """Unit spikes aligned to the burst peaks of one recording (``PlotBurstRaster``).

    Every burst of the recording is overlaid (``burst_index``: only that burst). Units are
    sorted by type (E, I, unclassified) and within a type by their mean spike count in the
    plotted windows, most active first; colours as the E / I plots. The window is
    ``+- half_window`` seconds around the peak. Needs ``compute_network_bursts``.
    """
    rid = _recording_id(analyzer, recording_id, analyzer.network_bursts,
                        "compute_network_bursts()")
    nb = analyzer.network_bursts[rid]
    if nb.bursts is None:
        raise ValueError(f"Recording {rid!r} has no units")
    peaks = np.asarray(nb.bursts["T_peak"], float)
    peaks = peaks[np.isfinite(peaks)]
    if burst_index is not None:
        if not 0 <= burst_index < peaks.size:
            raise IndexError(f"burst_index {burst_index} out of range [0, {peaks.size})")
        peaks = peaks[[burst_index]]
    if peaks.size == 0:
        raise ValueError(f"Recording {rid!r} has no bursts to plot")
    ax = get_ax(ax)
    rec = analyzer.recordings[rid]
    keys = list(rec.spike_trains)
    labels = analyzer.labels_of(rid)

    rel = []
    for k in keys:
        t = np.sort(np.asarray(rec.spike_trains[k], float).ravel())
        lo = np.searchsorted(t, peaks - half_window, side="left")
        hi = np.searchsorted(t, peaks + half_window, side="right")
        rel.append(np.concatenate([t[a:b] - p for a, b, p in zip(lo, hi, peaks)]))
    mean_count = np.array([r.size for r in rel], float) / peaks.size
    group = np.where(labels == 1, 0, np.where(labels == 2, 1, 2))
    order = np.lexsort((-mean_count, group))
    colors = (E_COLOR, I_COLOR, UNCLASSIFIED_COLOR)
    alpha = max(0.15, min(1.0, 2.0 / peaks.size))
    for g, col in enumerate(colors):
        xs, ys = [], []
        for pos, u in enumerate(order):
            if group[u] == g and rel[u].size:
                xs.append(rel[u])
                ys.append(np.full(rel[u].size, pos + 1))
        if xs:
            ax.scatter(np.concatenate(xs), np.concatenate(ys), s=marker_size, color=col,
                       alpha=alpha, linewidths=0, rasterized=True)
    n_exc, n_inh = int((group == 0).sum()), int((group == 1).sum())
    ax.axvline(0, color="k", ls="--", lw=0.8, alpha=0.35)
    if n_exc and n_inh:
        ax.axhline(n_exc + 0.5, color="0.4", lw=0.8, alpha=0.5)
    ax.set_xlim(-half_window, half_window)
    ax.set_ylim(len(keys) + 0.5, 0.5)
    ax.set_xlabel("Time relative to burst peak (s)")
    ax.set_ylabel("Unit (sorted: E, I, unclassified)")
    what = f"burst {burst_index}" if burst_index is not None else f"all {peaks.size} bursts"
    ax.set_title(f"{rec.culture or rid}: burst raster ({what}, {n_exc} E, {n_inh} I)",
                 fontweight="normal")
    clean_axes(ax)
    return ax


def _activity(analyzer, recording_id):
    rid = _recording_id(analyzer, recording_id, analyzer.activity, "compute_activity()")
    return rid, analyzer.activity[rid]


def _rate_scale(analyzer) -> tuple[float, str]:
    """Factor from spikes per bin to the plotted rate, and the axis label."""
    bin_size = analyzer.params.activity.bin_size
    if analyzer.params.activity.rate_type == "sum":
        return 1.0 / bin_size / 1000.0, "Network firing rate (kHz)"
    return 1.0 / bin_size, "Mean unit rate (Hz)"


def _burst_state(analyzer, rid: str, x: np.ndarray, bin_size: float) -> np.ndarray | None:
    """True for the bins whose centre lies inside a network burst, None if not detected."""
    nb = analyzer.network_bursts.get(rid) if getattr(analyzer, "network_bursts", None) else None
    if nb is None or nb.bursts is None:
        return None
    state = np.zeros(x.size, bool)
    centre = x + bin_size / 2
    for a, b in zip(np.asarray(nb.bursts["T_start"], float), np.asarray(nb.bursts["T_end"], float)):
        state |= (centre >= a) & (centre <= b)
    return state


def plot_network_activity(analyzer, recording_id: str | None = None, ax=None, *,
                          burst_color: Any = BURST_COLOR, line_color: Any = "0.2"):
    """Total network activity of one recording, coloured by burst state
    (``PlotNetworkActivity``).

    Bins inside a detected network burst are drawn in ``burst_color``, the others in
    ``line_color``. Without ``compute_network_bursts`` the trace has a single colour. The MATLAB
    plot colours by the E / I burst state of the legacy detection, which is not ported; the
    network bursts of ``compute_network_bursts`` take its place.
    """
    from matplotlib.collections import LineCollection
    from matplotlib.lines import Line2D

    rid, act = _activity(analyzer, recording_id)
    ax = get_ax(ax)
    scale, ylabel = _rate_scale(analyzer)
    x, y = np.asarray(act.x, float), np.asarray(act.total, float) * scale
    state = _burst_state(analyzer, rid, x, analyzer.params.activity.bin_size)
    pts = np.column_stack([x, y])
    segs = np.stack([pts[:-1], pts[1:]], axis=1)
    if state is None:
        colors = [line_color] * len(segs)
    else:
        seg_state = state[:-1] | state[1:]
        colors = [burst_color if s else line_color for s in seg_state]
    ax.add_collection(LineCollection(segs, colors=colors, linewidths=0.6))
    ax.set_xlim(x[0], x[-1])
    lo, hi = (float(np.nanmin(y)), float(np.nanmax(y))) if y.size else (0.0, 1.0)
    pad = 0.05 * (hi - lo or 1.0)
    ax.set_ylim(min(lo, 0.0), hi + pad)
    if state is not None:
        ax.legend(handles=[Line2D([], [], color=line_color, lw=1.2, label="Outside bursts"),
                           Line2D([], [], color=burst_color, lw=1.2, label="Network burst")],
                  frameon=False, loc="upper right")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel(ylabel)
    ax.set_title(f"{analyzer.recordings[rid].culture or rid}: network activity",
                 fontweight="normal")
    clean_axes(ax)
    return ax


def plot_ei_traces(analyzer, recording_id: str | None = None, fig=None, *,
                   time_range: tuple[float, float] | None = None):
    """Stacked E / I traces of one recording (``PlotEITraces``).

    Top: inhibitory (red) and excitatory (blue) activity, each divided by its maximum.
    Bottom: total network activity (black). ``time_range``: (start, end) in seconds. Returns
    the figure; its axes are ``fig.axes``.
    """
    rid, act = _activity(analyzer, recording_id)
    fig = get_fig(fig, figsize=(9, 4))
    top, bot = fig.subplots(2, 1, sharex=True, gridspec_kw={"hspace": 0.08})
    x = np.asarray(act.x, float)
    sel = np.ones(x.size, bool) if time_range is None else (x >= time_range[0]) & (x < time_range[1])
    if not sel.any():
        raise ValueError("time_range selects no bins")
    for v, col, lab in ((act.I, I_COLOR, "Inhibitory"), (act.E, E_COLOR, "Excitatory")):
        v = np.asarray(v, float)
        peak = np.nanmax(v) if v.size else 0.0
        top.plot(x[sel], v[sel] / (peak if peak > 0 else 1.0), color=col, lw=0.8, label=lab)
    top.set_ylabel("Normalised firing rate")
    top.legend(frameon=False, loc="upper left", title="Putative neuron type")
    top.tick_params(labelbottom=False)
    scale, ylabel = _rate_scale(analyzer)
    bot.plot(x[sel], np.asarray(act.total, float)[sel] * scale, color="k", lw=0.8)
    bot.set_ylabel(ylabel)
    bot.set_xlabel("Time (s)")
    bot.set_xlim(x[sel][0], x[sel][-1])
    clean_axes(top)
    clean_axes(bot)
    return fig
