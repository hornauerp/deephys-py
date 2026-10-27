"""Plots of the E / I analysis on synthetic bursting recordings."""

import numpy as np
import pytest
from matplotlib.collections import LineCollection
from matplotlib.figure import Figure
from synthetic_ei import bursting_recording

from deephys.ei import BurstEIParams, EIAnalyzer, EIParams
from deephys.plotting import (plot_burst_ei, plot_burst_raster, plot_ei_traces,
                              plot_network_activity)

E, I = (0.12, 0.47, 0.71), (0.84, 0.19, 0.15)


@pytest.fixture(scope="module")
def analyzer():
    rec, labels, _ = bursting_recording("A", seed=0, culture="c0")
    labels = dict(labels)
    labels["w:0"] = np.nan  # one unclassified unit
    a = EIAnalyzer(labels, [rec], EIParams(burst_ei=BurstEIParams(n_null=60), seed=3))
    a.run_burst_analysis()
    a.compute_activity()
    return a


def test_burst_ei(analyzer):
    res = analyzer.burst_ei["A"]
    fig = plot_burst_ei(analyzer, "A")
    assert isinstance(fig, Figure) and len(fig.axes) == 6
    tops = [a for a in fig.axes if a.get_ylabel() == "rate / max"]
    bots = [a for a in fig.axes if a.get_ylabel() == "I / E"]
    assert len(tops) == len(bots) == 3
    for a in tops:
        assert len(a.lines) == 3  # E, I, zero line
        assert np.isclose(np.nanmax(a.lines[0].get_ydata()), 1.0)
    for a in bots:
        assert len(a.collections) == 1  # null band
        assert a.get_xlim() == (-0.6, 0.9)
    assert [t.get_text() for t in tops[0].get_legend().get_texts()] == ["E", "I"]
    assert np.allclose(tops[0].lines[0].get_color(), E)
    assert np.allclose(tops[0].lines[1].get_color(), I)
    assert f"{res.n_bursts} bursts" in fig._suptitle.get_text()
    assert fig._suptitle.get_text().startswith("c0:")


def test_burst_ei_from_result_and_given_figure(analyzer):
    fig = Figure()
    assert plot_burst_ei(analyzer.burst_ei["A"], fig=fig, xlim=(-0.3, 0.3), title="t") is fig
    assert fig._suptitle.get_text() == "t" and len(fig.axes) == 6


def test_burst_ei_errors(analyzer):
    with pytest.raises(KeyError):
        plot_burst_ei(analyzer, "missing")
    with pytest.raises(RuntimeError):
        plot_burst_ei(EIAnalyzer({}, []))


def test_burst_raster(analyzer):
    ax = plot_burst_raster(analyzer, half_window=0.8)
    assert len(ax.collections) == 3  # E, I, unclassified
    n_units = len(analyzer.recordings["A"].spike_trains)
    assert ax.get_ylim() == (n_units + 0.5, 0.5)  # first unit at the top
    assert ax.get_xlim() == (-0.8, 0.8)
    cols = [tuple(np.round(c.get_facecolor()[0][:3], 2)) for c in ax.collections]
    assert cols == [E, I, (0.6, 0.6, 0.6)]
    # E units occupy the first rows, then I, then the unclassified unit
    ys = [np.unique(c.get_offsets()[:, 1]) for c in ax.collections]
    assert ys[0].max() <= 23 and ys[1].min() > 23 and ys[2].min() > ys[1].max() - 1
    assert len(ax.lines) == 2  # peak line and E/I separator
    assert "23 E, 8 I" in ax.get_title()
    xs = np.concatenate([c.get_offsets()[:, 0] for c in ax.collections])
    assert xs.min() >= -0.8 and xs.max() <= 0.8


def test_burst_raster_single_burst_and_ax(analyzer):
    ax = Figure().subplots()
    out = plot_burst_raster(analyzer, "A", ax=ax, burst_index=2)
    assert out is ax and "burst 2" in ax.get_title()
    with pytest.raises(IndexError):
        plot_burst_raster(analyzer, burst_index=10_000)


def test_network_activity(analyzer):
    ax = plot_network_activity(analyzer)
    lc = [c for c in ax.collections if isinstance(c, LineCollection)]
    assert len(lc) == 1
    assert len(lc[0].get_segments()) == len(analyzer.activity["A"].x) - 1
    colors = {tuple(np.round(c, 2)) for c in lc[0].get_colors()[:, :3]}
    assert len(colors) == 2  # burst and non-burst bins
    assert [t.get_text() for t in ax.get_legend().get_texts()] == ["Outside bursts",
                                                                   "Network burst"]
    assert ax.get_xlabel() == "Time (s)" and "Hz" in ax.get_ylabel()
    ax2 = Figure().subplots()
    assert plot_network_activity(analyzer, "A", ax=ax2) is ax2


def test_network_activity_without_bursts():
    rec, labels, _ = bursting_recording("B", seed=1, duration=60.0)
    a = EIAnalyzer(labels, [rec])
    with pytest.raises(RuntimeError):
        plot_network_activity(a)
    a.compute_activity()
    ax = plot_network_activity(a)
    assert ax.get_legend() is None
    assert len(set(map(tuple, ax.collections[0].get_colors()))) == 1


def test_ei_traces(analyzer):
    fig = plot_ei_traces(analyzer)
    assert isinstance(fig, Figure) and len(fig.axes) == 2
    top, bot = fig.axes
    assert [t.get_text() for t in top.get_legend().get_texts()] == ["Inhibitory", "Excitatory"]
    assert np.allclose(top.lines[0].get_color(), I) and np.allclose(top.lines[1].get_color(), E)
    assert max(top.lines[0].get_ydata()) == pytest.approx(1.0)
    assert len(bot.lines) == 1 and bot.get_xlabel() == "Time (s)"
    f2 = plot_ei_traces(analyzer, fig=Figure(), time_range=(10, 40))
    x = f2.axes[1].lines[0].get_xdata()
    assert x.min() >= 10 and x.max() < 40
    with pytest.raises(ValueError):
        plot_ei_traces(analyzer, time_range=(1e6, 2e6))
