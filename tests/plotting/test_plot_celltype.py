"""Plots of the cell-type pipeline results on a small synthetic data set."""

import numpy as np
import pytest
from matplotlib.figure import Figure

from deephys.celltype.features import FeatureParams
from deephys.celltype.pipeline import CellTypeParams, run_celltype
from deephys.plotting import plot_acgs_by_label, plot_p_inhibitory, plot_waveforms_by_label


@pytest.fixture(scope="module")
def result(celltype_inputs_factory):
    inputs, _ = celltype_inputs_factory(n_cultures=3, n_per=60)
    params = CellTypeParams(features=FeatureParams(acg_smoothing=0.0, normalization_var="culture"),
                            n_neighbors=15, restarts=3)
    return run_celltype(inputs, params)


def test_waveforms_by_label(result):
    labels = result.units["label"]
    ax = plot_waveforms_by_label(result.features, labels)
    assert len(ax.lines) == 2 and len(ax.collections) == 2  # mean + SD band per class
    texts = [t.get_text() for t in ax.get_legend().get_texts()]
    assert texts[0].startswith("Excitatory (n=") and texts[1].startswith("Inhibitory (n=")
    n = sum(int(t.split("n=")[1].rstrip(")")) for t in texts)
    assert n == int(labels.notna().sum())
    assert len(ax.lines[0].get_xdata()) == len(result.features.t_ms)
    assert ax.get_xlabel() == "Time from trough (ms)"


def test_waveforms_traces_unclassified_and_ax(result):
    f = result.features
    lab = result.units["label"].copy()
    lab.iloc[:10] = np.nan
    ax = Figure().subplots()
    out = plot_waveforms_by_label(result, lab, ax=ax, show_traces=5, include_unclassified=True)
    assert out is ax
    assert len(ax.lines) == 3 * 5 + 3  # traces + means for E, I, unclassified
    assert [t.get_text().split(" (")[0] for t in ax.get_legend().get_texts()][-1] == "Unclassified"
    with pytest.raises(ValueError):
        plot_waveforms_by_label(f, lab.iloc[:-1])


def test_acgs_by_label(result):
    ax = plot_acgs_by_label(result.features, result.units["label"], max_lag_ms=50)
    assert len(ax.lines) == 2
    lags = ax.lines[0].get_xdata()
    assert np.isclose(lags[0], -lags[-1]) and np.isclose(lags[-1], 100.0)
    assert ax.get_xlim() == (-50, 50)
    assert ax.get_xlabel() == "Lag (ms)"
    # the classes differ in their ACG: the curves are not identical
    assert not np.allclose(ax.lines[0].get_ydata(), ax.lines[1].get_ydata())


def test_p_inhibitory(result):
    ax = plot_p_inhibitory(result)
    assert len(ax.patches) == 3 * 20
    legend = [t.get_text() for t in ax.get_legend().get_texts()]
    assert [t.split(" (")[0] for t in legend] == ["Other units", "Excitatory seeds",
                                                  "Inhibitory seeds"]
    total = sum(int(t.split("n=")[1].rstrip(")")) for t in legend)
    assert total == int(result.units["p_inhibitory"].notna().sum())
    assert len(ax.lines) == 1  # threshold
    ax2 = Figure().subplots()
    assert plot_p_inhibitory(result.units, ax=ax2, threshold=None) is ax2
    assert len(ax2.lines) == 0
