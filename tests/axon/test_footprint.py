"""Footprint features of axon scan units."""

from types import SimpleNamespace

import numpy as np
import pytest

from deephys.axon.footprint import (FOOTPRINT_COLUMNS, QC_COLUMNS, FootprintParams, footprint_features,
                                    unit_footprint_features)

FS = 10000.0
NB, NS = 15, 60
SOMA = (50, 60)  # (col, row)
VELOCITY = 0.5  # m/s = 50 um per sample at 10 kHz
FIXED = FootprintParams(threshold="fixed")


def electrode(col, row):
    return row * 220 + col


def axon_footprint(seed=0, weak=0.0):
    """Soma plus an axon running along +x at VELOCITY, a background block without signal and,
    with ``weak``, a row of electrodes with a trough of that size; noise SD 1 uV."""
    rng = np.random.default_rng(seed)
    cols, rows = np.meshgrid(np.arange(40, 100), np.arange(55, 66))
    els = electrode(cols, rows).ravel()
    t = np.arange(NS)
    values = rng.normal(0, 1, (NS, len(els)))
    c, r = els % 220, els // 220
    on_axon = (r == SOMA[1]) & (c >= SOMA[0]) & (c <= SOMA[0] + 40)
    for j in np.flatnonzero(on_axon):
        d = (c[j] - SOMA[0]) * 17.5
        t0 = NB + d / (VELOCITY * 1e6 / FS)  # um per sample: 0.5 m/s = 50 um at 10 kHz
        amp = 200.0 if d == 0 else 20.0
        values[:, j] += -amp * np.exp(-0.5 * ((t - t0) / 1.0) ** 2) + 0.3 * amp * np.exp(
            -0.5 * ((t - t0 - 4) / 2.0) ** 2)
    if weak:
        on_weak = (r == SOMA[1] + 4) & (c >= SOMA[0]) & (c < SOMA[0] + 10)
        values[:, on_weak] += -weak * np.exp(-0.5 * ((t - NB) / 1.0) ** 2)[:, None]
    return els, values, on_axon


def test_axon_along_x():
    els, values, on_axon = axon_footprint()
    f = unit_footprint_features(els, values, np.full(len(els), 1000), np.ones(len(els)),
                                electrode(*SOMA), FS, FIXED)
    assert f["AxonSignalElectrodes"] == on_axon.sum()
    assert f["AxonComponentElectrodes"] == on_axon.sum()
    assert f["AxonMaxDistance"] == pytest.approx(40 * 17.5)
    assert f["AxonReach"] == pytest.approx(0.95 * 40 * 17.5, abs=17.5)
    assert f["AxonAnisotropy"] > 0.99  # a line
    assert f["AISOffset"] == pytest.approx(0.0, abs=17.5)
    assert f["ScanSomaAmplitude"] == pytest.approx(200, rel=0.05)
    assert f["ScanSomaTroughToPeak"] > 0


def test_pure_noise_has_no_signal():
    rng = np.random.default_rng(1)
    els, _, _ = axon_footprint()
    f = unit_footprint_features(els, rng.normal(0, 1, (NS, len(els))), np.full(len(els), 1000),
                                np.ones(len(els)), electrode(*SOMA), FS, FIXED)
    assert f["AxonSignalElectrodes"] == 0
    assert np.isnan(f["AxonReach"]) and np.isnan(f["AxonLatencySpread"])


def test_spike_budget_removes_weak_electrodes():
    """With many spikes, weak signals pass a fixed z threshold; the spike budget scales the noise
    so that the threshold means the same at any spike count."""
    els, values, on_axon = axon_footprint(weak=8.0)
    args = (els, values, np.full(len(els), 1000), np.ones(len(els)), electrode(*SOMA), FS)
    plain = unit_footprint_features(*args, FootprintParams(spike_budget=None, threshold="fixed"))
    budget = unit_footprint_features(*args, FIXED)
    assert plain["AxonSignalElectrodes"] == on_axon.sum() + 10
    assert budget["AxonSignalElectrodes"] == on_axon.sum()
    assert budget["ScanBelowBudgetShare"] == 0.0


def scan_units(values, null, els):
    n_el = len(els)
    return SimpleNamespace(
        unit_ids=np.array([7, 9]), soma_electrode=np.array([electrode(*SOMA)] * 2),
        n_spikes=np.array([1000, 500]), config_spikes=np.array([[600, 400, 0], [500, 0, 0]]),
        config_electrodes=[els[:100], els[50:200], els[200:]],
        offsets=np.array([0, n_el, 2 * n_el]), electrodes=np.tile(els, 2),
        values=np.concatenate([values.T, values.T]).astype(np.float16),
        null_values=np.concatenate([null.T, null.T]).astype(np.float16),
        counts=np.full(2 * n_el, 1000), noise=np.ones(2 * n_el), sampling_frequency=FS, nbefore=NB)


def test_footprint_features_table_and_null():
    els, values, _ = axon_footprint()
    null = np.random.default_rng(2).normal(0, 1, values.shape)
    units = scan_units(values, null, els)
    no_tree = FootprintParams()  # no tree by default
    table = footprint_features(units, no_tree)
    assert list(table.index) == [7, 9]
    assert set(FOOTPRINT_COLUMNS) | set(QC_COLUMNS) <= set(table.columns)
    assert table.loc[7, "ScanConfigShare"] == pytest.approx(2 / 3)
    assert table.loc[9, "ScanRecordedElectrodes"] == 100
    assert table.loc[7, "ScanRecordedElectrodes"] == 200
    assert table["AxonConductionVelocity"].isna().all()  # no tree
    nulls = footprint_features(units, no_tree, null=True)
    assert (nulls["AxonSignalElectrodes"] == 0).all()
    units.null_values = None
    with pytest.raises(ValueError):
        footprint_features(units, no_tree, null=True)


def test_velocity_along_the_tree():
    """The tree follows the axon: its velocity is the simulated one, and the null footprint
    has no tree. A tree shorter than the minimum cable gets no velocity."""
    pytest.importorskip("axon_tracking.features")
    els, values, _ = axon_footprint()
    null = np.random.default_rng(2).normal(0, 1, values.shape)
    units = scan_units(values, null, els)
    tree = FootprintParams(velocity="tree")
    table = footprint_features(units, tree)
    row = table.loc[7]
    assert row["AxonTreeCable"] >= 0.6  # covers the axon (0.7 mm); may include a parallel path
    assert row["AxonConductionVelocity"] == pytest.approx(VELOCITY, rel=0.1)
    assert row["AxonSlowness"] == pytest.approx(1 / row["AxonConductionVelocity"])
    assert row["AxonConductionDelay"] == pytest.approx(40 * 17.5 / (VELOCITY * 1000), rel=0.2)
    assert row["ScanTreeResidualSD"] < 0.1
    nulls = footprint_features(units, tree, null=True)
    assert nulls["AxonConductionVelocity"].isna().all()
    assert (nulls["AxonTreeCable"].fillna(0) < 0.2).all()
    short = footprint_features(units, FootprintParams(velocity="tree", velocity_min_cable_mm=2.0))
    assert short.loc[7, "AxonTreeCable"] == row["AxonTreeCable"]
    assert np.isnan(short.loc[7, "AxonConductionVelocity"])


def test_tree_settings():
    from deephys.axon.tree import TREE_PARAMS, tree_params, tree_params_identity

    assert tree_params() == TREE_PARAMS
    assert tree_params({"max_ratio": "inf", "z_min": 3.0})["z_min"] == 3.0
    assert tree_params({"max_ratio": "inf"})["max_ratio"] == float("inf")
    ident = tree_params_identity()
    assert ident["max_ratio"] == "inf"
    import json
    json.dumps(ident, allow_nan=False)


def test_null_calibrated_threshold():
    """With an underestimated noise SD, a fixed z threshold passes many noise electrodes; the
    threshold calibrated on the null footprint keeps the axon only."""
    els, values, on_axon = axon_footprint(seed=3)
    rng = np.random.default_rng(4)
    null = rng.normal(0, 1, values.shape)
    noise = np.full(len(els), 0.4)  # 2.5x too small
    counts = np.full(len(els), 100)  # below the budget: no scaling
    args = (els, values, counts, noise, electrode(*SOMA), FS)
    fixed = unit_footprint_features(*args, FIXED)
    calibrated = unit_footprint_features(*args, FootprintParams(), null_values=null)
    assert fixed["AxonSignalElectrodes"] > on_axon.sum() + 100
    assert calibrated["AxonSignalElectrodes"] <= on_axon.sum() + 2
    assert calibrated["AxonSignalElectrodes"] >= on_axon.sum() - 2
    assert calibrated["ScanThreshold"] > 5.0
    with pytest.raises(ValueError, match="null"):
        unit_footprint_features(*args, FootprintParams())


def test_trough_to_peak_ignores_late_drift():
    from deephys.axon.footprint import _trough_to_peak_ms

    t = np.arange(70)
    w = -50 * np.exp(-0.5 * ((t - 20) / 1.0) ** 2) + 15 * np.exp(-0.5 * ((t - 24) / 1.5) ** 2)
    w[60:] += 40  # drift at the end of the window
    assert _trough_to_peak_ms(w, FS) == pytest.approx(0.4, abs=0.1)
