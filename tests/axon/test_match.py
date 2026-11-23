"""Matching network units to axon scan units by template."""

import numpy as np
import pytest

scan_mod = pytest.importorskip("axon_tracking.scan")
from deephys.axon.match import MatchParams, match_units  # noqa: E402

FS = 10000.0
COLS, ROWS = np.meshgrid(np.arange(10, 30), np.arange(10, 20))
NET_ELECTRODES = (ROWS * 220 + COLS).ravel()  # 20 x 10 block
NET_NB, NET_NS = 10, 30
SCAN_NB, SCAN_NS = 20, 70


def footprint(soma, n_samples, nbefore, shape=1.0, lag=0, scale=1.0, electrodes=NET_ELECTRODES):
    """Negative spike at the soma (col, row) decaying with distance; `shape` changes the
    spatial decay and the waveform width, so different neurons look different."""
    t = np.arange(n_samples) - nbefore - lag
    wave = -np.exp(-0.5 * (t / (1.0 * shape)) ** 2) + 0.3 * np.exp(-0.5 * ((t - 4 * shape) / 2.0) ** 2)
    c, r = electrodes % 220, electrodes // 220
    d = np.hypot(c - soma[0], r - soma[1])
    spatial = np.exp(-d / (1.5 * shape))
    return 100 * scale * wave[:, None] * spatial[None, :]


def make_scan_units(units, fixed):
    """ScanUnits from {unit_id: (soma (col, row), dense footprint on NET_ELECTRODES)}."""
    ids = np.array(list(units))
    soma = np.array([units[u][0][1] * 220 + units[u][0][0] for u in ids])
    vals = np.concatenate([units[u][1].T for u in ids]).astype(np.float16)
    n = len(ids)
    return scan_mod.ScanUnits(
        unit_ids=ids, soma_electrode=soma, n_spikes=np.full(n, 1000), config_spikes=np.full((n, 1), 1000),
        config_electrodes=[NET_ELECTRODES], fixed_electrodes=np.asarray(fixed),
        offsets=np.arange(n + 1) * len(NET_ELECTRODES), electrodes=np.tile(NET_ELECTRODES, n),
        values=vals, counts=np.full(len(vals), 1000, np.int32), noise=np.ones(len(vals), np.float32),
        null_values=None, sampling_frequency=FS, nbefore=SCAN_NB)


FIXED = (np.arange(14, 20)[None, :] * 0 + 12) * 220 + np.arange(14, 20)[None, :]  # row 12, cols 14-19
FIXED = np.concatenate([FIXED.ravel(), 15 * 220 + np.arange(14, 20)])


def test_matches_splits_and_classes():
    net_somata = {1: ((15, 12), 1.0), 2: ((18, 15), 1.6), 3: ((28, 18), 1.0), 4: ((16, 15), 0.7)}
    net = np.stack([footprint(s, NET_NS, NET_NB, shape=k) for s, k in net_somata.values()])
    scan = make_scan_units({
        10: ((15, 12), footprint((15, 12), SCAN_NS, SCAN_NB, 1.0, lag=1, scale=1.2)),  # = unit 1
        11: ((18, 15), footprint((18, 15), SCAN_NS, SCAN_NB, 1.6, scale=0.9)),  # = unit 2
        12: ((15, 12), footprint((15, 12), SCAN_NS, SCAN_NB, 1.0, scale=0.6)),  # split of unit 1
    }, FIXED)
    network, scans, info = match_units(net, NET_ELECTRODES, np.array(list(net_somata)), NET_NB, scan, FS)
    by = network.set_index("network_unit")
    assert by.loc[1, "scan_unit"] == 10 and by.loc[2, "scan_unit"] == 11
    assert by.loc[1, "match_class"] in ("template", "ambiguous")
    assert by.loc[2, "match_class"] == "template"
    assert by.loc[3, "match_class"] == "off_fixed"  # far from the fixed electrodes
    assert by.loc[4, "match_class"] == "unmatched"  # near fixed electrodes, not sorted in the scan
    assert by.loc[2, "score"] > 0.95 and by.loc[2, "soma_distance_um"] == 0
    assert by.loc[1, "log2_amplitude_ratio"] == pytest.approx(np.log2(1.2), abs=0.05)
    roles = scans.set_index("scan_unit")["role"]
    assert roles[10] == "match" and roles[11] == "match" and roles[12] == "split"
    assert info["threshold"] >= 0.6


def test_a_different_nearby_neuron_is_not_matched():
    net = footprint((15, 12), NET_NS, NET_NB, shape=1.0)[None]
    other = footprint((16, 12), SCAN_NS, SCAN_NB, shape=2.5)  # neighbour, other waveform and spread
    scan = make_scan_units({20: ((16, 12), other)}, FIXED)
    params = MatchParams(min_score=0.9)
    network, scans, _ = match_units(net, NET_ELECTRODES, np.array([1]), NET_NB, scan, FS, params)
    assert network.loc[0, "match_class"] == "unmatched"
    assert scans.loc[0, "role"] == "unmatched"


def test_amplitude_gate():
    net = footprint((15, 12), NET_NS, NET_NB)[None]
    scan = make_scan_units({30: ((15, 12), footprint((15, 12), SCAN_NS, SCAN_NB, scale=3.0))}, FIXED)
    network, _, _ = match_units(net, NET_ELECTRODES, np.array([1]), NET_NB, scan, FS)
    assert network.loc[0, "match_class"] == "unmatched"  # same shape, 3x amplitude


def test_sampling_rates_must_agree():
    net = footprint((15, 12), NET_NS, NET_NB)[None]
    scan = make_scan_units({1: ((15, 12), footprint((15, 12), SCAN_NS, SCAN_NB))}, FIXED)
    with pytest.raises(ValueError, match="sampling rate"):
        match_units(net, NET_ELECTRODES, np.array([1]), NET_NB, scan, 20000.0)
