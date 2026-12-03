"""Axon scans next to network wells: discovery, pairing, stage selection and forcing."""

import logging
from types import SimpleNamespace

import numpy as np
import pytest

import synthetic_maxwell as syn
from deephys.acquisition.maxwell import (AxonScan, choose_axon_scan, discover, find_axon_scans,
                                         is_axon_scan)
from deephys.config.schema import resolve_config
from deephys.pipeline.stages import forced_stages
from deephys.pipeline.workflow import get_stages, plan_wells, stages_for

NET_ELS = syn.block(range(20, 26), range(10, 12))
FIXED = syn.block(range(20, 23), range(10, 13))


def _scan_wells(wells, n_configs=3):
    return {w: [np.concatenate([FIXED, syn.block(range(40 + 3 * k, 43 + 3 * k), [50])])
                for k in range(n_configs)] for w in wells}


@pytest.fixture
def session(tmp_path):
    """Network recording, activity scan and two axon scans (before / after) of one chip."""
    root = tmp_path / "raw" / "251020" / "chip1234"
    files = {
        "Network/000010": ({"well000": [NET_ELS], "well001": [NET_ELS]}, "2025-10-20 10:00:00", None),
        "ActivityScan/000009": (_scan_wells(["well000", "well001"]), "2025-10-20 09:00:00", None),
        "AxonTracking/000008": (_scan_wells(["well000"]), "2025-10-20 08:00:00", (20, 50)),
        "AxonTracking/000011": (_scan_wells(["well000"]), "2025-10-20 11:00:00", (20, 50)),
    }
    for sub, (wells, t, trigger) in files.items():
        (root / sub).mkdir(parents=True)
        starts = {(w, r): t for w, recs in wells.items() for r in range(len(recs))}
        syn.write_maxwell_file(root / sub / "data.raw.h5", wells, n_samples=2000, start_times=starts,
                               chip_id="1234", trigger=trigger)
    return tmp_path / "raw"


def test_axon_scans_are_told_apart_from_activity_scans(session):
    root = session / "251020" / "chip1234"
    assert is_axon_scan(root / "AxonTracking/000011/data.raw.h5", "well000")
    assert not is_axon_scan(root / "ActivityScan/000009/data.raw.h5", "well000")
    assert not is_axon_scan(root / "Network/000010/data.raw.h5", "well000")
    found = find_axon_scans(discover(session) + discover(session))  # duplicates counted once
    assert list(found) == [("1234", "well000")]
    assert len(found[("1234", "well000")]) == 2


def _scan(name, t):
    return AxonScan(name, "well000", 3, t, "1", "s")


def test_pairing_rules():
    a, b = _scan("a", "2025-10-20T08:00:00"), _scan("b", "2025-10-20T11:30:00")
    assert choose_axon_scan([a, b], "2025-10-20T10:00:00", "closest") is b
    assert choose_axon_scan([a, b], "2025-10-20T09:00:00", "closest") is a
    assert choose_axon_scan([a, b], "2025-10-20T09:00:00", "after") is b
    assert choose_axon_scan([a], "2025-10-20T12:00:00", "after") is a  # none after: closest
    assert choose_axon_scan([a], None) is a
    assert choose_axon_scan([a, _scan("c", None)], "2025-10-20T09:00:00") is None
    assert choose_axon_scan([], "2025-10-20T09:00:00") is None
    assert choose_axon_scan([a, b], "2025-10-22T09:00:00", max_gap_h=24) is None  # too far
    assert choose_axon_scan([a, b], "2025-10-21T09:00:00", max_gap_h=24) is b


def test_scans_from_a_separate_search_path(session):
    net = session / "251020" / "chip1234" / "Network" / "000010" / "data.raw.h5"
    alone = {p.stream_id: p for p in plan_wells(net, resolve_config({"scans": {"enabled": True}}))}
    assert alone["well000"].scan is None  # the scans are not under the raw path
    cfg = resolve_config({"scans": {"enabled": True, "search_path": str(session)}})
    paired = {p.stream_id: p for p in plan_wells(net, cfg)}
    assert paired["well000"].scan["path"].replace("\\", "/").endswith("AxonTracking/000011/data.raw.h5")
    cfg = resolve_config({"scans": {"enabled": True, "search_path": str(session), "max_gap_h": 0.5}})
    assert {p.stream_id: p for p in plan_wells(net, cfg)}["well000"].scan is None


def test_plan_wells_pairs_scans_only_when_enabled(session):
    off = plan_wells(session, resolve_config())
    assert all(p.scan is None for p in off)
    on = {p.stream_id: p for p in plan_wells(session, resolve_config({"scans": {"enabled": True}}))}
    assert on["well000"].scan["path"].replace("\\", "/").endswith("AxonTracking/000011/data.raw.h5")
    assert on["well000"].scan["n_configurations"] == 3
    assert on["well000"].scan["identity"]["size"] > 0
    assert on["well001"].scan is None  # no axon scan of that well
    assert on["well000"].info()["scan"] == on["well000"].scan


def test_scan_stages_only_for_paired_wells():
    names = [s.name for s in stages_for({"workflow": "raw", "scan": {"path": "x"}})]
    assert names[-4:] == ["scan_sort", "scan_units", "match", "axon_features"]
    assert "scan_sort" not in [s.name for s in stages_for({"workflow": "raw", "scan": None})]
    assert "scan_sort" not in [s.name for s in stages_for({"workflow": "existing"})]
    by = {s.name: s for s in get_stages("raw", scans=True)}
    assert by["scan_sort"].env == "sorting" and by["scan_sort"].resources == "gpu"
    assert set(by["scan_units"].depends_on) == {"scan_sort", "prepare", "analyze"}
    assert set(by["axon_features"].depends_on) == {"scan_units", "match"}


@pytest.mark.parametrize("start, expected", [
    ("features", {"features"}),
    ("analyze", {"analyze", "split", "features", "scan_units", "match", "axon_features"}),
    ("prepare", {"prepare", "sort", "curate", "analyze", "split", "features", "scan_units", "match",
                 "axon_features"}),
    ("scan_sort", {"scan_sort", "scan_units", "match", "axon_features"}),
    ("scan_units", {"scan_units", "match", "axon_features"}),
    ("match", {"match", "axon_features"}),
    ("axon_features", {"axon_features"}),
])
def test_rerun_from_a_stage_forces_only_its_branch_and_dependents(start, expected):
    assert forced_stages(get_stages("raw", scans=True), start) == expected


def test_scan_stage_keys_follow_scan_settings():
    by = {s.name: s for s in get_stages("raw", scans=True)}
    well = {"scan": {"path": "p", "stream_id": "well000", "identity": {"size": 1}}}

    def params(stage, **scans):
        return by[stage].params({"run": resolve_config({"scans": {"enabled": True, **scans}}),
                                 "well": well})

    assert params("scan_sort") == params("scan_sort", sparse_z=4.0)  # extraction setting
    assert params("scan_sort") == params("scan_sort", sparse_null_share=0.05)
    assert params("scan_units") != params("scan_units", sparse_null_share=0.05)
    assert params("scan_sort") != params("scan_sort", sorter_overrides={"Th_learned": 5})
    assert params("scan_units") != params("scan_units", sparse_z=4.0)
    assert params("scan_units") == params("scan_units", sorter_overrides={"Th_learned": 5})
    assert params("scan_sort")["scan"]["path"] == "p"
    assert params("scan_units") == params("scan_units", match={"min_score": 0.8})
    assert params("match") != params("match", match={"min_score": 0.8})
    for stage in ("scan_sort", "scan_units", "match"):
        assert params(stage) == params(stage, footprint={"z_threshold": 6.0})
    assert params("axon_features") != params("axon_features", footprint={"z_threshold": 6.0})
    assert params("axon_features") == params("axon_features", match={"min_score": 0.8})
    tree = {"velocity": "tree"}
    assert "tree" not in params("axon_features")  # off by default
    assert params("axon_features", footprint=tree) != params("axon_features", footprint={**tree, "tree": {"z_min": 3.0}})
    assert params("axon_features", footprint=tree)["tree"]["max_ratio"] == "inf"  # JSON-safe


def test_unknown_match_settings_are_rejected():
    with pytest.raises(ValueError, match="min_scor"):
        resolve_config({"scans": {"match": {"min_scor": 0.8}}})
    with pytest.raises(ValueError, match="z_thresh"):
        resolve_config({"scans": {"footprint": {"z_thresh": 6}}})


def test_layout_mismatch_is_warned(tmp_path, caplog):
    root = tmp_path / "raw" / "251020" / "chip1"
    root.mkdir(parents=True)
    sparse = syn.block(range(0, 200, 5), range(0, 100, 5))
    for name, els, t in (("a.raw.h5", NET_ELS, "2025-10-20 10:00:00"),
                         ("b.raw.h5", sparse, "2025-10-20 11:00:00")):
        syn.write_maxwell_file(root / name, {"well000": [els]}, n_samples=2000,
                               start_times={("well000", 0): t}, chip_id="1")
    with caplog.at_level(logging.WARNING):
        plan_wells(tmp_path / "raw", resolve_config())
    assert "share only" in caplog.text


def test_network_templates_from_analyze_output():
    pytest.importorskip("axon_tracking")
    from deephys.acquisition.scans import network_templates

    T = np.zeros((3, 30, 4), np.float32)
    T[0, 10, 1] = T[1, 10, 2] = -50  # aligned troughs at sample 10
    T[2, 25, 3] = -50  # misaligned: left out
    templates = SimpleNamespace(templates_uv=T, channel_ids=np.array(["0", "1", "2", "3"]),
                                peak_channel=np.array([1, 2, 3]), unit_ids=np.array([5, 6, 7]))
    electrodes = np.array([100, 101, 102, 103])
    net = network_templates(templates, electrodes, 10000.0)
    np.testing.assert_array_equal(net.unit_ids, [5, 6])
    assert net.nbefore == 10 and net.fs == 10000.0
    np.testing.assert_array_equal(net.soma_electrodes, [101, 102])


def test_axon_features_stage_joins_scan_features_to_network_units(tmp_path, monkeypatch):
    import pandas as pd

    import deephys.acquisition.scans as scans_mod
    from deephys.pipeline import workflow

    els = np.arange(30, 60, dtype=np.int64)  # one row of electrodes
    t = np.arange(40)
    vals = np.zeros((40, len(els)))
    vals[:, :10] = -50 * np.exp(-0.5 * ((t - 10) / 1.0) ** 2)[:, None]  # signal on 10 electrodes
    units = SimpleNamespace(
        unit_ids=np.array([3, 4]), soma_electrode=np.array([30, 40]), n_spikes=np.array([100, 100]),
        config_spikes=np.array([[100], [100]]), config_electrodes=[els], offsets=np.array([0, 30, 60]),
        electrodes=np.tile(els, 2), values=np.concatenate([vals.T, np.zeros_like(vals).T]).astype(np.float16),
        null_values=np.zeros((60, 40), np.float16), counts=np.full(60, 100), noise=np.ones(60),
        sampling_frequency=10000.0, nbefore=10)
    monkeypatch.setattr(scans_mod, "load_scan_units", lambda folder, outputs: units)
    (tmp_path / "match").mkdir()
    pd.DataFrame({"network_unit": [10, 11, 12], "match_class": ["template", "unmatched", "off_fixed"],
                  "scan_unit": [3, None, None], "score": [0.9, np.nan, np.nan]}).to_parquet(
        tmp_path / "match" / "network_matches.parquet", index=False)

    def stage_folder(name):
        (tmp_path / name).mkdir(exist_ok=True)
        return tmp_path / name

    ctx = SimpleNamespace(folder=tmp_path, config={"run": resolve_config({"scans": {"enabled": True}})},
                          upstream_outputs={"scan_units": {}, "match": {
                              "network_matches": "match/network_matches.parquet"}},
                          stage_folder=stage_folder)
    out = workflow.stage_axon_features(ctx)
    assert out["n_scan_units"] == 2 and out["n_with_signal"] == 1
    assert out["null_signal_electrodes_median"] == 0
    table = pd.read_parquet(tmp_path / out["unit_features"])
    assert list(table["network_unit"]) == [10, 11, 12]
    assert table.loc[0, "AxonSignalElectrodes"] == 10
    assert table.loc[1:, "AxonSignalElectrodes"].isna().all()
    assert len(pd.read_parquet(tmp_path / out["scan_features"])) == 2
