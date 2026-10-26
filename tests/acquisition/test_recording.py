import json

import numpy as np
import pytest

import synthetic_maxwell as syn
from deephys.acquisition import maxwell as mx
from deephys.acquisition import recording as rc


@pytest.fixture
def write(tmp_path):
    def _write(name, **kw):
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        syn.write_maxwell_file(path, **kw)
        return path

    return _write


# ------------------------------------------------------------------- loading


def test_load_well_current_and_legacy(write, electrodes):
    cur = write("cur.raw.h5", wells={"well000": [electrodes["first"]]}, n_samples=1500)
    old = write("old.raw.h5", wells={"well000": [electrodes["first"]]}, n_samples=1500, layout="legacy")
    for path in (cur, old):
        rec = rc.load_well(path, "well000", "rec0000")
        assert rec.get_dtype() == np.uint16
        assert rec.get_num_samples() == 1500
        assert rec.get_sampling_frequency() == syn.FS
        np.testing.assert_array_equal(rc.get_electrode_ids(rec), electrodes["first"])
        assert rec.get_annotation("source_file") == str(path)
    gain = rc.load_well(cur, "well000", "rec0000").get_channel_gains()
    np.testing.assert_allclose(gain, syn.LSB * 1e6)


def test_load_well_requires_rec_name_for_current(write, electrodes):
    path = write("cur.raw.h5", wells={"well000": [electrodes["first"]]})
    with pytest.raises(ValueError):
        rc.load_well(path, "well000", None)


def test_plugin_installed_only_when_needed(write, electrodes, monkeypatch):
    path = write("cur.raw.h5", wells={"well000": [electrodes["first"]]}, compression="gzip")
    # gzip ships with HDF5: no plugin needed, and the autouse fixture fails on any install
    assert not rc.needs_plugin(path, "well000", "rec0000")
    rc.load_well(path, "well000", "rec0000")

    calls = []
    monkeypatch.setattr(rc, "install_maxwell_plugin", lambda: calls.append(1))
    monkeypatch.setattr(rc, "needs_plugin", lambda *a: True)
    rc.load_well(path, "well000", "rec0000")
    assert calls == [1]


def test_plugin_retry_after_oserror(write, electrodes, monkeypatch):
    path = write("cur.raw.h5", wells={"well000": [electrodes["first"]]})
    real, state = rc._read, {"n": 0, "installed": 0}

    def flaky(*args):
        state["n"] += 1
        if state["n"] == 1:
            raise OSError("filter not available")
        return real(*args)

    monkeypatch.setattr(rc, "_read", flaky)
    monkeypatch.setattr(rc, "install_maxwell_plugin", lambda: state.update(installed=1))
    rc.load_well(path, "well000", "rec0000")
    assert state == {"n": 2, "installed": 1}


# ---------------------------------------------------------------- saturation


def test_saturated_channels_both_stuck_values(write, electrodes):
    els = electrodes["first"]
    path = write("sat.raw.h5", wells={"well000": [els]},
                 saturate={("well000", 0): {"low": [1], "high": [4]}}, n_samples=3000)
    rec = rc.load_well(path, "well000", "rec0000")
    sat = rc.find_saturated_channels(rec, bit_depth=10)
    assert sorted(sat.astype(int)) == [1, 4]
    assert len(rc.find_saturated_channels(rc.load_well(path, "well000", "rec0000"), threshold=0.9)) == 0


def test_saturated_channels_respect_bit_depth(tmp_path):
    # a 12-bit ADC stored as uint16: 1023 is an ordinary value, 4095 is the ceiling
    import h5py

    path = tmp_path / "b12.raw.h5"
    syn.write_maxwell_file(path, wells={"well000": [syn.block(range(3), range(2))]}, n_samples=2000)
    with h5py.File(path, "r+") as h5:
        raw = h5["wells/well000/rec0000/groups/routed/raw"]
        data = raw[()]
        data[0, :] = 1023
        data[1, :] = 4095
        raw[...] = data
    rec = rc.load_well(path, "well000", "rec0000")
    assert list(rc.find_saturated_channels(rec, bit_depth=10).astype(int)) == [0]
    assert list(rc.find_saturated_channels(rec, bit_depth=12).astype(int)) == [1]


def test_saturation_is_evaluated_before_sign_conversion(write, electrodes):
    path = write("sat.raw.h5", wells={"well000": [electrodes["first"]]},
                 saturate={("well000", 0): {"low": [0], "high": [2]}}, n_samples=3000)
    rec = rc.load_well(path, "well000", "rec0000")
    assert sorted(rc.find_saturated_channels(rec).astype(int)) == [0, 2]

    signed = rc.to_signed(rec)
    assert signed.get_dtype() == np.int16
    # stuck-low channels sit at -512 after conversion, so 0 / 1023 tests no longer see them
    traces = signed.get_traces(return_in_uV=False)
    assert traces[:, 0].min() == -512 and traces[:, 2].max() == 511
    with pytest.raises(ValueError, match="before to_signed"):
        rc.find_saturated_channels(signed)


def test_prepare_experiment_flags_saturation_before_conversion(write, electrodes, tmp_path):
    els = electrodes["first"]
    write("240610/a.raw.h5", wells={"well000": [els]}, chip_id="c",
          saturate={("well000", 0): {"low": [3]}},
          start_times={("well000", 0): "2024-06-10 08:00:00"})
    write("240610/b.raw.h5", wells={"well000": [els]}, chip_id="c",
          start_times={("well000", 0): "2024-06-10 09:00:00"})
    (exp,) = mx.group_sessions(mx.discover(tmp_path))
    _, _, saturated = rc.prepare_experiment(exp)
    np.testing.assert_array_equal(saturated, [els[3]])


# ------------------------------------------------------------------- windows


def test_apply_windows(write, electrodes):
    path = write("w.raw.h5", wells={"well000": [electrodes["first"]]}, n_samples=4000)  # 0.2 s
    rec = rc.load_well(path, "well000", "rec0000")
    cut = rc.apply_windows(rec, (0.05, 0.15))
    assert cut.get_num_samples() == 2000
    np.testing.assert_array_equal(cut.get_traces(), rec.get_traces(start_frame=1000, end_frame=3000))
    assert cut.get_annotation("window_s") == [0.05, 0.15]
    assert rc.apply_windows(rec, None) is rec
    open_end = rc.apply_windows(rec, [(0.1, None)])
    assert open_end.get_num_samples() == 2000


@pytest.mark.parametrize("window", [(-0.1, 0.1), (0.1, 0.1), (0.15, 0.1), (0.0, 0.3)])
def test_apply_windows_invalid(write, electrodes, window):
    path = write("w.raw.h5", wells={"well000": [electrodes["first"]]}, n_samples=4000)
    rec = rc.load_well(path, "well000", "rec0000")
    with pytest.raises(ValueError):
        rc.apply_windows(rec, window)


def test_apply_windows_wrong_count(write, electrodes):
    path = write("w.raw.h5", wells={"well000": [electrodes["first"]]})
    rec = rc.load_well(path, "well000", "rec0000")
    with pytest.raises(ValueError):
        rc.apply_windows(rec, [(0, 0.05), (0, 0.05)])


# -------------------------------------------------------- electrodes, compat


def _two(write, electrodes, **kw2):
    p1 = write("a.raw.h5", wells={"well000": [electrodes["first"]]}, n_samples=2000)
    p2 = write("b.raw.h5", wells={"well000": [electrodes["second"]]}, n_samples=3000, **kw2)
    return [rc.load_well(p, "well000", "rec0000") for p in (p1, p2)]


def test_intersect_common_electrodes(write, electrodes):
    first, second = _two(write, electrodes)
    recs = rc.intersect_common_electrodes([first, second])
    common = np.sort(electrodes["common"])
    for rec in recs:
        np.testing.assert_array_equal(rc.get_electrode_ids(rec), common)
        assert list(rec.get_channel_ids()) == list(range(len(common)))
        assert rec.get_dtype() == np.uint16
    # data follow the electrode, not the channel position
    el = common[2]
    np.testing.assert_array_equal(
        recs[1].get_traces()[:, 2],
        second.get_traces()[:, np.flatnonzero(electrodes["second"] == el)[0]],
    )
    np.testing.assert_array_equal(
        recs[0].get_traces()[:, 2],
        first.get_traces()[:, np.flatnonzero(electrodes["first"] == el)[0]],
    )


def test_intersect_edge_cases(write, electrodes, tmp_path):
    with pytest.raises(ValueError):
        rc.intersect_common_electrodes([])
    p1 = write("a.raw.h5", wells={"well000": [electrodes["a"]]})
    p2 = write("b.raw.h5", wells={"well000": [electrodes["b"]]})
    with pytest.raises(ValueError, match="share no electrode"):
        rc.intersect_common_electrodes([rc.load_well(p, "well000", "rec0000") for p in (p1, p2)])
    (single,) = rc.intersect_common_electrodes([rc.load_well(p1, "well000", "rec0000")])
    assert single.get_num_channels() == len(electrodes["a"])


def test_find_common_electrodes_axon_scan(write, electrodes):
    path = write("scan.raw.h5", wells={"well000": [electrodes["first"], electrodes["second"]]})
    rec_names, common, pos = rc.find_common_electrodes(path, "well000")
    assert rec_names == ["rec0000", "rec0001"]
    np.testing.assert_array_equal(np.sort(common), np.sort(electrodes["common"]))
    x, y = syn.electrode_xy(electrodes["b"])
    np.testing.assert_allclose(pos["x"][electrodes["b"]], x)
    np.testing.assert_allclose(pos["y"][electrodes["b"]], y)
    assert np.isnan(pos["x"][0])


def test_check_compatible_ok(write, electrodes):
    rc.check_compatible(_two(write, electrodes))


def test_check_compatible_gain_mismatch(write, electrodes):
    p1 = write("a.raw.h5", wells={"well000": [electrodes["first"]]})
    p2 = write("b.raw.h5", wells={"well000": [electrodes["first"]]}, lsb=2 * syn.LSB)
    recs = [rc.load_well(p, "well000", "rec0000") for p in (p1, p2)]
    with pytest.raises(ValueError, match="gain"):
        rc.check_compatible(recs)


def test_check_compatible_sampling_mismatch(write, electrodes):
    p1 = write("a.raw.h5", wells={"well000": [electrodes["first"]]})
    p2 = write("b.raw.h5", wells={"well000": [electrodes["first"]]}, fs=10000.0)
    recs = [rc.load_well(p, "well000", "rec0000") for p in (p1, p2)]
    with pytest.raises(ValueError, match="Sampling rate"):
        rc.check_compatible(recs)
    with pytest.raises(ValueError):
        rc.concatenate(recs)


# ------------------------------------------------------------- concatenation


def test_concatenate_segment_table(write, electrodes):
    recs = rc.intersect_common_electrodes(_two(write, electrodes))
    recs[1] = rc.apply_windows(recs[1], (0.0, 0.1))  # 2000 of 3000 samples
    rec, table = rc.concatenate(recs)
    assert rec.get_num_segments() == 1
    assert rec.get_num_samples() == 4000
    a, b = table.segments
    assert (a.start_frame, a.end_frame) == (0, 2000)
    assert (b.start_frame, b.end_frame) == (2000, 4000)
    assert a.window_s is None and b.window_s == (0.0, 0.1)
    assert a.rec_name == "rec0000" and a.stream_id == "well000"
    assert a.source_file.endswith("a.raw.h5") and b.source_file.endswith("b.raw.h5")
    assert a.sampling_frequency == syn.FS
    np.testing.assert_array_equal(
        rec.get_traces(start_frame=2000, end_frame=4000), recs[1].get_traces()
    )


def test_segment_table_json_round_trip(write, electrodes):
    recs = rc.intersect_common_electrodes(_two(write, electrodes))
    recs[0] = rc.apply_windows(recs[0], (0.02, 0.08))
    _, table = rc.concatenate(recs)
    restored = rc.SegmentTable.from_dict(json.loads(json.dumps(table.to_dict())))
    assert restored == table
    assert restored.segments[0].window_s == (0.02, 0.08)


# ----------------------------------------------------------- full experiment


def _experiment(write, electrodes, tmp_path):
    write("240610/a.raw.h5", wells={"well000": [electrodes["first"]]}, n_samples=2000, chip_id="c",
          start_times={("well000", 0): "2024-06-10 09:00:00"},
          saturate={("well000", 0): {"high": [0]}})
    write("240610/b.raw.h5", wells={"well000": [electrodes["second"]]}, n_samples=3000, chip_id="c",
          start_times={("well000", 0): "2024-06-10 08:00:00"})
    (exp,) = mx.group_sessions(mx.discover(tmp_path))
    return exp


def test_prepare_experiment_end_to_end(write, electrodes, tmp_path):
    exp = _experiment(write, electrodes, tmp_path)
    assert [f.path.name for f in exp.files] == ["b.raw.h5", "a.raw.h5"]  # time order
    rec, table, saturated = rc.prepare_experiment(exp, windows=[(0.0, 0.1), None])

    # channel 0 of "first" belongs to the non-shared block, so the common set is unchanged
    np.testing.assert_array_equal(saturated, [electrodes["first"][0]])
    assert rec.get_num_channels() == len(electrodes["common"])
    assert rec.get_dtype() == np.int16
    assert rec.get_num_samples() == 2000 + 2000
    first, second = table.segments
    assert first.source_file.endswith("b.raw.h5") and first.window_s == (0.0, 0.1)
    assert (second.start_frame, second.end_frame) == (2000, 4000)
    json.dumps(table.to_dict())


def test_prepare_experiment_removes_saturated_common_electrode(write, electrodes, tmp_path):
    els = electrodes["first"]
    idx = len(electrodes["a"])  # first common electrode in "first"
    write("240610/a.raw.h5", wells={"well000": [els]}, chip_id="c",
          saturate={("well000", 0): {"low": [idx]}},
          start_times={("well000", 0): "2024-06-10 08:00:00"})
    write("240610/b.raw.h5", wells={"well000": [electrodes["second"]]}, chip_id="c",
          start_times={("well000", 0): "2024-06-10 09:00:00"})
    (exp,) = mx.group_sessions(mx.discover(tmp_path))
    rec, _, saturated = rc.prepare_experiment(exp)
    np.testing.assert_array_equal(saturated, [els[idx]])
    assert rec.get_num_channels() == len(electrodes["common"]) - 1
    assert els[idx] not in rc.get_electrode_ids(rec)


def test_prepare_experiment_validates_windows(write, electrodes, tmp_path):
    exp = _experiment(write, electrodes, tmp_path)
    with pytest.raises(ValueError):
        rc.prepare_experiment(exp, windows=[None])
    with pytest.raises(ValueError):
        rc.prepare_experiment(exp, windows=[(0.0, 99.0), None])


def test_prepare_experiment_rejects_scan(write, electrodes):
    path = write("240610/scan.raw.h5", wells={"well000": [electrodes["first"], electrodes["second"]]})
    (raw,) = mx.discover(path)
    exp = mx.Experiment("s", None, "well000", (raw,))
    with pytest.raises(ValueError, match="not a network"):
        rc.prepare_experiment(exp)


def test_plugin_folder_registered_with_running_hdf5(tmp_path, monkeypatch):
    # HDF5 reads HDF5_PLUGIN_PATH only when h5py is imported; the folder must be added at runtime
    import h5py

    monkeypatch.setenv("HDF5_PLUGIN_PATH", str(tmp_path))
    n = h5py.h5pl.size()
    try:
        rc.register_plugin_folders()
        rc.register_plugin_folders()  # idempotent
        assert rc._plugin_search_path().count(str(tmp_path)) == 1
    finally:
        while h5py.h5pl.size() > n:
            h5py.h5pl.remove(h5py.h5pl.size() - 1)
