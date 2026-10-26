from pathlib import Path

import h5py
import pytest

import synthetic_maxwell as syn
from deephys.acquisition import maxwell as mx


def _write(path, **kw):
    path.parent.mkdir(parents=True, exist_ok=True)
    kw.setdefault("wells", {"well000": [syn.block(range(5), range(2))]})
    syn.write_maxwell_file(path, **kw)
    return path


def _bad_file(path):
    with h5py.File(path, "w") as h5:
        h5["something"] = 1


def test_discover_single_file_current_network(tmp_path):
    els = syn.block(range(3), range(2))
    f = _write(tmp_path / "a.raw.h5", wells={"well000": [els], "well001": [els]})
    (raw,) = mx.discover(f)
    assert raw.layout == "current"
    assert [w.stream_id for w in raw.wells] == ["well000", "well001"]
    assert all(w.kind == "network" and len(w.rec_names) == 1 for w in raw.wells)


def test_discover_scan_kind(tmp_path):
    els = syn.block(range(3), range(2))
    f = _write(tmp_path / "scan.raw.h5", wells={"well000": [els, els, els]})
    (raw,) = mx.discover(f)
    assert raw.wells[0].kind == "scan"
    assert raw.wells[0].rec_names == ("rec0000", "rec0001", "rec0002")


def test_discover_legacy(tmp_path):
    f = _write(tmp_path / "old.raw.h5", layout="legacy")
    (raw,) = mx.discover(f)
    assert raw.layout == "legacy"
    assert raw.wells[0].stream_id == "well000"
    assert raw.wells[0].kind == "network"


def test_discover_folder_recursive_and_glob(tmp_path):
    _write(tmp_path / "d1" / "x.raw.h5")
    _write(tmp_path / "d2" / "sub" / "y.raw.h5", layout="legacy")
    (tmp_path / "d1" / "notes.txt").write_text("not a recording")
    found = mx.discover(tmp_path)
    assert [f.path.name for f in found] == ["x.raw.h5", "y.raw.h5"]
    assert {f.layout for f in found} == {"current", "legacy"}
    globbed = mx.discover(str(tmp_path / "d*" / "**" / "*.raw.h5"))
    assert {f.path.name for f in globbed} == {"x.raw.h5", "y.raw.h5"}
    one = mx.discover(str(tmp_path / "d1" / "*.raw.h5"))
    assert [f.path.name for f in one] == ["x.raw.h5"]


def test_discover_errors(tmp_path):
    with pytest.raises(FileNotFoundError):
        mx.discover(tmp_path / "missing.raw.h5")
    with pytest.raises(FileNotFoundError):
        mx.discover(str(tmp_path / "*.raw.h5"))
    _bad_file(tmp_path / "bad.raw.h5")
    with pytest.raises(ValueError):
        mx.discover(tmp_path)


def test_discover_skip_keeps_good_files(tmp_path):
    _write(tmp_path / "good.raw.h5")
    _bad_file(tmp_path / "bad.raw.h5")
    assert [f.path.name for f in mx.discover(tmp_path, on_error="skip")] == ["good.raw.h5"]


def test_metadata_current(tmp_path):
    f = _write(
        tmp_path / "a.raw.h5",
        n_samples=3000,
        chip_id="chip42",
        wellplate_id="plate7",
        start_times={("well000", 0): "2024-05-01 10:30:15"},
    )
    meta = mx.read_h5_metadata(f, "well000")
    assert meta["sampling_rate_hz"] == syn.FS
    assert meta["lsb_uv"] == pytest.approx(syn.LSB * 1e6)
    assert meta["chip_id"] == "chip42"
    assert meta["wellplate_id"] == "plate7"
    assert meta["start_time"] == "2024-05-01T10:30:15"
    assert meta["n_channels"] == 10
    assert meta["duration_s"] == pytest.approx(3000 / syn.FS)
    assert meta["layout"] == "current"


def test_metadata_maxtwo_plate_group_and_epoch_start(tmp_path):
    # As MaxLab writes MaxTwo files: plate ID in wellplate/id, start time in ms since the epoch
    f = _write(tmp_path / "a.raw.h5")
    with h5py.File(f, "a") as h5:
        h5["wellplate/id"] = [b"T000001"]
        h5["wellplate/version"] = [b"MaxTwo 24 multi-well MEA"]
        rec = h5["wells/well000"][next(iter(h5["wells/well000"]))]
        if "start_time" in rec:
            del rec["start_time"]
        rec["start_time"] = [1710776344313]
    meta = mx.read_h5_metadata(f, "well000")
    assert meta["wellplate_id"] == "T000001"
    assert meta["chip_id"] is None
    assert meta["start_time"] == "2024-03-18T15:39:04.313"


def test_metadata_missing_fields_are_none(tmp_path):
    f = _write(tmp_path / "a.raw.h5")
    meta = mx.read_h5_metadata(f, "well000")
    for key in ("chip_id", "wellplate_id", "start_time", "bit_depth", "gain"):
        assert meta[key] is None


def test_metadata_legacy(tmp_path):
    f = _write(
        tmp_path / "old.raw.h5",
        layout="legacy",
        chip_id="c1",
        start_times={("well000", 0): "2019-01-02 03:04:05"},
    )
    meta = mx.read_h5_metadata(f, "well000")
    assert meta["layout"] == "legacy"
    assert meta["lsb_uv"] == pytest.approx(syn.LSB * 1e6)
    assert meta["sampling_rate_hz"] is None  # not stored in legacy files
    assert meta["start_time"] == "2019-01-02T03:04:05"
    assert meta["chip_id"] == "c1"
    assert meta["n_channels"] == 10


def test_metadata_unknown_well(tmp_path):
    f = _write(tmp_path / "a.raw.h5")
    with pytest.raises(KeyError):
        mx.read_h5_metadata(f, "well009")


def _net(path, t=None, chip="chipA", well="well000", **kw):
    st = {(well, 0): t} if t else None
    wells = {well: [syn.block(range(4), range(2))]}
    return _write(path, chip_id=chip, start_times=st, wells=wells, **kw)


def test_group_sessions_orders_by_start_time(tmp_path):
    s = tmp_path / "240610"
    _net(s / "a_late.raw.h5", "2024-06-10 12:00:00")
    _net(s / "z_early.raw.h5", "2024-06-10 08:00:00")
    _net(s / "m_mid.raw.h5", "2024-06-10 10:00:00")
    (exp,) = mx.group_sessions(mx.discover(tmp_path))
    assert [f.path.name for f in exp.files] == ["z_early.raw.h5", "m_mid.raw.h5", "a_late.raw.h5"]
    assert exp.chip_id == "chipA" and exp.stream_id == "well000"
    assert Path(exp.session).name == "240610"


def test_group_sessions_falls_back_to_file_name(tmp_path):
    s = tmp_path / "20240610"
    _net(s / "b.raw.h5")
    _net(s / "a.raw.h5")
    (exp,) = mx.group_sessions(mx.discover(tmp_path))
    assert [f.path.name for f in exp.files] == ["a.raw.h5", "b.raw.h5"]


def test_group_sessions_never_across_sessions(tmp_path):
    _net(tmp_path / "240610" / "a.raw.h5", "2024-06-10 08:00:00")
    _net(tmp_path / "240611" / "a.raw.h5", "2024-06-11 08:00:00")
    exps = mx.group_sessions(mx.discover(tmp_path))
    assert len(exps) == 2
    assert all(len(e.files) == 1 for e in exps)
    assert exps[0].session != exps[1].session


def test_group_sessions_without_date_folder_uses_parent(tmp_path):
    _net(tmp_path / "runA" / "a.raw.h5", "2024-06-10 08:00:00")
    _net(tmp_path / "runB" / "a.raw.h5", "2024-06-10 09:00:00")
    assert len(mx.group_sessions(mx.discover(tmp_path))) == 2


def test_group_sessions_separates_chips_and_wells_and_skips_scans(tmp_path):
    s = tmp_path / "240610"
    _net(s / "a.raw.h5", "2024-06-10 08:00:00", chip="c1")
    _net(s / "b.raw.h5", "2024-06-10 09:00:00", chip="c2")
    _net(s / "c.raw.h5", "2024-06-10 10:00:00", chip="c1", well="well001")
    els = syn.block(range(3), range(2))
    _write(s / "scan.raw.h5", chip_id="c1", wells={"well000": [els, els]})
    exps = mx.group_sessions(mx.discover(tmp_path))
    assert sorted((e.chip_id, e.stream_id, len(e.files)) for e in exps) == [
        ("c1", "well000", 1),
        ("c1", "well001", 1),
        ("c2", "well000", 1),
    ]


def test_group_sessions_wellplate_fallback_and_legacy(tmp_path):
    s = tmp_path / "240610"
    _write(s / "a.raw.h5", wellplate_id="P1", start_times={("well000", 0): "2024-06-10 08:00:00"})
    _write(
        s / "b.raw.h5",
        wellplate_id="P1",
        layout="legacy",
        start_times={("well000", 0): "2024-06-10 07:00:00"},
    )
    (exp,) = mx.group_sessions(mx.discover(tmp_path))
    assert exp.chip_id == "P1"
    assert [f.path.name for f in exp.files] == ["b.raw.h5", "a.raw.h5"]


def test_session_of_date_folder_and_fallback(tmp_path):
    f = tmp_path / "240610" / "chip1" / "x.raw.h5"
    f.parent.mkdir(parents=True)
    f.touch()
    assert Path(mx.session_of(f)).name == "240610"
    assert Path(mx.session_of(f, "parent")).name == "chip1"
    g = tmp_path / "plain" / "x.raw.h5"
    g.parent.mkdir()
    g.touch()
    assert Path(mx.session_of(g)).name == "plain"
    # MaxLab's own layout: <date>/<plate>/<assay>/<run>/data.raw.h5
    h = tmp_path / "240318" / "T000001" / "Network" / "000062" / "data.raw.h5"
    h.parent.mkdir(parents=True)
    h.touch()
    assert Path(mx.session_of(h)).name == "240318"
    with pytest.raises(ValueError):
        mx.session_of(g, "other")
