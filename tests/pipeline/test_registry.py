import multiprocessing
import sqlite3
from pathlib import Path

import pytest

from deephys.pipeline.manifest import Manifest, StageStatus
from deephys.pipeline.registry import DB_NAME, Registry


def _manifest(well_id, stages):
    """Manifest with the given stages: name -> status."""
    m = Manifest(well_id=well_id, config={})
    for name, status in stages.items():
        m.start(name, f"key-{name}")
        if status is StageStatus.DONE:
            m.finish(name, {})
        elif status is StageStatus.FAILED:
            m.fail(name, "boom")
    return m


def _upsert_worker(args):
    """Top-level so that spawned worker processes can import it."""
    root, worker = args
    with Registry(root) as reg:
        for i in range(10):
            well_id = f"w{worker}_{i}"
            m = _manifest(well_id, {"sorting": StageStatus.DONE})
            reg.upsert(m, Path(root) / "wells" / well_id,
                       info={"session": "s1", "chip_id": "c1", "stream_id": "well000"})
        shared = _manifest("shared", {"sorting": StageStatus.DONE})
        reg.upsert(shared, Path(root) / "wells" / "shared")
    return worker


def test_upsert_and_get(tmp_path):
    with Registry(tmp_path) as reg:
        folder = tmp_path / "chip1" / "well000"
        m = _manifest("chip1_well000", {"sorting": StageStatus.DONE,
                                        "curation": StageStatus.FAILED})
        reg.upsert(m, folder, info={"session": "2024-01-19", "chip_id": "chip1",
                                    "stream_id": "well000"},
                   metadata={"condition": "ctrl", "dose": 10})
        row = reg.get("chip1_well000")
    assert row["folder"] == "chip1/well000"
    assert row["session"] == "2024-01-19"
    assert row["chip_id"] == "chip1"
    assert row["stream_id"] == "well000"
    assert row["stages"]["sorting"]["status"] == "done"
    assert row["stages"]["curation"]["status"] == "failed"
    assert row["stages"]["curation"]["error"] == "boom"
    assert row["metadata"] == {"condition": "ctrl", "dose": 10}


def test_update_replaces_stages_and_metadata(tmp_path):
    folder = tmp_path / "w1"
    with Registry(tmp_path) as reg:
        reg.upsert(_manifest("w1", {"sorting": StageStatus.FAILED, "curation": StageStatus.DONE}),
                   folder, metadata={"condition": "ctrl", "old": 1})
        reg.upsert(_manifest("w1", {"sorting": StageStatus.DONE}), folder,
                   metadata={"condition": "drug"})
        row = reg.get("w1")
        assert set(row["stages"]) == {"sorting"}
        assert row["stages"]["sorting"]["status"] == "done"
        assert row["metadata"] == {"condition": "drug"}
        assert len(reg.wells()) == 1


def test_wells_filter_by_stage_and_status(tmp_path):
    with Registry(tmp_path) as reg:
        reg.upsert(_manifest("a", {"sorting": StageStatus.DONE}), tmp_path / "a")
        reg.upsert(_manifest("b", {"sorting": StageStatus.FAILED}), tmp_path / "b")
        reg.upsert(_manifest("c", {"sorting": StageStatus.DONE, "curation": StageStatus.DONE}),
                   tmp_path / "c")
        reg.upsert(_manifest("d", {}), tmp_path / "d")

        assert list(reg.wells()["well_id"]) == ["a", "b", "c", "d"]
        assert list(reg.wells(stage="sorting")["well_id"]) == ["a", "b", "c"]
        done = reg.wells(stage="sorting", status="done")
        assert list(done["well_id"]) == ["a", "c"]
        assert set(done["status"]) == {"done"}
        assert list(reg.wells(stage="sorting", status=StageStatus.FAILED)["well_id"]) == ["b"]
        assert list(reg.wells(stage="curation", status="done")["well_id"]) == ["c"]
        assert reg.wells(stage="analysis", status="done").empty


def test_status_filter_needs_stage(tmp_path):
    with Registry(tmp_path) as reg:
        with pytest.raises(ValueError, match="needs a stage"):
            reg.wells(status="done")
        with pytest.raises(ValueError):
            reg.wells(stage="sorting", status="bogus")


def test_get_missing_well_raises(tmp_path):
    with Registry(tmp_path) as reg:
        with pytest.raises(KeyError):
            reg.get("nope")


def test_remove(tmp_path):
    with Registry(tmp_path) as reg:
        reg.upsert(_manifest("a", {"sorting": StageStatus.DONE}), tmp_path / "a",
                   metadata={"x": 1})
        assert reg.remove("a") is True
        assert reg.remove("a") is False
        assert reg.wells().empty
        with sqlite3.connect(tmp_path / DB_NAME) as conn:
            assert conn.execute("SELECT COUNT(*) FROM stages").fetchone()[0] == 0
            assert conn.execute("SELECT COUNT(*) FROM metadata").fetchone()[0] == 0


def test_folder_outside_root_raises(tmp_path):
    root = tmp_path / "out"
    with Registry(root) as reg:
        with pytest.raises(ValueError, match="outside the registry root"):
            reg.upsert(_manifest("a", {}), tmp_path / "elsewhere" / "a")
        assert reg.wells().empty


def test_unknown_info_key_raises(tmp_path):
    with Registry(tmp_path) as reg:
        with pytest.raises(ValueError, match="Unknown info keys"):
            reg.upsert(_manifest("a", {}), tmp_path / "a", info={"color": "red"})


def test_database_location_and_journal(tmp_path):
    with Registry(tmp_path) as reg:
        assert reg.path == tmp_path / DB_NAME
        mode = reg._conn.execute("PRAGMA journal_mode").fetchone()[0]
    # Rollback journal, not WAL: WAL's shared memory does not work on network filesystems.
    assert mode.lower() == "delete"


def test_rebuild_from_manifests(tmp_path):
    root = tmp_path / "out"
    a = _manifest("chip1_well000", {"sorting": StageStatus.DONE})
    a.config = {"well": {"session": "s1", "chip_id": "chip1", "stream_id": "well000",
                         "metadata": {"condition": "ctrl"}}}
    a.save(root / "chip1" / "well000")
    b = _manifest("chip1_well001", {"sorting": StageStatus.FAILED})
    b.save(root / "chip1" / "well001")

    with Registry(root) as reg:
        reg.upsert(_manifest("stale", {}), root / "stale")  # dropped by rebuild
        assert reg.rebuild() == 2
        assert list(reg.wells()["well_id"]) == ["chip1_well000", "chip1_well001"]
        first = reg.get("chip1_well000")
        assert first["session"] == "s1"
        assert first["metadata"] == {"condition": "ctrl"}
        second = reg.get("chip1_well001")
        assert second["session"] is None
        assert second["metadata"] == {}
        assert second["stages"]["sorting"]["status"] == "failed"
        assert list(reg.wells(stage="sorting", status="done")["well_id"]) == ["chip1_well000"]


def test_rebuild_rejects_duplicate_well_ids_and_keeps_index(tmp_path):
    root = tmp_path / "out"
    _manifest("dup", {}).save(root / "a")
    _manifest("dup", {}).save(root / "b")
    with Registry(root) as reg:
        reg.upsert(_manifest("kept", {}), root / "kept")
        with pytest.raises(ValueError, match="two folders"):
            reg.rebuild()
        assert list(reg.wells()["well_id"]) == ["kept"]


def test_concurrent_upserts_from_pool(tmp_path):
    root = tmp_path / "out"
    ctx = multiprocessing.get_context("spawn")
    with ctx.Pool(4) as pool:
        done = pool.map(_upsert_worker, [(str(root), w) for w in range(4)])
    assert sorted(done) == [0, 1, 2, 3]
    with Registry(root) as reg:
        wells = reg.wells()
        assert len(wells) == 4 * 10 + 1
        assert len(reg.wells(stage="sorting", status="done")) == 41
        assert reg.get("w2_7")["session"] == "s1"
