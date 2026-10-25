import threading
import time

import pytest

import synthetic_maxwell as syn
from deephys.cli import _check_out
from deephys.config.schema import resolve_config
from deephys.pipeline import workflow
from deephys.pipeline.manifest import Manifest, StageStatus
from deephys.pipeline.runner import LocalRunner
from deephys.pipeline.workflow import plan_wells


@pytest.fixture
def raw_session(tmp_path):
    """One session folder, one chip, two wells, two network files in reverse name order."""
    session = tmp_path / "raw" / "251020" / "chip1234"
    session.mkdir(parents=True)
    els = syn.block(range(20, 26), range(10, 12))
    for name, t, seed in (("a_late.raw.h5", "2025-10-20 12:00:00", 1),
                          ("b_early.raw.h5", "2025-10-20 10:00:00", 2)):
        syn.write_maxwell_file(
            session / name, {"well000": [els], "well001": [els]}, n_samples=4000,
            start_times={("well000", 0): t, ("well001", 0): t}, chip_id="1234", seed=seed)
    return tmp_path / "raw"


def test_plan_wells_groups_and_orders(raw_session):
    plans = plan_wells(raw_session, resolve_config())
    assert [p.stream_id for p in plans] == ["well000", "well001"]
    assert len({p.well_id for p in plans}) == 2
    for p in plans:
        assert [i["path"].rsplit("\\", 1)[-1].rsplit("/", 1)[-1] for i in p.inputs] == [
            "b_early.raw.h5", "a_late.raw.h5"]
        assert all(i["identity"]["size"] > 0 for i in p.inputs)


def _config(**runner):
    return resolve_config({"runner": {"cpu_workers": 2, "gpus": [], **runner}})


def test_prepare_in_subprocess_and_skip_on_rerun(raw_session, tmp_path):
    out = tmp_path / "out"
    plans = plan_wells(raw_session, _config())
    runner = LocalRunner(_config(), out)
    res = runner.run(plans, stop_after="prepare")
    for p in plans:
        m = res[p.well_id]
        assert m.stages["prepare"].status is StageStatus.DONE, m.stages["prepare"].error
        segs = m.stages["prepare"].outputs["segments"]
        assert len(segs["segments"]) == 2
        assert (out / "wells" / p.well_id / "logs" / "prepare.log").exists()
    started = {k: v.stages["prepare"].started for k, v in res.items()}
    res2 = LocalRunner(_config(), out).run(plans, stop_after="prepare")
    assert {k: v.stages["prepare"].started for k, v in res2.items()} == started


def _fake_downstream(monkeypatch, sort_fn=None):
    def ok(name):
        return lambda ctx: {"stage": name}

    monkeypatch.setattr(workflow, "stage_sort", sort_fn or ok("sort"))
    for name in ("curate", "analyze", "split", "features"):
        monkeypatch.setattr(workflow, f"stage_{name}", ok(name))


def test_failure_is_recorded_per_well(raw_session, tmp_path, monkeypatch):
    plans = plan_wells(raw_session, _config())
    bad = plans[0].well_id

    def sort(ctx):
        if ctx.well_id == bad:
            raise RuntimeError("CUDA out of memory")
        return {"stage": "sort"}

    _fake_downstream(monkeypatch, sort)
    res = LocalRunner(_config(mode="inline"), tmp_path / "out").run(plans)
    assert res[bad].stages["sort"].status is StageStatus.FAILED
    assert "CUDA out of memory" in res[bad].stages["sort"].error
    assert "curate" not in res[bad].stages
    good = res[plans[1].well_id]
    assert all(good.stages[s].status is StageStatus.DONE for s in workflow.STAGE_ORDER)
    assert Manifest.load(tmp_path / "out" / "wells" / bad).stages["sort"].status is StageStatus.FAILED


def test_one_sort_per_gpu(raw_session, tmp_path, monkeypatch):
    lock, active, peak = threading.Lock(), [0], [0]

    def sort(ctx):
        with lock:
            active[0] += 1
            peak[0] = max(peak[0], active[0])
        time.sleep(0.3)
        with lock:
            active[0] -= 1
        return {}

    _fake_downstream(monkeypatch, sort)
    plans = plan_wells(raw_session, _config())
    LocalRunner(_config(mode="inline", gpus=[0], cpu_workers=4), tmp_path / "out").run(plans)
    assert peak[0] == 1


def test_changed_analysis_parameter_reruns_only_downstream(raw_session, tmp_path, monkeypatch):
    calls = []

    def rec(name):
        def fn(ctx):
            calls.append(name)
            return {}
        return fn

    for name in ("sort", "curate", "analyze", "split", "features"):
        monkeypatch.setattr(workflow, f"stage_{name}", rec(name))
    plans = plan_wells(raw_session, _config())[:1]
    LocalRunner(_config(mode="inline"), tmp_path / "out").run(plans)
    assert calls == ["sort", "curate", "analyze", "split", "features"]
    cfg = resolve_config({"runner": {"mode": "inline", "gpus": []},
                          "analyze": {"highpass_hz": 300.0}})
    LocalRunner(cfg, tmp_path / "out").run(plans)
    assert calls[5:] == ["analyze", "features"]


def test_out_must_not_be_inside_input(tmp_path):
    raw = tmp_path / "raw"
    raw.mkdir()
    with pytest.raises(SystemExit):
        _check_out(raw / "results", str(raw), None)
    _check_out(tmp_path / "results", str(raw), None)
