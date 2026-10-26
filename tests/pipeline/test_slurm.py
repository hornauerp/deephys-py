"""SLURM runner: configuration, submission plan, dependencies, skipping and an end-to-end run.

There is no cluster here: a recording executor stands in for submitit's SLURM executor, and
submitit's debug executor runs the tasks in this process.
"""

import argparse
from pathlib import Path

import pytest
from pydantic import ValidationError

import synthetic_maxwell as syn
from deephys.cli import _localize
from deephys.config.schema import resolve_config, time_to_minutes
from deephys.pipeline import workflow
from deephys.pipeline.manifest import Manifest, StageStatus
from deephys.pipeline.paths import PathMapper, localize
from deephys.pipeline.registry import Registry
from deephys.pipeline.slurm import (SlurmRunner, StageTask, plan_arrays, run_stage_task,
                                    stage_parameters)
from deephys.pipeline.workflow import STAGE_ORDER, get_stages, plan_wells

STAGES = list(STAGE_ORDER)


@pytest.fixture
def raw_session(tmp_path):
    session = tmp_path / "raw" / "251020" / "chip1234"
    session.mkdir(parents=True)
    els = syn.block(range(20, 26), range(10, 12))
    for name, t, seed in (("a_late.raw.h5", "2025-10-20 12:00:00", 1),
                          ("b_early.raw.h5", "2025-10-20 10:00:00", 2)):
        syn.write_maxwell_file(
            session / name, {"well000": [els], "well001": [els]}, n_samples=4000,
            start_times={("well000", 0): t, ("well001", 0): t}, chip_id="1234", seed=seed)
    return tmp_path / "raw"


def _config(runner=None, **over):
    return resolve_config({"runner": {"mode": "slurm", "gpus": [], **(runner or {})}, **over})


def _fake_stages(monkeypatch, calls=None, fail=None):
    def make(name):
        def fn(ctx):
            if calls is not None:
                calls.append((ctx.well_id, name))
            if fail and fail(ctx.well_id, name):
                raise RuntimeError("CUDA out of memory")
            return {"stage": name}
        return fn

    for name in ("sort", "curate", "analyze", "split", "features"):
        monkeypatch.setattr(workflow, f"stage_{name}", make(name))


# ---- configuration ---------------------------------------------------------------------
def test_config_defaults_and_validation():
    cfg = resolve_config({"runner": {"mode": "slurm"}})
    slurm = cfg.runner.slurm
    assert slurm.resources.sort.gpus == 1 and slurm.resources.curate.gpus == 0
    assert slurm.log_folder is None and slurm.setup == ()
    for bad in ({"slurm": {"partition": "gpu"}},  # unknown key
                {"slurm": {"resources": {"sorting": {}}}},  # unknown stage
                {"slurm": {"resources": {"sort": {"time": "soon"}}}},
                {"slurm": {"resources": {"sort": {"cpus": 0}}}},
                {"slurm": {"array_parallelism": 0}},
                {"mode": "pbs"}):
        with pytest.raises(ValidationError):
            resolve_config({"runner": bad})


@pytest.mark.parametrize("text,minutes", [("90", 90), ("01:30:00", 90), ("1-00:00:00", 1440),
                                          ("1-12", 2160), ("30:15", 31), ("0-12", 720)])
def test_time_to_minutes(text, minutes):
    assert time_to_minutes(text) == minutes


def test_stage_parameters_map_config_to_submitit():
    cfg = _config({"slurm": {
        "partitions": {"gpu": "gpu-a100", "cpu": "cpu-long"}, "account": "lab", "qos": "normal",
        "array_parallelism": 4, "setup": ["module load cuda"],
        "resources": {"sort": {"cpus": 6, "mem_gb": 48, "time": "08:00:00", "gpus": 2,
                               "tmp_gb": 500}},
        "extra_sbatch": {"constraint": "a100"}}})
    stages = {s.name: s for s in get_stages("raw")}
    p = stage_parameters(cfg, stages["sort"], dependency="aftercorr:12")
    assert p == {
        "name": "deephys-sort", "timeout_min": 480, "cpus_per_task": 6, "mem_gb": 48.0,
        "gpus_per_node": 2, "slurm_array_parallelism": 4,
        "slurm_additional_parameters": {"kill-on-invalid-dep": "yes", "tmp": "500G",
                                        "constraint": "a100"},
        "slurm_partition": "gpu-a100", "slurm_account": "lab", "slurm_qos": "normal",
        "slurm_setup": ["module load cuda"], "slurm_dependency": "aftercorr:12"}
    c = stage_parameters(cfg, stages["curate"])
    assert c["slurm_partition"] == "cpu-long" and c["gpus_per_node"] == 0
    assert "slurm_dependency" not in c and "tmp" not in c["slurm_additional_parameters"]
    bare = stage_parameters(_config(), stages["analyze"])
    assert "slurm_partition" not in bare and "slurm_account" not in bare


def test_localize_paths_across_platforms():
    roots = {"group": {"windows": r"S:\group", "linux": "/net/server/group"}}
    lin, win = PathMapper(roots, "linux"), PathMapper(roots, "windows")
    assert localize(r"S:\group\data\x.h5", lin).as_posix() == "/net/server/group/data/x.h5"
    assert localize("/scratch/own", lin) == Path("/scratch/own")  # native: unchanged
    assert localize("/net/server/group/data", win) == win.remap("/net/server/group/data")
    assert localize(r"D:\other\x", lin) == Path(r"D:\other\x")  # under no root: unchanged
    assert localize("relative/x", lin) == Path("relative/x")


def test_cli_localizes_paths_for_the_cluster(monkeypatch):
    monkeypatch.setattr("deephys.pipeline.paths.current_platform", lambda: "linux")
    roots = {"group": {"windows": r"S:\group", "linux": "/net/group"}}
    cfg = resolve_config({"roots": roots, "runner": {
        "mode": "slurm", "sorting_python": r"S:\group\envs\sort\python",
        "slurm": {"log_folder": r"S:\group\logs"}}})
    args = argparse.Namespace(raw_path=r"S:\group\raw", out="/net/group/out", metadata=None)
    out = _localize(cfg, args)
    assert Path(args.raw_path).as_posix() == "/net/group/raw"
    assert Path(args.out).as_posix() == "/net/group/out"
    assert out.runner.sorting_python.as_posix() == "/net/group/envs/sort/python"
    assert out.runner.slurm.log_folder.as_posix() == "/net/group/logs"


# ---- plan ------------------------------------------------------------------------------
def test_plan_arrays_groups_wells_by_first_stage():
    plan = plan_arrays({"a": STAGES, "b": STAGES, "c": STAGES[2:], "d": []})
    assert [(p.stage, p.well_ids, p.after) for p in plan] == [
        *[(s, ("a", "b"), i - 1 if i else None) for i, s in enumerate(STAGES)],
        *[(s, ("c",), 6 + i - 1 if i else None) for i, s in enumerate(STAGES[2:])]]
    forced = plan_arrays({"a": STAGES}, force_from="curate")
    assert [p.force for p in forced] == [False, False, True, True, True, True]


class RecordingExecutor:
    """Stands in for ``submitit.AutoExecutor``; optionally runs the tasks at submission."""

    def __init__(self, log, stage, run=False):
        self.log, self.stage, self.run, self.params = log, stage, run, {}

    def update_parameters(self, **kw):
        self.params.update(kw)

    def map_array(self, fn, items):
        job_id = 1000 + len(self.log)
        jobs = []
        for i, item in enumerate(items):
            failed = False
            if self.run:
                try:
                    fn(item)
                except Exception:
                    failed = True
            jobs.append(_Job(f"{job_id}_{i}", failed))
        self.log.append({"stage": self.stage, "job_id": str(job_id), "params": self.params,
                         "tasks": list(items)})
        return jobs


class _Job:
    def __init__(self, job_id, failed):
        self.job_id = job_id
        self.state = "FAILED" if failed else "COMPLETED"

    def wait(self):
        pass


def _runner(config, out, log, run=False):
    return SlurmRunner(config, out, lambda stage: RecordingExecutor(log, stage, run),
                       task_mode="inline")


def test_submit_chains_arrays_per_well_with_aftercorr(raw_session, tmp_path):
    cfg = _config()
    plans = plan_wells(raw_session, cfg)
    log = []
    sub = _runner(cfg, tmp_path / "out", log).submit(plans)
    assert [a["stage"] for a in log] == STAGES
    assert sub.skipped == [] and sub.job_ids()["sort"] == [log[1]["job_id"]]
    for i, entry in enumerate(log):
        dep = entry["params"].get("slurm_dependency")
        assert dep == (None if i == 0 else f"aftercorr:{log[i - 1]['job_id']}")
        assert [t.well_id for t in entry["tasks"]] == [p.well_id for p in plans]
        assert entry["params"]["slurm_additional_parameters"]["kill-on-invalid-dep"] == "yes"
    assert log[1]["params"]["gpus_per_node"] == 1 and log[2]["params"]["gpus_per_node"] == 0
    # Manifests carry what the tasks need; the registry knows the wells.
    for p in plans:
        m = Manifest.load(tmp_path / "out" / "wells" / p.well_id)
        assert m.inputs == p.inputs and m.config["well"]["well_id"] == p.well_id
    with Registry(tmp_path / "out") as reg:
        assert set(reg.wells()["well_id"]) == {p.well_id for p in plans}


def test_cached_wells_and_stages_are_not_submitted(raw_session, tmp_path, monkeypatch):
    calls = []
    _fake_stages(monkeypatch, calls)
    cfg = _config()
    plans = plan_wells(raw_session, cfg)
    out = tmp_path / "out"
    _runner(cfg, out, [], run=True).submit(plans[:1])  # well 0 completes, well 1 is new
    assert {c[0] for c in calls} == {plans[0].well_id}
    log = []
    sub = _runner(cfg, out, log).submit(plans)
    assert sub.skipped == [plans[0].well_id]
    assert all([t.well_id for t in e["tasks"]] == [plans[1].well_id] for e in log)
    assert [e["stage"] for e in log] == STAGES
    # Nothing left: nothing submitted.
    _runner(cfg, out, [], run=True).submit(plans[1:])
    log = []
    sub = _runner(cfg, out, log).submit(plans)
    assert log == [] and sorted(sub.skipped) == sorted(p.well_id for p in plans)

    # A changed analysis parameter submits only the stages from analyze on.
    cfg2 = _config(analyze={"highpass_hz": 300.0})
    log = []
    _runner(cfg2, out, log).submit(plans)
    assert [e["stage"] for e in log] == ["analyze", "split", "features"]
    assert log[0]["params"].get("slurm_dependency") is None
    assert log[1]["params"]["slurm_dependency"] == f"aftercorr:{log[0]['job_id']}"

    # --from forces the stage and the later ones, --stop-after cuts the chain.
    log = []
    _runner(cfg, out, log).submit(plans, start_from="curate", stop_after="analyze")
    assert [e["stage"] for e in log] == ["curate", "analyze"]
    assert all(t.force for e in log for t in e["tasks"])


def test_tasks_carry_the_sorting_interpreter(raw_session, tmp_path):
    cfg = _config({"sorting_python": "/opt/sort/bin/python"})
    log = []
    _runner(cfg, tmp_path / "out", log).submit(plan_wells(raw_session, cfg)[:1])
    assert {Path(t.sorting_python).as_posix() for e in log for t in e["tasks"]} == {
        "/opt/sort/bin/python"}


# ---- task ------------------------------------------------------------------------------
def test_task_skips_current_and_records_failure(raw_session, tmp_path, monkeypatch):
    calls = []
    bad = {}
    _fake_stages(monkeypatch, calls, fail=lambda w, s: w == bad["id"] and s == "sort")
    cfg = _config()
    plans = plan_wells(raw_session, cfg)
    bad["id"] = plans[0].well_id
    out = tmp_path / "out"
    res = _runner(cfg, out, [], run=True).submit(plans).wait()
    m = res[bad["id"]]
    assert m.stages["sort"].status is StageStatus.FAILED
    assert "CUDA out of memory" in m.stages["sort"].error
    good = res[plans[1].well_id]
    assert all(good.stages[s].status is StageStatus.DONE for s in STAGES)
    with Registry(out) as reg:
        assert set(reg.wells(stage="features", status="done")["well_id"]) == {plans[1].well_id}
    # The task of an already current stage does nothing; forced, it runs again.
    n = len(calls)
    good_id = plans[1].well_id
    assert run_stage_task(StageTask(str(out), good_id, "analyze", mode="inline")) == {
        "status": "skipped"}
    assert run_stage_task(StageTask(str(out), good_id, "analyze", force=True,
                                    mode="inline")) == {"status": "done"}
    assert len(calls) == n + 1
    # A task whose upstream is not done fails without starting.
    with pytest.raises(RuntimeError, match="not done"):
        run_stage_task(StageTask(str(out), bad["id"], "curate", mode="inline"))


def test_wait_records_tasks_that_died(raw_session, tmp_path):
    cfg = _config()
    plans = plan_wells(raw_session, cfg)[:1]
    out = tmp_path / "out"
    sub = _runner(cfg, out, []).submit(plans)
    sub.arrays[1].jobs[0].state = "TIMEOUT"
    folder = out / "wells" / plans[0].well_id
    m = Manifest.load(folder)
    m.start("sort", "k")  # the task started and was killed
    m.save(folder)
    res = sub.wait()
    assert res[plans[0].well_id].stages["sort"].status is StageStatus.FAILED
    assert "TIMEOUT" in res[plans[0].well_id].stages["sort"].error


# ---- end to end ------------------------------------------------------------------------
def test_end_to_end_with_submitit_debug_executor(raw_session, tmp_path, monkeypatch):
    submitit = pytest.importorskip("submitit")
    _fake_stages(monkeypatch)
    cfg = _config()
    plans = plan_wells(raw_session, cfg)
    out = tmp_path / "out"

    def factory(stage):
        return submitit.AutoExecutor(folder=out / "slurm" / stage, cluster="debug")

    res = SlurmRunner(cfg, out, factory, task_mode="inline").run(plans)
    for p in plans:
        assert all(res[p.well_id].stages[s].status is StageStatus.DONE for s in STAGES)
    with Registry(out) as reg:
        assert len(reg.wells(stage="features", status="done")) == 2
    # Rerun: everything is current, nothing is submitted.
    sub = SlurmRunner(cfg, out, factory, task_mode="inline").submit(plans)
    assert sub.arrays == [] and len(sub.skipped) == 2


def test_task_runs_a_stage_in_a_worker_process(raw_session, tmp_path):
    cfg = _config()
    plans = plan_wells(raw_session, cfg)[:1]
    out = tmp_path / "out"
    _runner(cfg, out, []).submit(plans, stop_after="prepare")
    well = plans[0].well_id
    assert run_stage_task(StageTask(str(out), well, "prepare")) == {"status": "done"}
    m = Manifest.load(out / "wells" / well)
    assert m.stages["prepare"].status is StageStatus.DONE
    assert (out / "wells" / well / "logs" / "prepare.log").exists()
