"""SLURM runner: one job array per stage, wells as array tasks, chained per well.

Experimental: covered by tests with a mocked submitter only, untested on a real cluster.

``SlurmRunner.submit`` writes each well's manifest, works out which stages still have to run
(cache keys, as in the local runner) and submits, for every group of wells that start at the
same stage, one array per stage. Array ``k`` of the next stage depends on array ``k`` of the
previous one with ``aftercorr``, so well *i*'s curation starts when well *i*'s sorting is
done, without waiting for the other wells. Stages that are current are not submitted.
Failed tasks cancel their dependents (``--kill-on-invalid-dep``), other wells go on.

Each task runs :func:`run_stage_task`: it loads the well's manifest, checks the cache key,
runs the stage in the interpreter of its environment (the same worker as the local runner)
and records the outcome in the manifest and the project registry. A well's manifest is only
ever written by one task at a time, because its stages are chained; the registry is shared,
so its writes are retried when the (network) filesystem reports the database as locked.

Submission needs ``submitit`` (the ``slurm`` extra) and a shared filesystem for the project
folder and the raw data.
"""

from __future__ import annotations

import logging
import random
import sqlite3
import sys
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ..config.schema import RunConfig, SlurmResources, dump_config, time_to_minutes
from .manifest import Manifest, StageStatus, stage_key
from .stages import Stage, StageContext
from .worker import run_in_worker
from .stages import forced_stages
from .workflow import SCAN_STAGE_ORDER, STAGE_ORDER, WellPlan, get_stages, stages_for

log = logging.getLogger(__name__)

_OK_STATES = {"COMPLETED", "DONE", "FINISHED"}
_REGISTRY_ATTEMPTS = 8


# ---- task (runs on the compute node) ---------------------------------------------------
@dataclass(frozen=True)
class StageTask:
    """One array task: a stage of one well."""

    out_root: str
    well_id: str
    stage: str
    force: bool = False  # rerun even if current (``--from``)
    mode: str = "subprocess"  # "subprocess" or "inline"
    sorting_python: str | None = None  # interpreter of stages that need the sorting env


def _register(out_root: Path, manifest: Manifest, folder: Path) -> None:
    """Update the project registry, retrying while another task holds the database."""
    from .registry import Registry

    info = manifest.config.get("well", {})
    for attempt in range(1, _REGISTRY_ATTEMPTS + 1):
        try:
            with Registry(out_root) as reg:
                reg.upsert(manifest, folder,
                           info={k: info.get(k) for k in ("session", "chip_id", "stream_id")},
                           metadata={"segments": info.get("metadata", [])})
            return
        except sqlite3.OperationalError as err:  # "database is locked" and NFS lock errors
            if attempt == _REGISTRY_ATTEMPTS:
                # The manifest is the source of truth; ``Registry.rebuild`` restores the index.
                log.warning("%s: registry not updated (%s); run Registry.rebuild",
                            manifest.well_id, err)
                return
            time.sleep(min(30.0, 0.5 * 2 ** attempt) * (0.5 + random.random()))


def run_stage_task(task: StageTask) -> dict[str, str]:
    """Run one stage of one well from its manifest; raises if the stage fails.

    Returns ``{"status": "done" | "skipped"}``. A failure is recorded in the manifest and
    raised, so SLURM marks the task failed and does not start the well's later stages.
    """
    out_root = Path(task.out_root)
    folder = out_root / "wells" / task.well_id
    manifest = Manifest.load(folder)
    config = {"run": RunConfig.model_validate(manifest.config["run"]),
              "well": manifest.config.get("well", {})}
    stages = stages_for(config["well"])
    stage = next(s for s in stages if s.name == task.stage)
    for dep in stage.depends_on:
        rec = manifest.stages.get(dep)
        if rec is None or rec.status is not StageStatus.DONE:
            raise RuntimeError(f"Upstream stage {dep!r} of {task.stage!r} is not done")
    params = stage.params(config)
    key = stage_key(stage.name, stage.version, params, manifest.inputs,
                    {d: manifest.stages[d].key for d in stage.depends_on})
    if not task.force and manifest.is_current(stage.name, key):
        log.info("%s: %s is current, skipped", task.well_id, stage.name)
        return {"status": "skipped"}

    upstream = {d: manifest.stages[d].outputs for d in stage.depends_on}
    ctx = StageContext(task.well_id, folder, config, params, manifest, upstream)
    manifest.start(stage.name, key)
    manifest.save(folder)
    log.info("%s: running %s", task.well_id, stage.name)
    try:
        if task.mode == "inline":
            result = stage.fn(ctx) or {}
        else:
            python = (task.sorting_python or sys.executable) if stage.env == "sorting" \
                else sys.executable
            result = run_in_worker(python, folder, stage.name)  # GPU set by SLURM
    except Exception as err:
        manifest.fail(stage.name, err)
        manifest.save(folder)
        _register(out_root, manifest, folder)
        log.error("%s: %s failed: %s", task.well_id, stage.name, err)
        raise
    manifest.finish(stage.name, result)
    manifest.save(folder)
    _register(out_root, manifest, folder)
    return {"status": "done"}


# ---- submission plan -------------------------------------------------------------------
@dataclass(frozen=True)
class ArrayPlan:
    """One job array: ``stage`` for ``well_ids`` (task ``i`` is ``well_ids[i]``)."""

    stage: str
    well_ids: tuple[str, ...]
    after: int | None  # index of the array in the plan whose tasks this one follows
    force: bool = False


def _scheduled_stages(stages: list[Stage], config: dict[str, Any], manifest: Manifest,
                      start_from: str | None, stop_after: str | None) -> list[Stage]:
    """Stages to submit for a well: everything from the first non-current stage on."""
    names = [s.name for s in stages]
    if stop_after is not None and stop_after not in names:
        raise ValueError(f"Unknown stage {stop_after!r}")
    if start_from is not None and start_from not in names:
        raise ValueError(f"Unknown stage {start_from!r}")
    candidates = [] if start_from is None else [names.index(start_from)]
    keys: dict[str, str] = {}
    for i, stage in enumerate(stages):
        key = stage_key(stage.name, stage.version, stage.params(config), manifest.inputs,
                        {d: keys[d] for d in stage.depends_on})
        keys[stage.name] = key
        if not manifest.is_current(stage.name, key):
            candidates.append(i)
    if not candidates:
        return []
    first = min(candidates)
    last = names.index(stop_after) + 1 if stop_after else len(stages)
    return stages[first:last]


def plan_arrays(per_well: Mapping[str, list[str]], force_from: str | None = None
                ) -> list[ArrayPlan]:
    """Arrays for wells with the stages each still needs (``{well_id: [stage, ...]}``).

    Wells that start at the same stage form one group, so the arrays of a group list the same
    wells in the same order and ``aftercorr`` pairs the right tasks.
    """
    groups: dict[tuple[str, ...], list[str]] = {}
    for well_id, names in per_well.items():
        if names:
            groups.setdefault(tuple(names), []).append(well_id)
    order = {n: i for i, n in enumerate(STAGE_ORDER + SCAN_STAGE_ORDER)}
    forced = forced_stages(get_stages("raw", scans=True), force_from)
    plan: list[ArrayPlan] = []
    for names, wells in sorted(groups.items(), key=lambda kv: (order.get(kv[0][0], 99), kv[0])):
        prev: int | None = None
        for name in names:
            force = name in forced
            plan.append(ArrayPlan(name, tuple(wells), prev, force))
            prev = len(plan) - 1
    return plan


# ---- resources -------------------------------------------------------------------------
def stage_parameters(config: RunConfig, stage: Stage, dependency: str | None = None,
                     log_folder: Path | None = None) -> dict[str, Any]:
    """submitit ``update_parameters`` arguments of ``stage``'s array, from the configuration."""
    cfg = config.runner.slurm
    res: SlurmResources = getattr(cfg.resources, stage.name)
    gpu = stage.resources == "gpu"
    extra: dict[str, Any] = {"kill-on-invalid-dep": "yes"}  # cancel, don't hang, on failure
    if res.tmp_gb is not None:
        extra["tmp"] = f"{res.tmp_gb:g}G"
    extra.update(cfg.extra_sbatch)
    params: dict[str, Any] = {
        "name": f"deephys-{stage.name}",
        "timeout_min": time_to_minutes(res.time),
        "cpus_per_task": res.cpus,
        "mem_gb": res.mem_gb,
        "gpus_per_node": res.gpus,
        "slurm_array_parallelism": cfg.array_parallelism,
        "slurm_additional_parameters": extra,
    }
    if gpu and res.gpus == 0:
        log.warning("slurm.resources.%s requests no GPU although the stage uses one", stage.name)
    for key, value in (("slurm_partition", cfg.partitions.gpu if gpu else cfg.partitions.cpu),
                       ("slurm_account", cfg.account), ("slurm_qos", cfg.qos),
                       ("slurm_setup", list(cfg.setup) or None),
                       ("slurm_dependency", dependency)):
        if value is not None:
            params[key] = value
    return params


def _default_executor(folder: Path) -> Callable[[str], Any]:
    def make(stage: str):
        try:
            import submitit
        except ImportError as err:
            raise ImportError("runner.mode 'slurm' needs submitit: pip install deephys[slurm]"
                              ) from err
        return submitit.AutoExecutor(folder=folder / stage, cluster="slurm")

    return make


# ---- runner ----------------------------------------------------------------------------
@dataclass
class SubmittedArray:
    stage: str
    well_ids: tuple[str, ...]
    job_id: str | None
    jobs: list[Any] = field(repr=False, default_factory=list)


@dataclass
class Submission:
    """Result of :meth:`SlurmRunner.submit`."""

    out_root: Path
    arrays: list[SubmittedArray]
    skipped: list[str]  # wells with nothing to run
    plans: list[WellPlan] = field(repr=False, default_factory=list)

    def job_ids(self) -> dict[str, list[str]]:
        out: dict[str, list[str]] = {}
        for a in self.arrays:
            out.setdefault(a.stage, []).append(str(a.job_id))
        return out

    def wait(self) -> dict[str, Manifest]:
        """Block until all tasks ended; returns the manifests, failures recorded.

        A task that ended without recording its own failure (time limit, out of memory,
        cancellation) gets the SLURM state recorded in its stage.
        """
        for array in self.arrays:
            for well_id, job in zip(array.well_ids, array.jobs):
                job.wait()
                state = str(getattr(job, "state", "UNKNOWN")).upper()
                if state not in _OK_STATES:
                    self._record_end(well_id, array.stage, state)
        return {p.well_id: Manifest.load_or_create(self.out_root / "wells" / p.well_id, p.well_id)
                for p in self.plans}

    def _record_end(self, well_id: str, stage: str, state: str) -> None:
        folder = self.out_root / "wells" / well_id
        manifest = Manifest.load_or_create(folder, well_id)
        rec = manifest.stages.get(stage)
        if rec is not None and rec.status is StageStatus.FAILED:
            return  # the task recorded its own error
        if rec is not None and rec.status is StageStatus.DONE:
            return
        manifest.fail(stage, f"SLURM task ended in state {state}")
        manifest.save(folder)
        _register(self.out_root, manifest, folder)


class SlurmRunner:
    """Submits planned wells as per-stage job arrays.

    Parameters
    ----------
    config
        Resolved run configuration (``runner.slurm`` holds the cluster settings).
    out_root
        Project root, on a filesystem all compute nodes see.
    executor_factory
        ``stage name -> submitit executor`` (an object with ``update_parameters`` and
        ``map_array``); the default is ``submitit.AutoExecutor(cluster="slurm")``. Tests pass
        submitit's local or debug executor or a recorder.
    task_mode
        ``"subprocess"``: each task runs its stage in a worker process; ``"inline"``: in the
        task's own process (tests).
    """

    def __init__(self, config: RunConfig, out_root: str | Path,
                 executor_factory: Callable[[str], Any] | None = None,
                 task_mode: str = "subprocess"):
        self.config = config
        self.out_root = Path(out_root).absolute()
        log.warning("The SLURM runner is experimental (untested on a real cluster); please "
                    "report problems")
        cfg = config.runner.slurm
        self.log_folder = (Path(cfg.log_folder) if cfg.log_folder else self.out_root / "slurm")
        self._factory = executor_factory
        self.task_mode = task_mode

    def well_folder(self, well_id: str) -> Path:
        return self.out_root / "wells" / well_id

    def _prepare_well(self, plan: WellPlan, sorter_folder: str | Path | None) -> Manifest:
        """Write the well's inputs and configuration; the tasks read them from the manifest."""
        folder = self.well_folder(plan.well_id)
        folder.mkdir(parents=True, exist_ok=True)
        manifest = Manifest.load_or_create(folder, plan.well_id)
        manifest.assign_inputs(plan.inputs)
        info = plan.info()
        if sorter_folder is not None:
            info["sorter_folder"] = str(Path(sorter_folder).absolute())
        manifest.config = {"run": dump_config(self.config), "well": info}
        manifest.save(folder)
        return manifest

    def submit(self, plans: list[WellPlan], start_from: str | None = None,
               stop_after: str | None = None,
               sorter_folders: Mapping[str, str | Path] | None = None) -> Submission:
        """Submit what is left to do; wells whose stages are all current are not submitted."""
        sorter_folders = sorter_folders or {}
        per_well: dict[str, list[str]] = {}
        stage_objs: dict[str, Stage] = {}
        by_id = {p.well_id: p for p in plans}
        for plan in plans:
            manifest = self._prepare_well(plan, sorter_folders.get(plan.well_id))
            stages = stages_for(manifest.config["well"])
            stage_objs.update({s.name: s for s in stages})
            cfg = {"run": self.config, "well": manifest.config["well"]}
            scheduled = _scheduled_stages(stages, cfg, manifest, start_from, stop_after)
            per_well[plan.well_id] = [s.name for s in scheduled]
            _register(self.out_root, manifest, self.well_folder(plan.well_id))
        arrays = plan_arrays(per_well, force_from=start_from)
        skipped = [w for w, names in per_well.items() if not names]
        if skipped:
            log.info("Nothing to run for %d well(s): %s", len(skipped), ", ".join(skipped))

        self.log_folder.mkdir(parents=True, exist_ok=True)
        factory = self._factory or _default_executor(self.log_folder)
        r = self.config.runner
        sorting_python = str(r.sorting_python) if r.sorting_python else None
        submitted: list[SubmittedArray] = []
        for ap in arrays:
            stage = stage_objs[ap.stage]
            after = submitted[ap.after] if ap.after is not None else None
            dependency = f"aftercorr:{after.job_id}" if after is not None else None
            executor = factory(ap.stage)
            executor.update_parameters(**stage_parameters(self.config, stage, dependency))
            tasks = [StageTask(str(self.out_root), w, ap.stage, ap.force, self.task_mode,
                         sorting_python) for w in ap.well_ids]
            jobs = list(executor.map_array(run_stage_task, tasks))
            job_id = str(jobs[0].job_id).split("_")[0] if jobs else None
            log.info("Submitted %s for %d well(s): job %s", ap.stage, len(jobs), job_id)
            submitted.append(SubmittedArray(ap.stage, ap.well_ids, job_id, jobs))
        return Submission(self.out_root, submitted, skipped, [by_id[w] for w in by_id])

    def run(self, plans: list[WellPlan], start_from: str | None = None,
            stop_after: str | None = None,
            sorter_folders: Mapping[str, str | Path] | None = None) -> dict[str, Manifest]:
        """Submit and wait (the local runner's interface)."""
        return self.submit(plans, start_from, stop_after, sorter_folders).wait()

