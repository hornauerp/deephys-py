"""Local runner: wells in parallel, one sort per GPU, a bounded number of CPU stages.

Each well runs its stages in order in its own orchestration thread. A stage takes a GPU
slot (sort) or a CPU slot (everything else) before it starts, so the number of concurrent
sorts never exceeds the number of GPUs. In ``subprocess`` mode every stage runs in a worker
process started with the interpreter of the environment it needs, with
``CUDA_VISIBLE_DEVICES`` set to its GPU.
"""

from __future__ import annotations

import importlib.util
import json
import logging
import os
import queue
import subprocess
import sys
import tempfile
import threading
from collections.abc import Mapping
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path
from typing import Any

from ..config.schema import RunConfig, dump_config
from .manifest import Manifest
from .stages import Stage, StageContext, run_well
from .workflow import SORTING_ENV_STAGES, WellPlan, acquisition_stages

log = logging.getLogger(__name__)


def detect_gpus() -> list[int]:
    """Indices of the CUDA GPUs, from ``nvidia-smi`` (no torch import needed)."""
    try:
        out = subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True, timeout=30,
                             check=True).stdout
    except (OSError, subprocess.SubprocessError):
        return []
    return [i for i, line in enumerate(l for l in out.splitlines() if l.startswith("GPU "))]


def _has_sorting_packages(python: str | None) -> bool:
    if python is None or Path(python).resolve() == Path(sys.executable).resolve():
        return all(importlib.util.find_spec(m) is not None for m in ("kilosort", "bombcell"))
    code = "import importlib.util as u,sys; sys.exit(0 if u.find_spec('kilosort') and u.find_spec('bombcell') else 1)"
    return subprocess.run([python, "-c", code], capture_output=True, timeout=120).returncode == 0


class LocalRunner:
    """Runs planned wells on this machine.

    Parameters
    ----------
    config
        Resolved run configuration.
    out_root
        Project root; each well's outputs go to ``out_root / "wells" / well_id``.
    """

    def __init__(self, config: RunConfig, out_root: str | Path):
        self.config = config
        self.out_root = Path(out_root)
        r = config.runner
        gpus = detect_gpus() if r.gpus == "auto" else list(r.gpus)
        # Without a GPU, sorting still runs (slowly), one at a time.
        self._gpu_slots: queue.Queue[int | None] = queue.Queue()
        for g in gpus or [None]:
            self._gpu_slots.put(g)
        self.n_gpu_slots = max(len(gpus), 1)
        self._cpu = threading.BoundedSemaphore(r.cpu_workers)
        self.sorting_python = str(r.sorting_python) if r.sorting_python else sys.executable
        self._checked_sorting_env = False

    # ---- resources ---------------------------------------------------------------------
    @contextmanager
    def _slot(self, stage: Stage):
        if stage.resources == "gpu":
            gpu = self._gpu_slots.get()
            try:
                yield gpu
            finally:
                self._gpu_slots.put(gpu)
        else:
            with self._cpu:
                yield None

    def _python_for(self, stage: Stage) -> str:
        if stage.name not in SORTING_ENV_STAGES:
            return sys.executable
        if not self._checked_sorting_env:
            if not _has_sorting_packages(self.sorting_python):
                raise RuntimeError(
                    f"{self.sorting_python} has no kilosort/bombcell; set runner.sorting_python "
                    "to the interpreter of the sorting environment")
            self._checked_sorting_env = True
        return self.sorting_python

    # ---- stage wrappers ----------------------------------------------------------------
    def _wrap(self, stage: Stage) -> Stage:
        mode = self.config.runner.mode

        def inline(ctx: StageContext):
            with self._slot(stage) as gpu:
                if gpu is not None:
                    log.info("%s: %s on GPU %s", ctx.well_id, stage.name, gpu)
                return stage.fn(ctx)

        def in_subprocess(ctx: StageContext):
            python = self._python_for(stage)
            with self._slot(stage) as gpu:
                env = dict(os.environ)
                if gpu is not None:
                    env["CUDA_VISIBLE_DEVICES"] = str(gpu)
                fd, result = tempfile.mkstemp(dir=ctx.folder, prefix=f".{stage.name}-", suffix=".json")
                os.close(fd)
                log_path = ctx.folder / "logs" / f"{stage.name}.log"
                log_path.parent.mkdir(exist_ok=True)
                try:
                    with open(log_path, "w", encoding="utf-8") as logf:
                        proc = subprocess.run(
                            [python, "-m", "deephys.pipeline.worker", str(ctx.folder), stage.name,
                             result], env=env, stdout=logf, stderr=subprocess.STDOUT)
                    text = Path(result).read_text(encoding="utf-8")
                    payload = json.loads(text) if text.strip() else {
                        "ok": False, "error": f"worker exited with code {proc.returncode}"}
                finally:
                    os.unlink(result)
            if not payload.get("ok"):
                raise RuntimeError(f"{payload.get('error')} (log: {log_path})")
            return payload["outputs"]

        return replace(stage, fn=inline if mode == "inline" else in_subprocess)

    # ---- wells -------------------------------------------------------------------------
    def well_folder(self, well_id: str) -> Path:
        return self.out_root / "wells" / well_id

    def run_one(self, plan: WellPlan, start_from: str | None = None,
                stop_after: str | None = None, sorter_folder: str | Path | None = None) -> Manifest:
        folder = self.well_folder(plan.well_id)
        folder.mkdir(parents=True, exist_ok=True)
        manifest = Manifest.load_or_create(folder, plan.well_id)
        manifest.inputs = plan.inputs
        info = plan.info()
        if sorter_folder is not None:
            info["sorter_folder"] = str(Path(sorter_folder).resolve())
        manifest.config = {"run": dump_config(self.config), "well": info}
        manifest.save(folder)
        stages = [self._wrap(s) for s in acquisition_stages()]
        manifest = run_well(plan.well_id, folder, stages, {"run": self.config, "well": info},
                            manifest=manifest, start_from=start_from, stop_after=stop_after)
        self._register(manifest, folder, plan)
        return manifest

    def _register(self, manifest: Manifest, folder: Path, plan: WellPlan) -> None:
        try:
            from .registry import Registry
        except ImportError:  # registry not available
            return
        with Registry(self.out_root) as reg:
            reg.upsert(manifest, folder,
                       info={"session": plan.session, "chip_id": plan.chip_id,
                             "stream_id": plan.stream_id},
                       metadata={"segments": plan.metadata})

    def run(self, plans: list[WellPlan], start_from: str | None = None,
            stop_after: str | None = None,
            sorter_folders: Mapping[str, str | Path] | None = None) -> dict[str, Manifest]:
        """Run all wells; failures are recorded per well and do not stop the others."""
        sorter_folders = sorter_folders or {}
        workers = min(len(plans), self.config.runner.cpu_workers + self.n_gpu_slots) or 1
        results: dict[str, Manifest] = {}
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = {pool.submit(self.run_one, p, start_from, stop_after,
                                   sorter_folders.get(p.well_id)): p for p in plans}
            for fut, plan in futures.items():
                try:
                    results[plan.well_id] = fut.result()
                except Exception as err:  # planning/setup errors of one well
                    log.error("%s: %s", plan.well_id, err)
                    m = Manifest.load_or_create(self.well_folder(plan.well_id), plan.well_id)
                    m.fail("setup", err)
                    m.save(self.well_folder(plan.well_id))
                    results[plan.well_id] = m
        return results


def summarize(results: Mapping[str, Manifest]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for well_id, m in results.items():
        failed = {k: v.error for k, v in m.stages.items() if v.status.value == "failed"}
        out[well_id] = {"failed": failed} if failed else {"done": [k for k, v in m.stages.items()
                                                                   if v.status.value == "done"]}
    return out
