"""Stage definitions and a sequential executor for one well.

A stage is a pure function of its inputs and parameters plus a version string. The executor
computes each stage's cache key from its parameters, the well's input identity and the keys
of the stages it depends on; it skips stages whose key is unchanged and records failures in
the manifest instead of swallowing them. Runners (local GPU/CPU pools, SLURM) call this per
well.
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .manifest import Manifest, stage_key

log = logging.getLogger(__name__)

StageFn = Callable[["StageContext"], dict[str, Any] | None]


@dataclass(frozen=True)
class Stage:
    name: str
    version: str
    fn: StageFn
    depends_on: tuple[str, ...] = ()
    params: Callable[[Any], Any] = lambda config: None  # selects this stage's config section
    resources: str = "cpu"  # "cpu" or "gpu"
    env: str = "analysis"  # "analysis" or "sorting" (needs kilosort / bombcell)
    # Stages of another branch (e.g. the axon scan) are rerun by ``start_from`` only when it
    # names a stage of their branch or a stage they depend on.
    branch: str = "main"


def forced_stages(stages: Sequence[Stage], start_from: str | None) -> set[str]:
    """Stages a rerun from ``start_from`` forces: it and the later stages of its branch (in
    the given order), plus every stage that depends on a forced one."""
    if start_from is None:
        return set()
    by_name = {s.name: s for s in stages}
    if start_from not in by_name:
        raise ValueError(f"Unknown stage {start_from!r}")
    names = [s.name for s in stages]
    branch = by_name[start_from].branch
    forced = {n for n in names[names.index(start_from):] if by_name[n].branch == branch}
    grown = True
    while grown:
        grown = False
        for s in stages:
            if s.name not in forced and any(d in forced for d in s.depends_on):
                forced.add(s.name)
                grown = True
    return forced


@dataclass
class StageContext:
    well_id: str
    folder: Path
    config: Any
    params: Any
    manifest: Manifest
    upstream_outputs: dict[str, dict[str, Any]] = field(default_factory=dict)

    def stage_folder(self, name: str) -> Path:
        p = self.folder / name
        p.mkdir(parents=True, exist_ok=True)
        return p


def _toposort(stages: Sequence[Stage], external: frozenset[str] = frozenset()) -> list[Stage]:
    by_name = {s.name: s for s in stages}
    if len(by_name) != len(stages):
        raise ValueError("Duplicate stage names")
    order: list[Stage] = []
    state: dict[str, int] = {}

    def visit(s: Stage) -> None:
        if state.get(s.name) == 2:
            return
        if state.get(s.name) == 1:
            raise ValueError(f"Cycle in stage dependencies at {s.name!r}")
        state[s.name] = 1
        for dep in s.depends_on:
            if dep in external:
                continue
            if dep not in by_name:
                raise ValueError(f"Stage {s.name!r} depends on unknown stage {dep!r}")
            visit(by_name[dep])
        state[s.name] = 2
        order.append(s)

    for s in stages:
        visit(s)
    return order


def run_well(well_id: str, folder: str | Path, stages: Sequence[Stage], config: Any,
             manifest: Manifest | None = None, start_from: str | None = None,
             stop_after: str | None = None,
             external: Mapping[str, dict[str, Any]] | None = None) -> Manifest:
    """Run ``stages`` for one well in dependency order, skipping current ones.

    ``start_from`` forces that stage and everything after it to rerun. ``external`` supplies
    outputs for stages that are not run here (e.g. an existing sorting given with
    ``--from curate``); their key is the hash of those outputs. A failing stage is recorded
    and stops the well; its dependents are not run.
    """
    folder = Path(folder)
    manifest = manifest or Manifest.load_or_create(folder, well_id)
    keys: dict[str, str] = {}
    outputs: dict[str, dict[str, Any]] = {}
    for name, out in (external or {}).items():
        keys[name] = stage_key(name, "external", None, out)
        outputs[name] = dict(out)

    ordered = _toposort(stages, frozenset(external or {}))
    forced = forced_stages(ordered, start_from)
    for stage in ordered:
        missing = [d for d in stage.depends_on if d not in keys]
        if missing:
            raise ValueError(f"Stage {stage.name!r} needs {missing}, which neither ran nor "
                             "was supplied externally")
        params = stage.params(config)
        key = stage_key(stage.name, stage.version, params, manifest.inputs,
                        {d: keys[d] for d in stage.depends_on})
        upstream = {d: outputs[d] for d in stage.depends_on}
        if stage.name not in forced and manifest.is_current(stage.name, key):
            log.info("%s: %s is current, skipped", well_id, stage.name)
            keys[stage.name] = key
            outputs[stage.name] = manifest.stages[stage.name].outputs
        else:
            ctx = StageContext(well_id, folder, config, params, manifest, upstream)
            manifest.start(stage.name, key)
            manifest.save(folder)
            log.info("%s: running %s", well_id, stage.name)
            try:
                result = stage.fn(ctx) or {}
            except Exception as err:
                manifest.fail(stage.name, err)
                manifest.save(folder)
                log.error("%s: %s failed: %s", well_id, stage.name, err)
                return manifest
            manifest.finish(stage.name, result)
            manifest.save(folder)
            keys[stage.name] = key
            outputs[stage.name] = result
        if stop_after == stage.name:
            break
    return manifest
