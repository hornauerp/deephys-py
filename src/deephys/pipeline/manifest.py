"""Per-well run manifest and content-addressed stage keys.

Each well (one sorting unit of work) has a ``manifest.json`` in its output folder. It records
the inputs and their identity, the segment table, the resolved configuration, package
versions and, per stage, the status and the cache key the stage ran with. A stage is
current only if its stored key equals the key computed now from its inputs, parameters,
version and the keys of the stages it depends on, so a changed parameter reruns that stage
and everything downstream of it, and nothing else.
"""

from __future__ import annotations

import datetime as _dt
import hashlib
import json
import os
import tempfile
from dataclasses import dataclass, field
from enum import Enum
from importlib import metadata
from pathlib import Path
from typing import Any

from .hashing import stable_hash

MANIFEST_NAME = "manifest.json"
MANIFEST_SCHEMA = 1


class StageStatus(str, Enum):
    PENDING = "pending"
    RUNNING = "running"
    DONE = "done"
    FAILED = "failed"


def file_identity(path: str | Path, content_hash: bool = False,
                  extra: dict[str, Any] | None = None) -> dict[str, Any]:
    """Identity of an input file for cache keys.

    Name, size and modification time by default; ``extra`` takes header attributes (e.g. the
    h5 recording metadata). A full SHA-256 of the content is optional because raw files are
    many GB; with it, the modification time is left out (a copy of the same file is the same
    input).
    """
    p = Path(path)
    st = p.stat()
    ident: dict[str, Any] = {"name": p.name, "size": st.st_size}
    if not content_hash:
        ident["mtime_ns"] = st.st_mtime_ns
    if extra:
        ident["header"] = extra
    if content_hash:
        h = hashlib.sha256()
        with open(p, "rb") as f:
            for chunk in iter(lambda: f.read(1 << 24), b""):
                h.update(chunk)
        ident["sha256"] = h.hexdigest()
    return ident


def stage_key(stage: str, version: str, params: Any, inputs: Any,
              upstream: dict[str, str] | None = None) -> str:
    """Cache key of a stage run: hash of stage name, version, params, inputs, upstream keys."""
    return stable_hash(
        {"stage": stage, "version": version, "params": params, "inputs": inputs,
         "upstream": dict(sorted((upstream or {}).items()))},
        length=32,
    )


def package_versions(packages: tuple[str, ...] = (
    "deephys", "numpy", "scipy", "pandas", "spikeinterface", "kilosort", "bombcell",
    "torch", "scikit-learn", "numba",
)) -> dict[str, str | None]:
    out: dict[str, str | None] = {}
    for name in packages:
        try:
            out[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            out[name] = None
    return out


def _now() -> str:
    return _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="microseconds")


@dataclass
class StageRecord:
    status: StageStatus = StageStatus.PENDING
    key: str | None = None
    started: str | None = None
    finished: str | None = None
    error: str | None = None
    outputs: dict[str, Any] = field(default_factory=dict)
    versions: dict[str, str | None] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {"status": self.status.value, "key": self.key, "started": self.started,
                "finished": self.finished, "error": self.error, "outputs": self.outputs,
                "versions": self.versions}

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> StageRecord:
        return cls(status=StageStatus(d["status"]), key=d.get("key"),
                   started=d.get("started"), finished=d.get("finished"),
                   error=d.get("error"), outputs=d.get("outputs", {}),
                   versions=d.get("versions", {}))


def _sources(inputs: list[dict[str, Any]]) -> set[str]:
    """Source paths of a well's inputs (raw files with their stream, or sorter folders)."""
    out = set()
    for i in inputs or []:
        src = i.get("sorter_folder") or i.get("path")
        if src is not None:
            out.add(f"{os.path.normcase(os.path.abspath(str(src)))}|{i.get('stream_id', '')}")
    return out


@dataclass
class Manifest:
    well_id: str
    inputs: list[dict[str, Any]] = field(default_factory=list)
    segments: list[dict[str, Any]] = field(default_factory=list)
    config: dict[str, Any] = field(default_factory=dict)
    stages: dict[str, StageRecord] = field(default_factory=dict)
    schema: int = MANIFEST_SCHEMA

    # ---- persistence -------------------------------------------------------------------
    def to_dict(self) -> dict[str, Any]:
        return {"schema": self.schema, "well_id": self.well_id, "inputs": self.inputs,
                "segments": self.segments, "config": self.config,
                "stages": {k: v.to_dict() for k, v in self.stages.items()}}

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> Manifest:
        if d.get("schema") != MANIFEST_SCHEMA:
            raise ValueError(f"Unsupported manifest schema {d.get('schema')!r}")
        return cls(well_id=d["well_id"], inputs=d.get("inputs", []),
                   segments=d.get("segments", []), config=d.get("config", {}),
                   stages={k: StageRecord.from_dict(v) for k, v in d.get("stages", {}).items()})

    def save(self, folder: str | Path) -> Path:
        """Write atomically (temp file + replace), so a crash never leaves half a manifest."""
        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=True)
        target = folder / MANIFEST_NAME
        fd, tmp = tempfile.mkstemp(dir=folder, prefix=".manifest-", suffix=".json")
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                json.dump(self.to_dict(), f, indent=2, allow_nan=False)
            os.replace(tmp, target)
        except BaseException:
            if os.path.exists(tmp):
                os.unlink(tmp)
            raise
        return target

    @classmethod
    def load(cls, folder: str | Path) -> Manifest:
        with open(Path(folder) / MANIFEST_NAME, encoding="utf-8") as f:
            return cls.from_dict(json.load(f))

    @classmethod
    def load_or_create(cls, folder: str | Path, well_id: str) -> Manifest:
        path = Path(folder) / MANIFEST_NAME
        if path.exists():
            m = cls.load(folder)
            if m.well_id != well_id:
                raise ValueError(f"{path} belongs to well {m.well_id!r}, not {well_id!r}")
            return m
        return cls(well_id=well_id)

    def assign_inputs(self, inputs: list[dict[str, Any]]) -> None:
        """Set the well's inputs; refuse inputs from other sources than the recorded ones.

        A well folder holds one recording (or sorting): a plan that maps a different source to
        the same well ID would otherwise replace its outputs. Changed file identities (size,
        modification time) of the same sources are allowed; the stage keys then rerun them.
        """
        old, new = _sources(self.inputs), _sources(inputs)
        if old and old != new:
            raise ValueError(
                f"Well {self.well_id!r} already holds {sorted(old)}; refusing to replace it with "
                f"{sorted(new)} (two sources map to the same well ID)")
        self.inputs = inputs

    # ---- stage bookkeeping -------------------------------------------------------------
    def is_current(self, stage: str, key: str) -> bool:
        rec = self.stages.get(stage)
        return rec is not None and rec.status is StageStatus.DONE and rec.key == key

    def start(self, stage: str, key: str) -> None:
        self.stages[stage] = StageRecord(status=StageStatus.RUNNING, key=key, started=_now(),
                                         versions=package_versions())

    def finish(self, stage: str, outputs: dict[str, Any] | None = None) -> None:
        rec = self.stages[stage]
        rec.status = StageStatus.DONE
        rec.finished = _now()
        rec.outputs = outputs or {}
        rec.error = None
        table = rec.outputs.get("segments")
        if isinstance(table, dict) and "segments" in table:  # prepare (raw or import)
            self.segments = list(table["segments"])

    def fail(self, stage: str, error: BaseException | str) -> None:
        rec = self.stages.setdefault(stage, StageRecord())
        rec.status = StageStatus.FAILED
        rec.finished = _now()
        rec.error = f"{type(error).__name__}: {error}" if isinstance(error, BaseException) else error
