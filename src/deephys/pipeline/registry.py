"""Project index of well manifests in a SQLite database.

The database ``deephys.sqlite`` lives in the output root. Each well's ``manifest.json`` is the
source of truth; the database is a query index over them, so :meth:`Registry.rebuild` can
recreate it from the manifests at any time. Several processes may write at once: every
upsert is one short ``BEGIN IMMEDIATE`` transaction, with a 30 s busy timeout.

The database uses SQLite's rollback journal rather than WAL, whose shared-memory index does
not work on network filesystems; writes are few and short, so WAL would gain little.
"""

from __future__ import annotations

import datetime as _dt
import json
import logging
import sqlite3
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import pandas as pd

from .manifest import MANIFEST_NAME, Manifest, StageStatus

logger = logging.getLogger(__name__)

DB_NAME = "deephys.sqlite"
_INFO_KEYS = ("session", "chip_id", "stream_id")
_WELL_COLUMNS = ("well_id", "folder", "session", "chip_id", "stream_id", "updated")

_SCHEMA = (
    """CREATE TABLE IF NOT EXISTS wells (
        well_id TEXT PRIMARY KEY,
        folder TEXT NOT NULL,
        session TEXT,
        chip_id TEXT,
        stream_id TEXT,
        updated TEXT NOT NULL
    )""",
    """CREATE TABLE IF NOT EXISTS stages (
        well_id TEXT NOT NULL,
        stage TEXT NOT NULL,
        status TEXT NOT NULL,
        key TEXT,
        finished TEXT,
        error TEXT,
        PRIMARY KEY (well_id, stage)
    )""",
    """CREATE TABLE IF NOT EXISTS metadata (
        well_id TEXT NOT NULL,
        key TEXT NOT NULL,
        value TEXT NOT NULL,
        PRIMARY KEY (well_id, key)
    )""",
)
_TABLES = ("metadata", "stages", "wells")


def _now() -> str:
    return _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds")


def _text(value: Any) -> str | None:
    return None if value is None else str(value)


class Registry:
    """Query index over the well manifests under ``root``.

    Parameters
    ----------
    root
        Output root; the database is created at ``root / "deephys.sqlite"``.

    Use as a context manager or call :meth:`close` when done.
    """

    def __init__(self, root: str | Path) -> None:
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.path = self.root / DB_NAME
        self._conn = sqlite3.connect(str(self.path), timeout=30, isolation_level=None)
        self._conn.execute("PRAGMA journal_mode=DELETE")
        with self._write() as conn:
            for statement in _SCHEMA:
                conn.execute(statement)

    # ---- lifecycle ---------------------------------------------------------------------
    def close(self) -> None:
        self._conn.close()

    def __enter__(self) -> Registry:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    @contextmanager
    def _write(self) -> Iterator[sqlite3.Connection]:
        """One write transaction; takes the write lock up front and rolls back on error."""
        self._conn.execute("BEGIN IMMEDIATE")
        try:
            yield self._conn
        except BaseException:
            self._conn.execute("ROLLBACK")
            raise
        else:
            self._conn.execute("COMMIT")

    # ---- writes ------------------------------------------------------------------------
    def upsert(
        self,
        manifest: Manifest,
        folder: Path | str,
        info: Mapping[str, Any] | None = None,
        metadata: Mapping[str, Any] | None = None,
    ) -> None:
        """Insert or replace a well and its stages and metadata.

        Parameters
        ----------
        manifest
            The well's manifest, as saved in ``folder``.
        folder
            The well's output folder, inside the registry root.
        info
            ``session``, ``chip_id`` and ``stream_id``; missing keys are stored as NULL.
        metadata
            JSON-serialisable user metadata. ``None`` stores no metadata rows.

        Raises
        ------
        ValueError
            If ``folder`` is outside the root or ``info`` has unknown keys.
        """
        rel = self._relative(folder)
        info = _check_info(info)
        meta_rows = _metadata_rows(metadata)
        stage_rows = [
            (manifest.well_id, name, StageStatus(rec.status).value, rec.key, rec.finished,
             rec.error)
            for name, rec in manifest.stages.items()
        ]
        with self._write() as conn:
            _write_well(conn, manifest.well_id, rel, info, stage_rows, meta_rows)

    def remove(self, well_id: str) -> bool:
        """Delete a well from the index. Returns False if it was not there."""
        with self._write() as conn:
            cur = conn.execute("DELETE FROM wells WHERE well_id = ?", (well_id,))
            conn.execute("DELETE FROM stages WHERE well_id = ?", (well_id,))
            conn.execute("DELETE FROM metadata WHERE well_id = ?", (well_id,))
            return cur.rowcount > 0

    def rebuild(self) -> int:
        """Drop the index and recreate it from every ``manifest.json`` under the root.

        Session, chip and stream come from ``manifest.config["well"]`` if present, else NULL;
        ``manifest.config["well"]["metadata"]`` supplies the metadata rows.

        Returns
        -------
        int
            Number of wells indexed.

        Raises
        ------
        ValueError
            If two manifests claim the same well id. The existing index is kept.
        """
        entries: dict[str, tuple[Manifest, str, dict[str, Any], dict[str, Any] | None]] = {}
        for manifest_path in sorted(self.root.rglob(MANIFEST_NAME)):
            folder = manifest_path.parent
            manifest = Manifest.load(folder)
            if manifest.well_id in entries:
                raise ValueError(
                    f"Well {manifest.well_id!r} is in two folders: "
                    f"{entries[manifest.well_id][1]} and {self._relative(folder)}"
                )
            well = manifest.config.get("well")
            well = well if isinstance(well, dict) else {}
            info = _check_info({k: well.get(k) for k in _INFO_KEYS if well.get(k) is not None})
            meta = well.get("metadata")
            entries[manifest.well_id] = (manifest, self._relative(folder), info,
                                         meta if isinstance(meta, dict) else None)

        with self._write() as conn:
            for table in _TABLES:
                conn.execute(f"DROP TABLE IF EXISTS {table}")
            for statement in _SCHEMA:
                conn.execute(statement)
            for manifest, rel, info, meta in entries.values():
                stage_rows = [
                    (manifest.well_id, name, StageStatus(rec.status).value, rec.key,
                     rec.finished, rec.error)
                    for name, rec in manifest.stages.items()
                ]
                _write_well(conn, manifest.well_id, rel, info, stage_rows, _metadata_rows(meta))
        logger.info("Rebuilt registry %s with %d wells", self.path, len(entries))
        return len(entries)

    # ---- reads -------------------------------------------------------------------------
    def wells(
        self, stage: str | None = None, status: str | StageStatus | None = None
    ) -> pd.DataFrame:
        """Wells as a table, optionally only those whose ``stage`` has the given status.

        With ``stage``, the table adds the stage's ``status``, ``key``, ``finished`` and
        ``error`` columns.

        Raises
        ------
        ValueError
            If ``status`` is given without ``stage``, or the status is unknown.
        """
        if stage is None:
            if status is not None:
                raise ValueError("status filter needs a stage")
            sql = "SELECT * FROM wells ORDER BY well_id"
            params: tuple[Any, ...] = ()
        else:
            sql = (
                "SELECT w.*, s.stage, s.status, s.key, s.finished, s.error "
                "FROM wells w JOIN stages s ON s.well_id = w.well_id WHERE s.stage = ?"
            )
            params = (stage,)
            if status is not None:
                sql += " AND s.status = ?"
                params += (StageStatus(status).value,)
            sql += " ORDER BY w.well_id"
        return pd.read_sql_query(sql, self._conn, params=params)

    def get(self, well_id: str) -> dict[str, Any]:
        """All fields of one well: its columns, ``stages`` and decoded ``metadata``.

        Raises
        ------
        KeyError
            If the well is not indexed.
        """
        row = self._conn.execute(
            f"SELECT {', '.join(_WELL_COLUMNS)} FROM wells WHERE well_id = ?", (well_id,)
        ).fetchone()
        if row is None:
            raise KeyError(f"No well {well_id!r} in {self.path}")
        out: dict[str, Any] = dict(zip(_WELL_COLUMNS, row))
        out["stages"] = {
            stage: {"status": status, "key": key, "finished": finished, "error": error}
            for stage, status, key, finished, error in self._conn.execute(
                "SELECT stage, status, key, finished, error FROM stages WHERE well_id = ? "
                "ORDER BY stage", (well_id,))
        }
        out["metadata"] = {
            key: json.loads(value)
            for key, value in self._conn.execute(
                "SELECT key, value FROM metadata WHERE well_id = ? ORDER BY key", (well_id,))
        }
        return out

    # ---- helpers -----------------------------------------------------------------------
    def _relative(self, folder: Path | str) -> str:
        folder = Path(folder)
        try:
            rel = folder.resolve().relative_to(self.root.resolve())
        except ValueError as err:
            raise ValueError(f"{folder} is outside the registry root {self.root}") from err
        return rel.as_posix()


def _check_info(info: Mapping[str, Any] | None) -> dict[str, str | None]:
    info = dict(info or {})
    unknown = set(info) - set(_INFO_KEYS)
    if unknown:
        raise ValueError(f"Unknown info keys {sorted(unknown)}; allowed: {list(_INFO_KEYS)}")
    return {k: _text(info.get(k)) for k in _INFO_KEYS}


def _metadata_rows(metadata: Mapping[str, Any] | None) -> list[tuple[str, str]]:
    if metadata is None:
        return []
    rows = []
    for key, value in metadata.items():
        if not isinstance(key, str):
            raise ValueError(f"Metadata keys must be strings, got {key!r}")
        rows.append((key, json.dumps(value, sort_keys=True, allow_nan=False)))
    return rows


def _write_well(
    conn: sqlite3.Connection,
    well_id: str,
    folder: str,
    info: dict[str, str | None],
    stage_rows: list[tuple[Any, ...]],
    meta_rows: list[tuple[str, str]],
) -> None:
    conn.execute(
        "INSERT OR REPLACE INTO wells (well_id, folder, session, chip_id, stream_id, updated) "
        "VALUES (?, ?, ?, ?, ?, ?)",
        (well_id, folder, info["session"], info["chip_id"], info["stream_id"], _now()),
    )
    conn.execute("DELETE FROM stages WHERE well_id = ?", (well_id,))
    conn.executemany("INSERT INTO stages VALUES (?, ?, ?, ?, ?, ?)", stage_rows)
    conn.execute("DELETE FROM metadata WHERE well_id = ?", (well_id,))
    conn.executemany(
        "INSERT INTO metadata VALUES (?, ?, ?)",
        [(well_id, key, value) for key, value in meta_rows],
    )
