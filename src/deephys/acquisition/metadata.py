"""User metadata for recordings, merged with what the raw file provides.

A CSV or YAML table holds one row per recording. A row identifies its recording by ``file``
(a name, relative path or glob matched against the raw file path) or by ``chip_id``, with an
optional ``well``. Typed fields are validated; other columns are kept as strings in
``RecordingMetadata.extra``.

When several rows match a recording, the more specific row wins (``file`` over
``chip_id`` + ``well`` over ``chip_id``) and fields merge from the least to the most specific
row. Two rows of the same specificity that give a field different values are an error.
"""

from __future__ import annotations

import csv
import fnmatch
import logging
import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from datetime import date, datetime
from pathlib import Path
from typing import Any

import yaml
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    ValidationError,
    field_validator,
    model_validator,
)

logger = logging.getLogger(__name__)

_IDENTITY_KEYS = ("file", "chip_id", "well")
_SORT_RE = re.compile(r"(\d+(?:\.\d+)?)?\s*-\s*(\d+(?:\.\d+)?)?")
_PAIR_RE = re.compile(r"(\d+(?:\.\d+)?)\s*-\s*(\d+(?:\.\d+)?)")
_WELL_RE = re.compile(r"(?:well)?(\d+)", re.IGNORECASE)
_EXTRA_PREFIX = "extra."


def normalize_stream_id(value: Any) -> str:
    """Stream id such as ``"well000"``; ``"0"``, ``"000"`` and ``"well000"`` are equivalent.

    Raises
    ------
    ValueError
        If ``value`` is not a well number.
    """
    match = _WELL_RE.fullmatch(str(value).strip())
    if match is None:
        raise ValueError(f"well {value!r} must be a stream number such as 0, 000 or well000")
    return f"well{int(match.group(1)):03d}"


def _parse_date(value: Any) -> date | None:
    if value is None:
        return None
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    text = str(value).strip()
    try:
        if re.fullmatch(r"\d{4}-\d{2}-\d{2}", text):
            return date.fromisoformat(text)
        if re.fullmatch(r"\d{8}", text):
            return date(int(text[:4]), int(text[4:6]), int(text[6:]))
        if re.fullmatch(r"\d{6}", text):
            return date(2000 + int(text[:2]), int(text[2:4]), int(text[4:]))
    except ValueError as err:
        raise ValueError(f"plating_date {text!r} is not a valid date") from err
    raise ValueError(f"plating_date {text!r} must be YYYY-MM-DD, YYYYMMDD or YYMMDD")


def _parse_sort_window(value: Any) -> tuple[float | None, float | None] | None:
    if value is None:
        return None
    if isinstance(value, str):
        match = _SORT_RE.fullmatch(value.strip())
        if match is None:
            raise ValueError(
                f"sort_window {value!r} must look like 'start-end' in seconds, "
                "e.g. '60-660', '-600' or '60-'"
            )
        start = None if match.group(1) is None else float(match.group(1))
        end = None if match.group(2) is None else float(match.group(2))
    elif isinstance(value, (list, tuple)) and len(value) == 2:
        start, end = (None if v is None else float(v) for v in value)
    else:
        raise ValueError(f"sort_window must be a 'start-end' string, got {value!r}")
    if start is None and end is None:
        raise ValueError(f"sort_window {value!r} needs at least one bound")
    if (start is not None and start < 0) or (end is not None and end <= 0):
        raise ValueError(f"sort_window {value!r} must be non-negative")
    if start is not None and end is not None and start >= end:
        raise ValueError(f"sort_window {value!r} must end after it starts")
    return (start, end)


def _parse_analysis_windows(value: Any) -> tuple[tuple[float, float], ...] | None:
    if value is None:
        return None
    if isinstance(value, str):
        items: list[Any] = value.split(";")
    elif isinstance(value, (list, tuple)):
        items = list(value)
    else:
        raise ValueError(f"analysis_windows must be a 'start-end;start-end' string, got {value!r}")
    windows: list[tuple[float, float]] = []
    for item in items:
        if isinstance(item, str):
            match = _PAIR_RE.fullmatch(item.strip())
            if match is None:
                raise ValueError(
                    f"analysis window {item!r} must look like 'start-end' in seconds, "
                    "e.g. '0-300'"
                )
            start, end = float(match.group(1)), float(match.group(2))
        elif isinstance(item, (list, tuple)) and len(item) == 2:
            start, end = float(item[0]), float(item[1])
        else:
            raise ValueError(f"analysis window {item!r} must be a 'start-end' string")
        if start >= end:
            raise ValueError(f"analysis window {start:g}-{end:g} must end after it starts")
        windows.append((start, end))
    if not windows:
        raise ValueError("analysis_windows is empty")
    windows.sort()
    for (s0, e0), (s1, e1) in zip(windows, windows[1:]):
        if s1 < e0:
            raise ValueError(f"analysis windows {s0:g}-{e0:g} and {s1:g}-{e1:g} overlap")
    return tuple(windows)


def _parse_order(value: Any) -> int | None:
    if value is None:
        return None
    if isinstance(value, bool):
        raise ValueError(f"order must be a non-negative integer, got {value!r}")
    if isinstance(value, str):
        if not value.strip().isdigit():
            raise ValueError(f"order must be a non-negative integer, got {value!r}")
        value = int(value.strip())
    if not isinstance(value, int) or value < 0:
        raise ValueError(f"order must be a non-negative integer, got {value!r}")
    return value


def _text(value: Any) -> str | None:
    if value is None:
        return None
    return str(value).strip() or None


class RecordingMetadata(BaseModel):
    """User-supplied metadata of one recording.

    Unset fields are ``None``. Columns that are not typed fields are stored as strings in
    ``extra``.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    plating_date: date | None = None
    condition: str | None = None
    treatment: str | None = None
    segment_label: str | None = None
    sort_window: tuple[float | None, float | None] | None = None
    analysis_windows: tuple[tuple[float, float], ...] | None = None
    experiment: str | None = None
    order: int | None = None
    # Wells with the same value form one track group for unit tracking across sessions
    # (default: same chip and well).
    track_group: str | None = None
    extra: dict[str, str] = Field(default_factory=dict)

    @model_validator(mode="before")
    @classmethod
    def _collect_extra(cls, data: Any) -> Any:
        if not isinstance(data, Mapping):
            return data
        data = dict(data)
        extra = data.pop("extra", None) or {}
        if not isinstance(extra, Mapping):
            raise ValueError("extra must be a mapping of names to values")
        extra = {str(k): str(v) for k, v in extra.items()}
        for key in [k for k in data if k not in cls.model_fields]:
            value = data.pop(key)
            if value is not None:
                extra[str(key)] = str(value)
        data["extra"] = extra
        return data

    @field_validator("plating_date", mode="before")
    @classmethod
    def _v_date(cls, value: Any) -> Any:
        return _parse_date(value)

    @field_validator("sort_window", mode="before")
    @classmethod
    def _v_sort(cls, value: Any) -> Any:
        return _parse_sort_window(value)

    @field_validator("analysis_windows", mode="before")
    @classmethod
    def _v_analysis(cls, value: Any) -> Any:
        return _parse_analysis_windows(value)

    @field_validator("order", mode="before")
    @classmethod
    def _v_order(cls, value: Any) -> Any:
        return _parse_order(value)

    @field_validator("condition", "treatment", "segment_label", "experiment", "track_group",
                     mode="before")
    @classmethod
    def _v_text(cls, value: Any) -> Any:
        return _text(value)


def _normalize_path(text: str) -> str:
    return "/".join(p for p in re.split(r"[\\/]+", text.strip()) if p not in ("", "."))


def _is_windows_style(path: str) -> bool:
    return "\\" in path or re.match(r"^[A-Za-z]:", path) is not None or path.startswith("//")


def _file_matches(pattern: str, raw_path: str) -> bool:
    """True if ``pattern`` (name, relative path or glob) matches a trailing part of the path.

    Patterns with a leading slash or a drive letter must match the whole path. Matching is
    case-insensitive when the raw path is Windows-style.
    """
    fold = str.lower if _is_windows_style(raw_path) else (lambda s: s)
    pat = fold(_normalize_path(pattern))
    parts = fold(_normalize_path(raw_path)).split("/")
    if pattern.strip().startswith(("/", "\\")) or re.match(r"^\s*[A-Za-z]:", pattern):
        return fnmatch.fnmatchcase("/".join(parts), pat)
    return any(fnmatch.fnmatchcase("/".join(parts[k:]), pat) for k in range(len(parts)))


@dataclass(frozen=True)
class MetadataRow:
    """One row of a metadata table: its identifiers and parsed values."""

    source: str
    file: str | None
    chip_id: str | None
    stream_id: str | None
    meta: RecordingMetadata

    @property
    def level(self) -> int:
        """Specificity: 3 for a file row, 2 for chip + well, 1 for chip only."""
        if self.file is not None:
            return 3
        return 2 if self.stream_id is not None else 1

    def matches(self, raw_path: str, stream_id: str, chip_id: str | None) -> bool:
        if self.file is not None and not _file_matches(self.file, raw_path):
            return False
        if self.chip_id is not None and self.chip_id != chip_id:
            return False
        return self.stream_id is None or self.stream_id == stream_id

    def fields(self) -> dict[str, Any]:
        """Set fields as a flat mapping; extra columns are keyed ``extra.<name>``."""
        out: dict[str, Any] = {}
        for key, value in self.meta.model_dump().items():
            if key == "extra":
                out.update({f"{_EXTRA_PREFIX}{k}": v for k, v in value.items()})
            elif value is not None:
                out[key] = value
        return out


def _describe(err: ValidationError) -> str:
    parts = []
    for e in err.errors():
        loc = ".".join(str(p) for p in e["loc"])
        msg = e["msg"].removeprefix("Value error, ")
        parts.append(f"{loc}: {msg}" if loc else msg)
    return "; ".join(parts)


def _clean(value: Any) -> Any:
    if isinstance(value, str):
        return value.strip() or None
    return value


def _make_row(path: Path, number: int, record: Mapping[Any, Any]) -> MetadataRow:
    source = f"{path}, row {number}"
    values = {str(k).strip().lower(): _clean(v) for k, v in record.items()}
    file_pattern = values.pop("file", None)
    chip = values.pop("chip_id", None)
    well = values.pop("well", None)
    if file_pattern is None and chip is None:
        raise ValueError(f"{source}: a row needs 'file' or 'chip_id'")
    try:
        stream = None if well is None else normalize_stream_id(well)
    except ValueError as err:
        raise ValueError(f"{source}: {err}") from err
    fields = {k: v for k, v in values.items() if v is not None}
    try:
        meta = RecordingMetadata.model_validate(fields)
    except ValidationError as err:
        raise ValueError(f"{source}: {_describe(err)}") from err
    return MetadataRow(
        source=source,
        file=None if file_pattern is None else str(file_pattern),
        chip_id=None if chip is None else str(chip),
        stream_id=stream,
        meta=meta,
    )


def _read_csv(path: Path) -> list[tuple[int, dict[str, Any]]]:
    records = []
    with open(path, newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames is None:
            raise ValueError(f"{path}: empty file, expected a header row")
        names = [(n or "").strip().lower() for n in reader.fieldnames]
        if len(set(names)) != len(names) or "" in names:
            raise ValueError(f"{path}: header names must be unique and non-empty: {names}")
        reader.fieldnames = names
        for record in reader:
            number = reader.line_num
            if None in record:
                raise ValueError(f"{path}, row {number}: more cells than header columns")
            if all(_clean(v) is None for v in record.values()):
                continue
            records.append((number, record))
    return records


def _read_yaml(path: Path) -> list[tuple[int, dict[str, Any]]]:
    with open(path, encoding="utf-8") as f:
        try:
            data = yaml.safe_load(f)
        except (yaml.YAMLError, ValueError) as err:
            raise ValueError(f"{path}: cannot parse YAML: {err}") from err
    if data is None:
        return []
    if not isinstance(data, list):
        raise ValueError(f"{path}: top level must be a list of mappings, one per recording")
    records = []
    for number, item in enumerate(data, start=1):
        if not isinstance(item, Mapping):
            raise ValueError(f"{path}, row {number}: expected a mapping, got {type(item).__name__}")
        records.append((number, item))
    return records


@dataclass(frozen=True)
class MetadataTable:
    """Parsed metadata rows of one CSV or YAML file."""

    source: str
    rows: tuple[MetadataRow, ...]

    @classmethod
    def read(cls, path: str | Path) -> MetadataTable:
        """Read a CSV (header row, one recording per row) or YAML (list of mappings) file.

        Row numbers in errors are CSV line numbers (the header is line 1) or YAML list
        positions (1-based).

        Raises
        ------
        ValueError
            On an unknown file type or any invalid row; the message names the file and row.
        """
        path = Path(path)
        suffix = path.suffix.lower()
        if suffix == ".csv":
            records = _read_csv(path)
        elif suffix in (".yaml", ".yml"):
            records = _read_yaml(path)
        else:
            raise ValueError(f"{path}: metadata must be a .csv, .yaml or .yml file")
        rows = tuple(_make_row(path, number, record) for number, record in records)
        logger.info("Read %d metadata rows from %s", len(rows), path)
        return cls(source=str(path), rows=rows)

    def lookup(self, raw_path: str | Path, stream_id: str,
               chip_id: str | None = None) -> RecordingMetadata:
        """Metadata of one recording, merged from its matching rows.

        Parameters
        ----------
        raw_path
            Path of the raw file.
        stream_id
            Well of the recording, in any form accepted by :func:`normalize_stream_id`.
        chip_id
            Chip of the recording, if known. Rows that name a chip never match without it.

        Returns
        -------
        RecordingMetadata
            Empty if no row matches.

        Raises
        ------
        ValueError
            If two matching rows of the same specificity give a field different values.
        """
        raw = str(raw_path)
        stream = normalize_stream_id(stream_id)
        chip = None if chip_id is None else str(chip_id).strip()
        by_level: dict[int, list[MetadataRow]] = {}
        for row in self.rows:
            if row.matches(raw, stream, chip):
                by_level.setdefault(row.level, []).append(row)
        merged: dict[str, Any] = {}
        for level in sorted(by_level):
            merged.update(_merge_level(by_level[level]))
        return _build(merged)

    def warn_unmatched(self, recordings: Iterable[tuple[str | Path, str, str | None]]) -> None:
        """Log recordings that no row matches and rows that match no recording.

        ``recordings``: ``(raw_path, stream_id, chip_id)`` of every planned recording. Both
        cases usually mean a mistyped key; a row with ``chip_id`` cannot match recordings
        without a chip ID (imported sortings, some raw files), which ``file`` rows can.
        """
        keys = [(str(r), normalize_stream_id(s), None if c is None else str(c).strip())
                for r, s, c in recordings]
        hits = [[row.matches(*k) for k in keys] for row in self.rows]
        unmatched_rows = [row.source for row, h in zip(self.rows, hits) if not any(h)]
        missing = [k[0] for i, k in enumerate(keys) if not any(h[i] for h in hits)]
        if unmatched_rows:
            logger.warning("%d metadata row(s) match no recording (first: %s); rows keyed by "
                           "chip_id need a chip ID in the data, rows keyed by file do not",
                           len(unmatched_rows), "; ".join(unmatched_rows[:3]))
        if missing:
            logger.warning("%d of %d recording(s) have no metadata row (first: %s)", len(missing),
                           len(keys), "; ".join(missing[:3]))


def _merge_level(rows: list[MetadataRow]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    origin: dict[str, MetadataRow] = {}
    for row in rows:
        for key, value in row.fields().items():
            if key in out and out[key] != value:
                raise ValueError(
                    f"Conflicting {key!r} for the same recording: {origin[key].source} "
                    f"gives {out[key]!r}, {row.source} gives {value!r}"
                )
            if key not in out:
                out[key] = value
                origin[key] = row
    return out


def _build(flat: dict[str, Any]) -> RecordingMetadata:
    kwargs: dict[str, Any] = {}
    extra: dict[str, str] = {}
    for key, value in flat.items():
        if key.startswith(_EXTRA_PREFIX):
            extra[key[len(_EXTRA_PREFIX):]] = value
        else:
            kwargs[key] = value
    return RecordingMetadata.model_validate({**kwargs, "extra": extra})


def div(meta: RecordingMetadata, recording_start: str | datetime | date | None) -> int | None:
    """Days in vitro: recording date minus plating date.

    Parameters
    ----------
    meta
        Metadata with ``plating_date``.
    recording_start
        Recording start as a date, datetime or ISO string (``YYYY-MM-DD`` or
        ``YYYY-MM-DDTHH:MM:SS``). A blank string counts as missing.

    Returns
    -------
    int or None
        ``None`` if either date is missing.

    Raises
    ------
    ValueError
        If the recording start is not a valid date or precedes plating.
    """
    if meta.plating_date is None or recording_start is None:
        return None
    if isinstance(recording_start, str):
        if not recording_start.strip():
            return None
        try:
            recorded = datetime.fromisoformat(recording_start.strip()).date()
        except ValueError as err:
            raise ValueError(f"recording_start {recording_start!r} is not an ISO date") from err
    elif isinstance(recording_start, datetime):
        recorded = recording_start.date()
    else:
        recorded = recording_start
    days = (recorded - meta.plating_date).days
    if days < 0:
        raise ValueError(f"Recording on {recorded} precedes plating on {meta.plating_date}")
    return days
