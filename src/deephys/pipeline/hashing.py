"""Canonical hashing of parameters and inputs.

The hash is SHA-256 of a canonical JSON encoding, so it is stable across platforms, Python
versions and dict orders. It replaces MATLAB DeePhys's ``paramHash``, which hashed an
undocumented byte stream and cannot be reproduced.
"""

from __future__ import annotations

import dataclasses
import enum
import hashlib
import json
import math
from collections.abc import Mapping
from pathlib import PurePath
from typing import Any

import numpy as np


def canonicalize(obj: Any) -> Any:
    """Convert ``obj`` to plain JSON types with a single, unambiguous encoding.

    - Mappings get string keys (sorted at encoding time); dataclasses and pydantic models
      become mappings of their fields.
    - Tuples, lists and 1-D arrays become lists; n-D arrays become ``{"shape", "data"}``.
    - Floats that are integral stay floats (``1.0`` and ``1`` hash differently); NaN and
      infinities become tagged strings, because JSON has no encoding for them.
    - Paths become POSIX strings.
    """
    if obj is None or isinstance(obj, (bool, str)):
        return obj
    if isinstance(obj, enum.Enum):
        return canonicalize(obj.value)
    if isinstance(obj, (int, np.integer)) and not isinstance(obj, np.bool_):
        return int(obj)
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, (float, np.floating)):
        x = float(obj)
        if math.isnan(x):
            return "__nan__"
        if math.isinf(x):
            return "__inf__" if x > 0 else "__-inf__"
        return x
    if isinstance(obj, PurePath):
        return obj.as_posix()
    if hasattr(obj, "model_dump"):  # pydantic
        return canonicalize(obj.model_dump(mode="python"))
    if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        return {f.name: canonicalize(getattr(obj, f.name)) for f in dataclasses.fields(obj)}
    if isinstance(obj, Mapping):
        out = {}
        for k, v in obj.items():
            key = str(canonicalize(k)) if not isinstance(k, str) else k
            if key in out:
                raise ValueError(f"Keys collide after canonicalisation: {key!r}")
            out[key] = canonicalize(v)
        return out
    if isinstance(obj, np.ndarray):
        if obj.ndim <= 1:
            return [canonicalize(x) for x in obj.tolist()]
        return {"shape": list(obj.shape), "data": [canonicalize(x) for x in obj.ravel().tolist()]}
    if isinstance(obj, (list, tuple)):
        return [canonicalize(x) for x in obj]
    if isinstance(obj, (set, frozenset)):
        items = [canonicalize(x) for x in obj]
        return sorted(items, key=lambda x: json.dumps(x, sort_keys=True))
    raise TypeError(f"Cannot canonicalise object of type {type(obj).__name__}")


def canonical_json(obj: Any) -> str:
    """Canonical JSON text of ``obj`` (sorted keys, no whitespace, UTF-8 characters kept)."""
    return json.dumps(
        canonicalize(obj), sort_keys=True, separators=(",", ":"), ensure_ascii=False,
        allow_nan=False,
    )


def stable_hash(obj: Any, length: int = 16) -> str:
    """Hex SHA-256 of the canonical JSON of ``obj``, truncated to ``length`` characters."""
    if not 8 <= length <= 64:
        raise ValueError("length must be between 8 and 64")
    return hashlib.sha256(canonical_json(obj).encode("utf-8")).hexdigest()[:length]
