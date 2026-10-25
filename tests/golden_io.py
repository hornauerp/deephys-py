"""Reader for the MATLAB reference export in ``tests/golden``.

Each case is ``<function>/<case>.h5`` with ``/inputs`` and ``/outputs`` groups and a JSON
``options`` attribute. MATLAB writes column-major, so h5py sees reversed dimensions; arrays
are transposed back here so they have the shape they had in MATLAB. Index-valued datasets
are already 0-based.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pytest

GOLDEN = Path(__file__).parent / "golden"


@dataclass
class GoldenCase:
    function: str
    case: str
    options: dict[str, Any]
    inputs: dict[str, Any]
    outputs: dict[str, Any]


def _read_group(g, column_major: bool) -> dict[str, Any]:
    import h5py

    out: dict[str, Any] = {}
    for name, item in g.items():
        if isinstance(item, h5py.Group):
            out[name] = _read_group(item, column_major)
            continue
        x = item[()]
        if isinstance(x, np.ndarray) and column_major and x.ndim >= 2:
            x = x.transpose()
        out[name] = x
    for name, val in g.attrs.items():
        if name in out:
            continue
        if isinstance(val, bytes):
            val = val.decode()
        if isinstance(val, str):
            try:
                val = json.loads(val)
            except ValueError:
                pass
        out[name] = val
    return out


def _attr_json(f, name: str, default: str = "{}") -> Any:
    val = f.attrs.get(name, default)
    return json.loads(val.decode() if isinstance(val, bytes) else val)


def _get_parent(root: dict[str, Any], path: str) -> tuple[dict[str, Any], str]:
    parts = path.split("/")
    node = root
    for p in parts[:-1]:
        node = node.setdefault(p, {})
    return node, parts[-1]


def _as_list(group: dict[str, Any], n: int) -> list[Any]:
    return [group.get(str(i)) for i in range(n)]


def load_case(function: str, case: str) -> GoldenCase:
    """Read one case; tables, strings, empty arrays and lists are placed at their paths."""
    import h5py
    import pandas as pd

    path = GOLDEN / function / f"{case}.h5"
    if not path.exists():
        pytest.skip(f"golden file {path.relative_to(GOLDEN)} not exported")
    with h5py.File(path, "r") as f:
        layout = f.attrs.get("layout", b"")
        layout = layout.decode() if isinstance(layout, bytes) else layout
        cm = layout == "matlab-column-major"
        opts = _attr_json(f, "options")
        root = {g: _read_group(f[g], cm) if g in f else {} for g in ("inputs", "outputs")}
        extras = {k: _attr_json(f, k) for k in ("tables", "strings", "empty", "lists")}
    for p, file in extras["tables"].items():
        parent, leaf = _get_parent(root, p)
        parent[leaf] = pd.read_parquet(path.parent / file)
    for p, strings in extras["strings"].items():
        parent, leaf = _get_parent(root, p)
        parent[leaf] = strings
    for p, size in extras["empty"].items():
        parent, leaf = _get_parent(root, p)
        parent[leaf] = np.empty(tuple(int(s) for s in size))
    # Deepest first, so nested lists are converted before their parents.
    for p, n in sorted(extras["lists"].items(), key=lambda kv: -kv[0].count("/")):
        parent, leaf = _get_parent(root, p)
        parent[leaf] = _as_list(parent.get(leaf, {}), int(n))
    return GoldenCase(function, case, opts, root["inputs"], root["outputs"])


def list_cases(function: str) -> list[str]:
    folder = GOLDEN / function
    return sorted(p.stem for p in folder.glob("*.h5")) if folder.exists() else []
