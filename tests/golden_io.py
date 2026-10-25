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


def load_case(function: str, case: str) -> GoldenCase:
    import h5py

    path = GOLDEN / function / f"{case}.h5"
    if not path.exists():
        pytest.skip(f"golden file {path.relative_to(GOLDEN)} not exported")
    with h5py.File(path, "r") as f:
        layout = f.attrs.get("layout", b"")
        layout = layout.decode() if isinstance(layout, bytes) else layout
        cm = layout == "matlab-column-major"
        opts = f.attrs.get("options", "{}")
        opts = json.loads(opts.decode() if isinstance(opts, bytes) else opts)
        inputs = _read_group(f["inputs"], cm) if "inputs" in f else {}
        outputs = _read_group(f["outputs"], cm) if "outputs" in f else {}
    return GoldenCase(function, case, opts, inputs, outputs)


def list_cases(function: str) -> list[str]:
    folder = GOLDEN / function
    return sorted(p.stem for p in folder.glob("*.h5")) if folder.exists() else []
