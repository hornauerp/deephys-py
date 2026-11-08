"""Helpers shared by the validation scripts: configuration, provenance, comparison, reports."""

from __future__ import annotations

import datetime as _dt
import subprocess
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

REPO = Path(__file__).resolve().parents[1]

# Tolerance tiers of the port's verification plan (largest relative difference per column)
TIERS = (("exact", 1e-9), ("close", 1e-6), ("numeric", 1e-3))


def load_config(path: str | Path) -> dict[str, Any]:
    cfg = yaml.safe_load(Path(path).read_text()) or {}
    if "out" not in cfg:
        raise ValueError(f"{path}: 'out' (output folder) is required")
    cfg["out"] = Path(cfg["out"])
    return cfg


def check_out(out: Path, inputs: list[str | Path]) -> None:
    """Outputs never go inside an input folder."""
    o = out.absolute()
    for i in inputs:
        i = Path(i).absolute()
        if o == i or i in o.parents:
            raise ValueError(f"output folder {o} is inside the input {i}")


def git_state(path: str | Path) -> dict[str, str | None]:
    def run(*args):
        try:
            return subprocess.run(["git", "-C", str(path), *args], capture_output=True, text=True,
                                  check=True).stdout.strip()
        except (OSError, subprocess.CalledProcessError):
            return None
    dirty = run("status", "--porcelain", "--untracked-files=no")
    return {"commit": run("rev-parse", "HEAD"), "describe": run("describe", "--tags", "--always"),
            "dirty": None if dirty is None else str(bool(dirty))}


def provenance(**others: str | Path) -> dict[str, Any]:
    out = {"date": _dt.datetime.now().isoformat(timespec="seconds"), "deephys-py": git_state(REPO)}
    for name, path in others.items():
        out[name] = git_state(path)
    return out


def rel_diff(a: np.ndarray, b: np.ndarray, atol: float = 1e-12) -> np.ndarray:
    """|a - b| / max(|a|, |b|); 0 where |a - b| <= atol (round-off around zero, e.g. 1e-17
    in one implementation and exactly 0 in the other, is not a relative difference of 1)."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    d = np.abs(a - b)
    scale = np.maximum(np.abs(a), np.abs(b))
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(d > atol, d / scale, 0.0)


def tier(max_rel: float, nan_mismatch: int) -> str:
    if nan_mismatch:
        return "nan_mismatch"
    if not np.isfinite(max_rel):
        return "all_nan"
    for name, tol in TIERS:
        if max_rel <= tol:
            return name
    return "differs"


def compare_values(a, b) -> dict[str, Any]:
    """Element-wise comparison of two equally ordered arrays."""
    a, b = np.asarray(a, float).ravel(), np.asarray(b, float).ravel()
    nan_mm = int((np.isnan(a) != np.isnan(b)).sum())
    ok = ~np.isnan(a) & ~np.isnan(b)
    r = rel_diff(a[ok], b[ok])
    max_rel = float(r.max()) if r.size else np.nan
    return {"n": int(a.size), "n_compared": int(ok.sum()), "nan_mismatch": nan_mm,
            "max_rel": max_rel, "median_rel": float(np.median(r)) if r.size else np.nan,
            "n_rel_gt_1e-6": int((r > 1e-6).sum()), "tier": tier(max_rel, nan_mm)}


def markdown_table(df: pd.DataFrame, floatfmt: str = ".3g") -> str:
    cols = list(df.columns)

    def fmt(v):
        if isinstance(v, float):
            return "" if np.isnan(v) else format(v, floatfmt)
        return str(v)
    lines = ["| " + " | ".join(map(str, cols)) + " |", "|" + "---|" * len(cols)]
    lines += ["| " + " | ".join(fmt(v) for v in row) + " |" for row in df.itertuples(index=False)]
    return "\n".join(lines)
