"""Synthetic half-recording templates with known unit identities across sessions.

A unit is a soma position plus a waveform shape. Its templates decay with distance from the
soma, arrive later further away (a propagation delay) and get independent noise in each
recording half. Sessions record different (overlapping) blocks of the MaxWell grid, so a
session pair shares only part of its electrodes.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

FS = 10000.0
N_T = 40
NBEFORE = 20
PITCH = 17.5
COLS = 220


def block(cols, rows) -> np.ndarray:
    """Electrode IDs of a block of grid columns x rows."""
    return np.array([r * COLS + c for r in rows for c in cols], dtype=np.int64)


def xy(electrodes) -> np.ndarray:
    e = np.asarray(electrodes)
    return np.column_stack([(e % COLS) * PITCH, (e // COLS) * PITCH]).astype(float)


def make_units(n: int, x_range, y_range, seed: int, min_spacing_um: float = 15.0) -> list[dict]:
    """Units with random soma positions (at least ``min_spacing_um`` apart) and waveform shapes."""
    rng = np.random.default_rng(seed)
    somas: list[np.ndarray] = []
    while len(somas) < n:
        p = np.array([rng.uniform(*x_range), rng.uniform(*y_range)])
        if all(np.linalg.norm(p - q) >= min_spacing_um for q in somas):
            somas.append(p)
    return [{"soma": soma,
             "amp": rng.uniform(60, 200), "width": rng.uniform(1.0, 2.5),
             "repol": rng.uniform(0.2, 0.6), "repol_delay": rng.uniform(3, 7),
             "decay_um": rng.uniform(25, 60), "speed": rng.uniform(0.2, 0.6),
             "direction": rng.uniform(0, 2 * np.pi)} for soma in somas]


def template(unit: dict, positions: np.ndarray, scale: float = 1.0) -> np.ndarray:
    """(samples, channels) template of ``unit`` on electrodes at ``positions``."""
    t = np.arange(N_T, dtype=float)[:, None]
    rel = positions - unit["soma"][None, :]
    dist = np.linalg.norm(rel, axis=1)
    # delay grows with distance along the unit's axon direction (samples per 17.5 µm * speed)
    along = rel @ np.array([np.cos(unit["direction"]), np.sin(unit["direction"])])
    delay = unit["speed"] * np.clip(along, 0, None) / PITCH
    t0 = NBEFORE + delay[None, :]
    trough = -np.exp(-0.5 * ((t - t0) / unit["width"]) ** 2)
    peak = unit["repol"] * np.exp(-0.5 * ((t - t0 - unit["repol_delay"]) / (2 * unit["width"])) ** 2)
    space = np.exp(-dist / unit["decay_um"])[None, :]
    return scale * unit["amp"] * (trough + peak) * space


def write_session(path: Path, units: list[dict], unit_ids, electrodes, seed: int,
                  noise_uv: float = 2.0, n_spikes=(200, 200), scale: float = 1.0) -> Path:
    """A ``templates_halves.npz`` as deephys analyze writes it."""
    rng = np.random.default_rng(seed)
    pos = xy(electrodes)
    t = np.stack([template(u, pos, scale) for u in units]).astype(np.float32)  # units, T, ch
    halves = np.stack([t + rng.normal(0, noise_uv, t.shape), t + rng.normal(0, noise_uv, t.shape)],
                      axis=3).astype(np.float32)
    np.savez_compressed(path, templates=halves, n_spikes=np.tile(np.asarray(n_spikes), (len(units), 1)),
                        unit_ids=np.asarray(unit_ids, dtype=np.int64), nbefore=NBEFORE, fs=FS,
                        electrode_ids=np.asarray(electrodes, dtype=np.int64), xy_um=pos,
                        duration_s=600.0)
    return path


def two_sessions(folder: Path, n_shared: int = 30, n_only: int = 8, seed: int = 0):
    """Sessions A and B on layouts shifted by 10 columns (20 of 30 columns shared).

    ``n_shared`` units sit on the shared columns and are recorded in both sessions (B gives them
    other ids, in another order); ``n_only`` units per session sit on its own columns.
    Returns the two npz paths and the truth ``{a_unit_id: b_unit_id}``.
    """
    folder.mkdir(parents=True, exist_ok=True)
    rows = range(0, 24)
    el_a, el_b = block(range(0, 30), rows), block(range(10, 40), rows)
    ymax = 23 * PITCH
    shared = make_units(n_shared, (12 * PITCH, 27 * PITCH), (1 * PITCH, ymax - PITCH), seed)
    only_a = make_units(n_only, (0, 6 * PITCH), (1 * PITCH, ymax - PITCH), seed + 1)
    only_b = make_units(n_only, (33 * PITCH, 39 * PITCH), (1 * PITCH, ymax - PITCH), seed + 2)
    ids_a = list(range(n_shared + n_only))
    order = np.random.default_rng(seed + 3).permutation(n_shared)
    ids_b_shared = [500 + int(k) for k in order]
    a = write_session(folder / "a.npz", shared + only_a, ids_a, el_a, seed + 4)
    b = write_session(folder / "b.npz", shared + only_b, ids_b_shared + list(range(900, 900 + n_only)),
                      el_b, seed + 5, scale=0.95)
    truth = {k: ids_b_shared[k] for k in range(n_shared)}
    return a, b, truth, shared


def write_well(root: Path, well_id: str, halves: Path | None, chip: str = "chip1",
               stream: str = "well000", start_time: str = "2026-01-01T10:00:00", div: int | None = None,
               track_group: str | None = None, analyze_key: str = "k", workflow: str = "raw",
               analyze_status: str = "done") -> Path:
    """A well folder with the manifest fields the track step reads."""
    folder = root / "wells" / well_id
    (folder / "analyze").mkdir(parents=True, exist_ok=True)
    outputs = {"templates_file": "analyze/templates_analyzer.npz"}
    if halves is not None:
        target = folder / "analyze" / "templates_halves.npz"
        target.write_bytes(Path(halves).read_bytes())
        outputs["halves_file"] = "analyze/templates_halves.npz"
    meta = {"file": "data.raw.h5", "start_time": start_time}
    if div is not None:
        meta["div"] = div
    if track_group is not None:
        meta["track_group"] = track_group
    stages = {s: {"status": "done", "key": s, "outputs": {}} for s in ("prepare", "sort", "curate")}
    stages["analyze"] = {"status": analyze_status, "key": analyze_key, "outputs": outputs}
    manifest = {"schema": 1, "well_id": well_id, "inputs": [{"path": "x", "sort_window": None}],
                "segments": [], "stages": stages,
                "config": {"well": {"well_id": well_id, "session": "s", "chip_id": chip,
                                    "stream_id": stream, "workflow": workflow, "metadata": [meta]}}}
    (folder / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    return folder
