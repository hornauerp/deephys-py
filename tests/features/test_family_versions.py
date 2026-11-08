"""Every built-in family's output on a fixed synthetic piece, pinned to the family's version.

A family whose numbers or columns change must get a new version in ``@register`` (the
features stage reruns only then). This test fails when the output changes but the version
does not. After bumping the version, regenerate the pinned file:

    DEEPHYS_UPDATE_FINGERPRINTS=1 pytest tests/features/test_family_versions.py
"""

import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from deephys.features import registry as reg
from deephys.features.registry import FeatureContext, compute_families

PINNED = Path(__file__).parent / "data" / "family_fingerprints.json"
UPDATE = os.environ.get("DEEPHYS_UPDATE_FINGERPRINTS") == "1"
RTOL, ATOL = 1e-6, 1e-9


def _piece(n_units=16, duration=120.0, fs=10000.0, seed=11) -> FeatureContext:
    """Poisson background plus shared bursts every ~4 s; templates on a 4 x 4 grid."""
    rng = np.random.default_rng(seed)
    onsets = np.cumsum(rng.uniform(3.0, 5.0, 40))
    onsets = onsets[onsets < duration - 1]
    trains = {}
    for u in range(n_units):
        rate = rng.uniform(0.5, 4.0)
        bg = rng.uniform(0, duration, rng.poisson(rate * duration))
        burst = [t + np.abs(rng.normal(0.05, 0.04, rng.poisson(6))) for t in onsets]
        t = np.sort(np.concatenate([bg, *burst]))
        t = t[(t >= 0) & (t < duration)]
        trains[u] = t[np.concatenate([[True], np.diff(t) > 0.0025])]  # refractory
    pitch = 17.5
    gx, gy = np.meshgrid(np.arange(4), np.arange(4))
    loc = np.column_stack([gx.ravel(), gy.ravel()]) * pitch
    n_s = 41
    t = (np.arange(n_s) - 13) / fs * 1e3  # ms, trough at sample 13
    templates = np.zeros((n_units, n_s, len(loc)))
    for u in range(n_units):
        width = rng.uniform(0.1, 0.25)
        trough = np.exp(-0.5 * (t / width) ** 2)
        repol = np.exp(-0.5 * ((t - 3 * width) / (2 * width)) ** 2)
        wf = -trough + repol * trough.sum() / repol.sum()  # no DC, like a real template
        centre = loc[u % len(loc)] + rng.normal(0, 3, 2)
        decay = np.exp(-np.linalg.norm(loc - centre, axis=1) / 25.0)
        templates[u] = rng.uniform(40, 150) * wf[:, None] * decay[None, :]
    amplitude = -templates.min(axis=(1, 2))
    return FeatureContext(
        unit_ids=np.arange(n_units), spike_times=trains, duration=duration,
        sampling_frequency=fs, parent_spike_times=trains, parent_duration=duration,
        templates_raw=templates, templates_uv=templates, amplitude_uv=amplitude,
        channel_locations=loc, channel_ids=np.arange(len(loc)), seed=5)


def _summary(values) -> dict:
    a = np.asarray(values, dtype=float).ravel()
    finite = a[np.isfinite(a)]
    return {"n": int(a.size), "n_finite": int(finite.size),
            "sum": float(finite.sum()), "abs_sum": float(np.abs(finite).sum())}


def _fingerprint(result) -> dict:
    out = {}
    if result.unit is not None:
        for c in result.unit.columns:
            if pd.api.types.is_numeric_dtype(result.unit[c]):
                out[f"unit:{c}"] = _summary(result.unit[c])
    for k, v in result.network.items():
        if np.isscalar(v) and isinstance(v, (int, float, np.number, bool, np.bool_)):
            out[f"network:{k}"] = _summary([v])
    for k, v in result.arrays.items():
        out[f"array:{k}"] = _summary(v.values)
    if result.mask is not None:
        out["mask"] = _summary(result.mask.astype(float))
    return out


@pytest.fixture(scope="module")
def outputs():
    reg.load_builtin_families()
    names = sorted(reg.REGISTRY)
    results = compute_families(_piece(), names)
    return {n: {"version": reg.REGISTRY[n].version, "fingerprint": _fingerprint(results[n])}
            for n in names}


def _close(a: dict, b: dict) -> bool:
    if a["n"] != b["n"] or a["n_finite"] != b["n_finite"]:
        return False
    return all(np.isclose(a[k], b[k], rtol=RTOL, atol=ATOL) for k in ("sum", "abs_sum"))


def test_family_outputs_match_their_version(outputs):
    if UPDATE:
        PINNED.write_text(json.dumps(outputs, indent=1, sort_keys=True) + "\n")
        pytest.skip(f"wrote {PINNED.name}")
    pinned = json.loads(PINNED.read_text())
    problems = []
    for name in sorted(set(pinned) | set(outputs)):
        if name not in outputs or name not in pinned:
            problems.append(f"{name}: family added or removed; regenerate the pinned file")
            continue
        now, then = outputs[name], pinned[name]
        if now["version"] != then["version"]:
            problems.append(f"{name}: version {then['version']} -> {now['version']}; "
                            "regenerate the pinned file")
            continue
        fa, fb = now["fingerprint"], then["fingerprint"]
        changed = sorted(set(fa) ^ set(fb)) + sorted(k for k in set(fa) & set(fb)
                                                      if not _close(fa[k], fb[k]))
        if changed:
            problems.append(f"{name} (version {now['version']}): output changed without a "
                            f"version bump: {', '.join(changed[:8])}"
                            + (" ..." if len(changed) > 8 else ""))
    assert not problems, ("\n".join(problems) + "\nBump the family's version in @register, then "
                          "run with DEEPHYS_UPDATE_FINGERPRINTS=1.")


def test_the_piece_exercises_every_family(outputs):
    """Guards the guard: a family that computes nothing on the piece would pin nothing."""
    empty = [n for n, o in outputs.items()
             if not any(s["n_finite"] for s in o["fingerprint"].values())]
    assert not empty, f"no finite output on the synthetic piece: {empty}"
