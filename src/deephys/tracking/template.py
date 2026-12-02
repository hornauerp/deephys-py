"""Template matching of units between two sessions.

On the half-recording templates of two sessions (their mean):

1. Units with fewer than ``min_spikes_per_half`` spikes in either half are left out, and so are
   units whose soma (largest peak-to-peak electrode) is not on the electrodes both sessions
   recorded.
2. Candidates: units of the two sessions with somata at most ``max_soma_distance_um`` apart.
3. Score: cosine similarity of the two templates on the shared electrodes within
   ``radius_um`` of the first unit's soma, in a window around the spike time, at the best lag
   within ``max_lag`` samples (:func:`deephys.tracking.match.template_score`).
4. Null: the same score between different units of one session with nearby somata (both
   sessions pooled): how alike two neighbouring neurons look. The threshold is the larger of
   ``min_score`` and the ``null_quantile`` of that distribution, so it adapts to the layout
   and the culture without labels.
5. One-to-one assignment (Hungarian) among candidates above the threshold whose soma
   amplitudes differ at most ``max_log2_amplitude_ratio`` (log2).

Across the sessions of a group, accepted pairs are joined into tracks in order of decreasing
score; two tracks are joined only if they share no session, so a track never holds two units
of one session.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from .halves import usable
from .match import MatchParams, _soma_columns, _trough, template_score

TEMPLATE_VERSION = "1"


def template_params(overrides: dict[str, Any] | None = None) -> MatchParams:
    """``MatchParams`` (the defaults) with ``overrides``."""
    return MatchParams(**(overrides or {}))


def _session(s: dict[str, Any], min_spikes: int):
    ok = usable(s, min_spikes)
    t = np.asarray(s["templates"])[ok].mean(axis=3).astype(np.float64)  # units, samples, channels
    return t, np.asarray(s["unit_ids"])[ok].astype(np.int64), int(ok.sum())


def match_pair(a: dict[str, Any], b: dict[str, Any], params: MatchParams | None = None,
               min_spikes_per_half: int = 20, density_radius_um: float = 150.0,
               min_shared_electrodes: float = 0.0, density_action: str = "refuse") -> dict[str, Any]:
    """Template matches between sessions ``a`` and ``b`` (dicts of
    :func:`deephys.tracking.halves.load_halves`).

    Density guard: a pair whose compared units have a median of fewer than
    ``min_shared_electrodes`` common electrodes within ``density_radius_um`` of their soma is
    refused (``density_action="refuse"``) or marked: matching on sparse layouts is not
    validated.

    Returns ``status`` ("done" or "skipped"), ``reason``, ``info`` (counts, threshold, null
    quantiles), ``candidates`` (one row per candidate pair: ``unit_id_1``, ``unit_id_2``,
    ``template_score``, ``log2_amplitude_ratio``, ``soma_distance_um``, ``template_match``) and
    ``compared`` (the unit ids of each session that were compared).
    """
    p = params or MatchParams()
    info: dict[str, Any] = {"units": [int(np.asarray(s["unit_ids"]).size) for s in (a, b)],
                            "n_electrodes": [int(np.asarray(s["electrode_ids"]).size) for s in (a, b)]}
    out = {"status": "skipped", "reason": None, "info": info, "compared": ([], []),
           "candidates": pd.DataFrame(columns=["unit_id_1", "unit_id_2", "template_score",
                                               "log2_amplitude_ratio", "soma_distance_um",
                                               "template_match"])}
    fs = float(a["fs"])
    if not np.isclose(fs, float(b["fs"])):
        out["reason"] = "different sampling rates"
        return out
    common, ca, cb = np.intersect1d(a["electrode_ids"], b["electrode_ids"], return_indices=True)
    info["n_common_electrodes"] = int(common.size)
    if common.size == 0:
        out["reason"] = "no common electrodes"
        return out
    xy = np.asarray(a["xy_um"], float)[ca]
    if not np.allclose(xy, np.asarray(b["xy_um"], float)[cb]):
        raise ValueError("electrode positions of the two sessions differ")
    sessions = []
    for s, cols in ((a, ca), (b, cb)):
        t, ids, n_ok = _session(s, min_spikes_per_half)
        soma_full = _soma_columns(t) if len(t) else np.zeros(0, int)
        pos = {int(c): k for k, c in enumerate(cols)}
        on = np.array([int(c) in pos for c in soma_full], dtype=bool)
        t = t[on][:, :, cols]
        soma = np.array([pos[int(c)] for c in soma_full[on]], dtype=int)
        sessions.append({"t": t, "ids": ids[on], "soma": soma, "nbefore": int(s["nbefore"]),
                         "n_ok": n_ok})
    info["units_enough_spikes"] = [s["n_ok"] for s in sessions]
    info["units_on_common"] = [int(len(s["ids"])) for s in sessions]
    if min(info["units_on_common"]) < 1:
        out["reason"] = "no units on the common electrodes"
        return out
    site_d = np.linalg.norm(xy[:, None] - xy[None], axis=2)
    within = (site_d <= density_radius_um + 1e-6).sum(axis=1)
    density = float(np.median(within[np.concatenate([s["soma"] for s in sessions])]))
    info["median_shared_electrodes"] = density
    info["low_density"] = bool(density < min_shared_electrodes)
    if info["low_density"] and density_action == "refuse":
        out["reason"] = (f"median {density:g} shared electrodes within {density_radius_um:g} um "
                         f"of the unit somata (< {min_shared_electrodes:g})")
        return out
    out["compared"] = (sessions[0]["ids"].tolist(), sessions[1]["ids"].tolist())

    n_pre = int(round(p.window_ms[0] * fs / 1000))
    n_post = int(round(p.window_ms[1] * fs / 1000))
    near = [[np.flatnonzero(np.linalg.norm(xy - xy[c], axis=1) <= p.radius_um) for c in s["soma"]]
            for s in sessions]

    def score(s1, i, s2, j, cols):
        return template_score(sessions[s1]["t"][i], sessions[s1]["nbefore"], sessions[s2]["t"][j],
                              sessions[s2]["nbefore"], cols, n_pre, n_post, p.max_lag)

    # null: different units of one session with nearby somata
    null = []
    for k, s in enumerate(sessions):
        d = np.linalg.norm(xy[s["soma"]][:, None] - xy[s["soma"]][None], axis=2)
        for i, j in zip(*np.nonzero(np.triu(d <= p.max_soma_distance_um, 1))):
            v = score(k, i, k, j, np.intersect1d(near[k][i], near[k][j]))
            if np.isfinite(v):
                null.append(v)
    null = np.asarray(null)
    threshold = max(p.min_score, float(np.quantile(null, p.null_quantile)) if null.size else -np.inf)
    info.update(threshold=threshold, n_null_pairs=int(null.size),
                null_quantiles={str(q): float(np.quantile(null, q)) for q in (0.5, 0.95, 0.99)}
                if null.size else {})

    A, B = sessions
    dist = np.linalg.norm(xy[A["soma"]][:, None] - xy[B["soma"]][None], axis=2)
    rows = []
    for i, j in zip(*np.nonzero(dist <= p.max_soma_distance_um)):
        v = score(0, i, 1, j, near[0][i])
        a_amp = _trough(A["t"][i], A["soma"][i])
        b_amp = _trough(B["t"][j], A["soma"][i])
        ratio = float(np.log2(b_amp / a_amp)) if a_amp > 0 and b_amp > 0 else np.nan
        rows.append((i, j, v, ratio, float(dist[i, j])))
    cand = pd.DataFrame(rows, columns=["i", "j", "template_score", "log2_amplitude_ratio",
                                       "soma_distance_um"])
    cand["template_match"] = False
    ok = (cand["template_score"].fillna(-np.inf) >= threshold) & \
        (cand["log2_amplitude_ratio"].abs().fillna(np.inf) <= p.max_log2_amplitude_ratio)
    if ok.any():
        from scipy.optimize import linear_sum_assignment

        acc = cand[ok]
        cost = np.full((len(A["ids"]), len(B["ids"])), 1e6)
        cost[acc.i, acc.j] = -acc.template_score.to_numpy()
        r, c = linear_sum_assignment(cost)
        chosen = {(int(x), int(y)) for x, y in zip(r, c) if cost[x, y] < 1e6}
        cand["template_match"] = [(int(x), int(y)) in chosen for x, y in zip(cand.i, cand.j)]
    cand.insert(0, "unit_id_1", A["ids"][cand.i.to_numpy(dtype=int)] if len(cand) else [])
    cand.insert(1, "unit_id_2", B["ids"][cand.j.to_numpy(dtype=int)] if len(cand) else [])
    out["candidates"] = cand.drop(columns=["i", "j"]).reset_index(drop=True)
    m = out["candidates"]["template_match"].to_numpy(dtype=bool)
    info["matches"] = int(m.sum())
    info["matched_fraction"] = [float(m.sum() / max(len(A["ids"]), 1)),
                                float(m.sum() / max(len(B["ids"]), 1))]
    out["status"] = "done"
    return out


def assign_ids(keys: list[tuple[str, int]], matches: list[tuple[str, int, str, int, float]]
               ) -> dict[tuple[str, int], int]:
    """Track ids from pairwise matches ``(session_1, unit_1, session_2, unit_2, score)``.

    Matches are taken in order of decreasing score; the tracks of the two units are joined
    when they have no session in common. ``keys``: every (session, unit) to give an id.
    """
    parent = {k: k for k in keys}
    sessions = {k: {k[0]} for k in keys}

    def find(k):
        while parent[k] != k:
            parent[k] = parent[parent[k]]
            k = parent[k]
        return k

    for s1, u1, s2, u2, _ in sorted(matches, key=lambda m: -m[4]):
        a, b = find((s1, int(u1))), find((s2, int(u2)))
        if a == b or sessions[a] & sessions[b]:
            continue
        parent[b] = a
        sessions[a] |= sessions.pop(b)
    roots: dict[tuple[str, int], int] = {}
    return {k: roots.setdefault(find(k), len(roots)) for k in keys}
