"""Which network unit is which axon scan unit.

Both recordings see the same neurons, but on different electrodes and at different times,
so spike times cannot be compared. Units are matched by their templates instead:

1. Candidates: a network unit and a scan unit whose somata (largest peak-to-peak electrode)
   are at most ``max_soma_distance_um`` apart.
2. Score: cosine similarity of the two templates on the network electrodes within
   ``radius_um`` of the network soma that the scan recorded for that unit, at the best lag
   within ``max_lag`` samples. Samples are compared in a common window around the alignment
   sample of each template.
3. Null: the same score between *different* network units with nearby somata, which shows
   how similar two neighbouring neurons look. The acceptance threshold is the larger of
   ``min_score`` and the ``null_quantile`` of that distribution.
4. One-to-one assignment (Hungarian) among accepted candidates with a soma amplitude ratio
   within ``max_log2_amplitude_ratio``. A further scan unit above threshold for an already
   matched network unit is marked as a split of it.

Match classes per network unit: ``template`` (matched), ``ambiguous`` (a second scan unit
scores within ``ambiguity_margin`` of the match), ``unmatched`` (soma near the scan's fixed
electrodes, but no accepted scan unit) and ``off_fixed`` (soma farther than
``max_soma_distance_um`` from every fixed electrode: the scan cannot have sorted it).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

PITCH_UM = 17.5
N_COLS = 220


def electrode_xy(electrodes) -> np.ndarray:
    e = np.asarray(electrodes, np.int64)
    return np.column_stack([(e % N_COLS) * PITCH_UM, (e // N_COLS) * PITCH_UM])


@dataclass(frozen=True)
class MatchParams:
    max_soma_distance_um: float = 35.0
    radius_um: float = 100.0
    max_lag: int = 2
    window_ms: tuple[float, float] = (0.5, 1.0)  # before / after the alignment sample
    min_score: float = 0.6
    null_quantile: float = 0.95
    max_log2_amplitude_ratio: float = 1.0
    ambiguity_margin: float = 0.05


def _window(T: np.ndarray, nbefore: int, n_pre: int, n_post: int, lag: int = 0) -> np.ndarray:
    """Samples nbefore + lag - n_pre .. nbefore + lag + n_post (zero-padded at the edges)."""
    out = np.zeros((n_pre + n_post + 1,) + T.shape[1:], np.float64)
    start = nbefore + lag - n_pre
    for i in range(out.shape[0]):
        j = start + i
        if 0 <= j < T.shape[0]:
            out[i] = T[j]
    return out


def _cosine(a: np.ndarray, b: np.ndarray) -> float:
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    return float(a.ravel() @ b.ravel() / (na * nb)) if na > 0 and nb > 0 else np.nan


def template_score(net: np.ndarray, net_nbefore: int, scan: np.ndarray, scan_nbefore: int,
                   channels: np.ndarray, n_pre: int, n_post: int, max_lag: int) -> float:
    """Best cosine similarity over lags of two templates (samples, channels) on ``channels``
    (columns of both arrays; columns with NaN in ``scan`` must be excluded beforehand)."""
    if not len(channels):
        return np.nan
    a = _window(net[:, channels], net_nbefore, n_pre, n_post)
    best = np.nan
    for lag in range(-max_lag, max_lag + 1):
        b = _window(scan[:, channels], scan_nbefore, n_pre, n_post, lag)
        s = _cosine(a, b)
        if np.isfinite(s) and not s <= best:
            best = s
    return best


def _soma_columns(T: np.ndarray) -> np.ndarray:
    return np.argmax(np.nan_to_num(T).max(axis=1) - np.nan_to_num(T).min(axis=1), axis=1)


def _trough(T: np.ndarray, col: int) -> float:
    return float(-np.nanmin(T[:, col]))


def match_units(net_templates: np.ndarray, net_electrodes: np.ndarray, net_unit_ids: np.ndarray,
                net_nbefore: int, scan_units, sampling_frequency: float,
                params: MatchParams | None = None) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Match network units to the units of an axon scan.

    Parameters
    ----------
    net_templates
        (units, samples, channels) in uV on ``net_electrodes``.
    scan_units
        axon_tracking ``ScanUnits`` of the same well.

    Returns
    -------
    network, scan, info
        ``network``: one row per network unit (``network_unit``, ``match_class``,
        ``scan_unit``, ``score``, ``soma_distance_um``, ``log2_amplitude_ratio``,
        ``second_score``, ``fixed_distance_um``). ``scan``: one row per scan unit
        (``scan_unit``, ``network_unit``, ``role``: ``match``, ``split`` or ``unmatched``,
        ``score``). ``info``: threshold, null scores and counts.
    """
    p = params or MatchParams()
    if not np.isclose(sampling_frequency, scan_units.sampling_frequency):
        raise ValueError("network and scan templates need the same sampling rate")
    T = np.asarray(net_templates, np.float64)
    electrodes = np.asarray(net_electrodes, np.int64)
    ids = np.asarray(net_unit_ids)
    xy = electrode_xy(electrodes)
    n_pre = int(round(p.window_ms[0] * sampling_frequency / 1000))
    n_post = int(round(p.window_ms[1] * sampling_frequency / 1000))

    net_soma_col = _soma_columns(T)
    net_soma_xy = xy[net_soma_col]
    scan_soma_xy = electrode_xy(scan_units.soma_electrode)
    fixed_xy = electrode_xy(scan_units.fixed_electrodes)
    fixed_dist = (np.min(np.linalg.norm(net_soma_xy[:, None] - fixed_xy[None], axis=2), axis=1)
                  if len(fixed_xy) else np.full(len(T), np.inf))
    soma_dist = np.linalg.norm(net_soma_xy[:, None] - scan_soma_xy[None], axis=2)
    near = [np.flatnonzero(np.linalg.norm(xy - net_soma_xy[i], axis=1) <= p.radius_um)
            for i in range(len(T))]

    # scan footprints on the network electrodes (NaN: not recorded for that unit)
    dense = {}

    def scan_on_net(k):
        if k not in dense:
            dense[k] = scan_units.dense(scan_units.unit_ids[k], electrodes)
        return dense[k]

    n_net, n_scan = len(T), scan_units.n_units
    score = np.full((n_net, n_scan), np.nan)
    ratio = np.full((n_net, n_scan), np.nan)
    for i in range(n_net):
        for k in np.flatnonzero(soma_dist[i] <= p.max_soma_distance_um):
            S = scan_on_net(k)
            cols = near[i][np.isfinite(S[0, near[i]])]
            score[i, k] = template_score(T[i], net_nbefore, S, scan_units.nbefore, cols,
                                         n_pre, n_post, p.max_lag)
            a_net, a_scan = _trough(T[i], net_soma_col[i]), _trough(S, net_soma_col[i]) \
                if np.isfinite(S[0, net_soma_col[i]]) else np.nan
            if a_net > 0 and np.isfinite(a_scan) and a_scan > 0:
                ratio[i, k] = np.log2(a_scan / a_net)

    # null: different network units with nearby somata
    null = []
    for i in range(n_net):
        for j in range(i + 1, n_net):
            if np.linalg.norm(net_soma_xy[i] - net_soma_xy[j]) <= p.max_soma_distance_um:
                cols = np.intersect1d(near[i], near[j])
                s = template_score(T[i], net_nbefore, T[j], net_nbefore, cols, n_pre, n_post,
                                   p.max_lag)
                if np.isfinite(s):
                    null.append(s)
    null = np.asarray(null)
    threshold = max(p.min_score, float(np.quantile(null, p.null_quantile)) if len(null) else -np.inf)

    ok = np.nan_to_num(score, nan=-np.inf) >= threshold
    ok &= np.abs(np.nan_to_num(ratio, nan=np.inf)) <= p.max_log2_amplitude_ratio
    assigned = {}
    rows, cols = np.nonzero(ok)
    if len(rows):
        from scipy.optimize import linear_sum_assignment

        cost = np.where(ok, -np.nan_to_num(score, nan=0.0), 1e6)
        r, c = linear_sum_assignment(cost)
        assigned = {int(i): int(k) for i, k in zip(r, c) if ok[i, k]}

    net_rows = []
    for i in range(n_net):
        k = assigned.get(i)
        others = np.sort(np.nan_to_num(np.delete(score[i], k) if k is not None else score[i],
                                       nan=-np.inf))
        second = float(others[-1]) if len(others) and np.isfinite(others[-1]) else np.nan
        if k is not None:
            cls = "ambiguous" if np.isfinite(second) and score[i, k] - second < p.ambiguity_margin \
                and second >= threshold else "template"
        else:
            cls = "off_fixed" if fixed_dist[i] > p.max_soma_distance_um else "unmatched"
        net_rows.append({
            "network_unit": ids[i], "match_class": cls,
            "scan_unit": None if k is None else scan_units.unit_ids[k],
            "score": np.nan if k is None else score[i, k],
            "soma_distance_um": np.nan if k is None else soma_dist[i, k],
            "log2_amplitude_ratio": np.nan if k is None else ratio[i, k],
            "second_score": second, "fixed_distance_um": fixed_dist[i]})
    by_scan = {k: i for i, k in assigned.items()}
    scan_rows = []
    for k in range(n_scan):
        if k in by_scan:
            scan_rows.append({"scan_unit": scan_units.unit_ids[k], "network_unit": ids[by_scan[k]],
                              "role": "match", "score": score[by_scan[k], k]})
            continue
        cand = [i for i in np.flatnonzero(ok[:, k]) if i in assigned]
        if cand:
            i = max(cand, key=lambda i: score[i, k])
            scan_rows.append({"scan_unit": scan_units.unit_ids[k], "network_unit": ids[i],
                              "role": "split", "score": score[i, k]})
        else:
            scan_rows.append({"scan_unit": scan_units.unit_ids[k], "network_unit": None,
                              "role": "unmatched", "score": np.nan})
    network = pd.DataFrame(net_rows)
    scan = pd.DataFrame(scan_rows)
    info = {"threshold": threshold, "n_null_pairs": int(len(null)),
            "null_quantiles": {q: float(np.quantile(null, q)) for q in (0.5, 0.95, 0.99)} if len(null)
            else {}, "counts": network["match_class"].value_counts().to_dict(),
            "params": p.__dict__}
    return network, scan, info
