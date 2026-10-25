"""Graph feature family (MATLAB ``computeGraphFeatures``).

Features are computed per connectivity algorithm (CCG, STTC, DDC) from the connectivity
matrices that the ``ccg``, ``sttc`` and ``ddc`` families store in
``extra["connectivity"]`` under MATLAB's field names. Binary features come from ``bd``
(directed) or else ``bu`` (undirected), weighted ones (``_w`` suffix) from ``wd_sig``, or
``wd`` masked by ``bd``, or ``wu`` masked by ``bu``.

Louvain modularity (best of 20 runs) and small-worldness (random rewiring) are stochastic:
they use ``make_rng(ctx.seed, "graph", algorithm)`` and agree with MATLAB in distribution,
not draw by draw. All other features are deterministic and match MATLAB.
"""

from __future__ import annotations

import warnings
from typing import Any

import numpy as np
import pandas as pd
from pydantic import field_validator

from ..graph import bct
from ..pipeline.rng import make_rng
from .registry import FamilyParams, FamilyResult, FeatureContext, register

_ALGORITHMS = (("ccg", "CCG"), ("sttc", "STTC"), ("ddc", "DDC"))
_N_LOUVAIN = 20
_N_RICH_CLUB = 5

BINARY_NETWORK = (["Density", "Assortativity"] + [f"RichClub{k}" for k in range(1, _N_RICH_CLUB + 1)]
                  + ["GlobalEfficiency", "Modularity", "SmallWorldness"])
BINARY_UNIT = ["ClusteringCoefficient", "LocalEfficiency", "EigenCentrality", "Betweenness"]
WEIGHTED_NETWORK = ["MeanStrength", "Assortativity", "GlobalEfficiency", "Modularity"]
WEIGHTED_UNIT = ["Strength", "ClusteringCoefficient", "LocalEfficiency", "EigenCentrality",
                 "Betweenness"]


class GraphParams(FamilyParams):
    small_worldness_iterations: int = 100
    types: tuple[str, ...] = ("binary",)

    @field_validator("types", mode="before")
    @classmethod
    def _types(cls, v):
        v = (v,) if isinstance(v, str) else tuple(v)
        v = tuple(str(t).lower() for t in v)
        bad = set(v) - {"binary", "weighted"}
        if bad:
            raise ValueError(f"unknown graph types {sorted(bad)}; use 'binary' and/or 'weighted'")
        return v


def _has_disjoint_edge_pair(C: np.ndarray) -> bool:
    """True if two links share no end node (needed by the rewiring randomisers)."""
    i, j = np.nonzero(np.triu((C != 0) | (C.T != 0), 1))
    for e in range(i.size):
        if np.any((i != i[e]) & (i != j[e]) & (j != i[e]) & (j != j[e])):
            return True
    return False


def _rich_club_levels(fn, C, max_degree) -> np.ndarray:
    rc = np.full(_N_RICH_CLUB, np.nan)
    k = int(min(_N_RICH_CLUB, max_degree))
    if k >= 1:
        v = fn(C, k)[0]
        rc[: v.size] = v
    return rc


def _best_modularity(W, rng) -> float:
    q = np.full(_N_LOUVAIN, np.nan)
    for r in range(_N_LOUVAIN):
        try:
            q[r] = bct.community_louvain(W, rng=rng)[1]
        except Exception as e:  # noqa: BLE001 - a failed replicate counts as missing
            warnings.warn(f"community_louvain failed on replicate {r + 1}: {e}")
    return float(np.nanmax(q)) if not np.all(np.isnan(q)) else float("nan")


def _small_worldness(con, clustering, density, directed, n_rand, rng) -> float:
    n = con.shape[0]
    if not (density > 0 and density >= 0.05 and n >= 4 and _has_disjoint_edge_pair(con)):
        return float("nan")
    c_real = np.mean(clustering)
    l_real = bct.charpath(bct.distance_bin(con), 0, 0)[0]
    c_rand = np.zeros(n_rand)
    l_rand = np.zeros(n_rand)
    for ir in range(n_rand):
        if directed:
            r = bct.randmio_dir((con != 0).astype(float), 5, rng)[0]
            c_rand[ir] = np.mean(bct.clustering_coef_bd(r))
        else:
            r = bct.randmio_und((con != 0).astype(float), 5, rng)[0]
            c_rand[ir] = np.mean(bct.clustering_coef_bu(r))
        l_rand[ir] = bct.charpath(bct.distance_bin(r), 0, 0)[0]
    c_m, l_m = c_rand.mean(), l_rand.mean()
    if c_m > 0 and l_m > 0:
        with np.errstate(all="ignore"):
            return float((c_real / c_m) / (l_real / l_m))
    return float("nan")


def _inf_to_nan(x):
    x = np.asarray(x, dtype=float)
    return np.where(np.isinf(x), np.nan, x)


def binary_graph_features(c: dict, n_rand: int, rng) -> tuple[dict, dict] | None:
    """(network, unit) features of one algorithm's binary graph, or None without ``bd``/``bu``."""
    if c.get("bd") is not None:
        raw = c["signed"] if c.get("signed") is not None else c["bd"]
        directed = True
    elif c.get("bu") is not None:
        raw, directed = c["bu"], False
    else:
        return None
    con = (np.asarray(raw) != 0).astype(float)  # CCG codes inhibitory links as -1
    if directed:
        density = bct.density_dir(con)[0]
        clustering = bct.clustering_coef_bd(con)
        assort = bct.assortativity_bin(con, 1)
        rich = _rich_club_levels(bct.rich_club_bd, con, con.sum(axis=0).max())
        eig = bct.eigenvector_centrality_dir(con)
    else:
        density = bct.density_und(con)[0]
        clustering = bct.clustering_coef_bu(con)
        assort = bct.assortativity_bin(con, 0)
        rich = _rich_club_levels(bct.rich_club_bu, con, con.sum(axis=0).max())
        eig = bct.eigenvector_centrality_und(con)
    glob = bct.efficiency_bin(con)
    loc = bct.efficiency_bin(con, 1)
    q = _best_modularity(con, rng)
    sw = _small_worldness(con, clustering, density, directed, n_rand, rng)
    net = np.concatenate([[density, assort], rich, [glob, q, sw]])
    unit = np.column_stack([clustering, loc, eig, bct.betweenness_bin(con)])
    return (dict(zip(BINARY_NETWORK, _inf_to_nan(net))),
            dict(zip(BINARY_UNIT, _inf_to_nan(unit).T)))


def _weighted_matrix(c: dict) -> tuple[np.ndarray, bool] | None:
    if c.get("wd_sig") is not None:
        return np.abs(np.asarray(c["wd_sig"], dtype=float)), True
    if c.get("wd") is not None and c.get("bd") is not None:
        return np.abs(np.asarray(c["wd"], dtype=float)) * (np.asarray(c["bd"]) != 0), True
    if c.get("wu") is not None and c.get("bu") is not None:
        return np.maximum(np.asarray(c["wu"], dtype=float), 0) * (np.asarray(c["bu"]) != 0), False
    return None


def weighted_graph_features(c: dict, rng) -> tuple[dict, dict] | None:
    """(network, unit) features of the weighted graph of significant links, or None."""
    found = _weighted_matrix(c)
    if found is None:
        return None
    W, directed = found
    W = W.copy()
    n = W.shape[0]
    W[~np.isfinite(W)] = 0
    W[np.arange(n), np.arange(n)] = 0
    if not W.any():
        return ({k: float("nan") for k in WEIGHTED_NETWORK},
                {k: np.full(n, np.nan) for k in WEIGHTED_UNIT})
    W = W / W.max()
    if directed:
        strength = bct.strengths_dir(W)[2]
        clustering = bct.clustering_coef_wd(W)
        assort = bct.assortativity_wei(W, 1)
        eig = bct.eigenvector_centrality_dir(W)
    else:
        strength = bct.strengths_und(W)
        clustering = bct.clustering_coef_wu(W)
        assort = bct.assortativity_wei(W, 0)
        eig = bct.eigenvector_centrality_und(W)
    glob = bct.efficiency_wei(W)
    try:
        loc = bct.efficiency_wei(W, 2)
    except Exception:  # noqa: BLE001 - MATLAB leaves the column missing
        loc = np.full(n, np.nan)
    betw = bct.betweenness_wei(bct.weight_conversion(W, "lengths"))
    q = _best_modularity(W, rng)
    net = np.array([strength.mean(), assort, glob, q])
    unit = np.column_stack([strength, clustering, loc, eig, betw])
    return (dict(zip(WEIGHTED_NETWORK, _inf_to_nan(net))),
            dict(zip(WEIGHTED_UNIT, _inf_to_nan(unit).T)))


def graph_feature_names(types=("binary",), algorithms=("CCG", "STTC", "DDC")):
    """Network and unit feature names for the given algorithms (weighted ones first)."""
    net, unit = [], []
    for a in algorithms:
        if "weighted" in types:
            net += [f"{f}_{a}_w" for f in WEIGHTED_NETWORK]
            unit += [f"{f}_{a}_w" for f in WEIGHTED_UNIT]
        if "binary" in types:
            net += [f"{f}_{a}" for f in BINARY_NETWORK]
            unit += [f"{f}_{a}" for f in BINARY_UNIT]
    return net, unit


@register("graph", "1", GraphParams, level=["unit", "network"], depends_on=["ccg", "sttc"])
def graph(ctx: FeatureContext, p: GraphParams) -> FamilyResult:
    """Graph-theoretic features of the CCG, STTC and DDC connectivity graphs."""
    n = len(ctx.unit_ids)
    network: dict[str, float] = {}
    unit: dict[str, Any] = {}
    skipped: dict[str, str] = {}
    for key, alg in _ALGORITHMS:
        res = ctx.results.get(key)
        c = None if res is None else res.extra.get("connectivity")
        if not c:
            skipped[alg] = "no connectivity"
            if res is not None:  # family ran but produced no matrices: features are missing
                types = tuple(t for t in p.types if not (alg == "CCG" and t == "weighted"))
                nets, units = graph_feature_names(types, (alg,))
                network.update({k: float("nan") for k in nets})
                unit.update({k: np.full(n, np.nan) for k in units})
            continue
        mats = [c[k] for k in ("bd", "bu", "wd", "wd_sig", "wu", "signed") if c.get(k) is not None]
        if any(np.shape(m) != (n, n) for m in mats):
            raise ValueError(f"{alg} connectivity does not match the {n} units of the piece")
        rng = make_rng(ctx.seed, "graph", alg)
        outs = []
        if "weighted" in p.types:
            outs.append((weighted_graph_features(c, rng), "_w"))
        if "binary" in p.types:
            outs.append((binary_graph_features(c, p.small_worldness_iterations, rng), ""))
        for out, suffix in outs:
            if out is None:
                continue
            network.update({f"{k}_{alg}{suffix}": float(v) for k, v in out[0].items()})
            unit.update({f"{k}_{alg}{suffix}": v for k, v in out[1].items()})
    table = pd.DataFrame(unit, index=pd.Index(np.asarray(ctx.unit_ids, dtype=np.int64),
                                              name="unit_id"), dtype=float)
    return FamilyResult(unit=table, network=network, extra={"skipped": skipped})
