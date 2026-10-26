"""Label propagation on the unit graph and the graph classification of units."""

from __future__ import annotations

import warnings
from dataclasses import dataclass

import numpy as np
import scipy.sparse as sp


def propagate_labels(
    G: sp.spmatrix, seed_idx, seed_y, max_iter: int = 100, tol: float = 1e-4
) -> tuple[np.ndarray, np.ndarray, bool, int]:
    """Propagation with clamped seeds (``CellTypeClassifier.propagateLabels``).

    ``seed_idx`` are 0-based seed nodes, ``seed_y`` their classes (1 = excitatory, anything
    else = inhibitory). Returns ``(F, unreached, converged, n_iter)``; ``F`` (N x 2) is
    [P(exc), P(inh)] after seed-count normalisation, ``unreached`` marks nodes without a graph
    path to a seed.
    """
    G = sp.csr_matrix(G, dtype=float)
    n = G.shape[0]
    row_sums = np.asarray(G.sum(axis=1)).ravel()
    row_sums[row_sums == 0] = 1
    W = sp.diags(1.0 / row_sums) @ G
    seed_idx = np.asarray(seed_idx).ravel().astype(np.int64)
    y = np.asarray(seed_y).ravel()
    clamp = np.column_stack([(y == 1).astype(float), (y != 1).astype(float)])
    F = np.full((n, 2), 0.5)
    F[seed_idx] = clamp
    converged = False
    n_iter = 0
    for n_iter in range(1, int(max_iter) + 1):
        F_new = W @ F
        s = F_new.sum(axis=1)
        s[s == 0] = 1
        F_new = F_new / s[:, None]
        F_new[seed_idx] = clamp
        done = np.max(np.abs(F_new - F)) < tol
        F = F_new
        if done:
            converged = True
            break
    unreached = np.all(np.abs(F - 0.5) < 1e-12, axis=1) | np.all(F == 0, axis=1)
    unreached[seed_idx] = False
    n_seed = clamp.sum(axis=0)
    if np.all(n_seed > 0) and n_seed[0] != n_seed[1]:
        F = F / n_seed
        s = F.sum(axis=1)
        s[s == 0] = 1
        F = F / s[:, None]
    return F, unreached, converged, n_iter


@dataclass
class GraphClassification:
    labels: np.ndarray        # 1 excitatory, 2 inhibitory, NaN unlabelled
    p_inhibitory: np.ndarray  # NaN for unreached units
    confidence: np.ndarray    # 1 for seeds, probability of the called class, NaN if unreached
    connectivity: np.ndarray  # direct seed neighbours in the graph
    unreached: np.ndarray
    converged: bool
    n_iter: int
    F: np.ndarray


def classify_graph(
    G: sp.spmatrix,
    seed_idx,
    seed_y,
    *,
    max_iter: int = 100,
    tol: float = 1e-4,
    confidence_threshold: float | None = None,
) -> GraphClassification:
    """Graph path of ``classifyUnits``: propagate, call the larger class, keep seeds clamped.

    Ties go to excitatory. Unreached units get NaN label and confidence. With
    ``confidence_threshold`` non-seed units below it are set to NaN.
    """
    G = sp.csr_matrix(G, dtype=float)
    n = G.shape[0]
    seed_idx = np.asarray(seed_idx).ravel().astype(np.int64)
    seed_y = np.asarray(seed_y).ravel()
    is_seed = np.zeros(n, bool)
    is_seed[seed_idx] = True
    conn = np.asarray((G[:, seed_idx] > 0).sum(axis=1)).ravel().astype(float)
    if (~is_seed).any() and np.sum(conn[~is_seed] < 3) > 0.1 * (~is_seed).sum():
        warnings.warn(
            "More than 10% of test units have fewer than 3 training neighbours in the graph; "
            "their confidence may reflect sparse connectivity.", RuntimeWarning,
        )
    F, unreached, converged, n_iter = propagate_labels(G, seed_idx, seed_y, max_iter, tol)
    if unreached[~is_seed].any():
        warnings.warn(
            f"{int(unreached[~is_seed].sum())} units have no graph path to a training unit "
            "and are left unlabelled.", RuntimeWarning,
        )
    labels = np.where(F[:, 0] >= F[:, 1], 1.0, 2.0)
    conf = np.maximum(F[:, 0], F[:, 1])
    labels[unreached] = np.nan
    conf[unreached] = np.nan
    labels[seed_idx] = np.where(seed_y == 1, 1.0, 2.0)
    conf[seed_idx] = 1.0
    if confidence_threshold is not None:
        low = (conf < confidence_threshold) & ~is_seed
        labels[low] = np.nan
    p_inh = F[:, 1].copy()
    p_inh[unreached] = np.nan
    return GraphClassification(labels, p_inh, conf, conn, unreached, converged, n_iter, F)
