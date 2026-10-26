"""Unit graphs for the cell-type pipeline.

``knn_graph`` is the exact (deterministic) UMAP-style fuzzy simplicial set; ``wnn_graph`` is the
experimental weighted-nearest-neighbour graph of two feature modalities.
"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sp

_EPS = np.finfo(float).eps


def exact_knn(X: np.ndarray, Y: np.ndarray, k: int, *, chunk: int = 1024) -> tuple[np.ndarray, np.ndarray]:
    """Exact Euclidean ``k`` nearest rows of ``X`` for every row of ``Y``.

    Returns ``(idx, dist)`` sorted by distance, ties by index. Candidates come from a matrix
    product and the final distances are recomputed directly, so duplicates give exact zeros.
    """
    X = np.ascontiguousarray(X, dtype=float)
    Y = np.ascontiguousarray(Y, dtype=float)
    n = X.shape[0]
    k = min(k, n)
    margin = min(n, k + 8)
    xx = np.einsum("ij,ij->i", X, X)
    idx_out = np.empty((Y.shape[0], k), dtype=np.int64)
    d_out = np.empty((Y.shape[0], k))
    for s in range(0, Y.shape[0], chunk):
        yb = Y[s : s + chunk]
        d2 = xx[None, :] - 2.0 * (yb @ X.T)
        d2 += np.einsum("ij,ij->i", yb, yb)[:, None]
        if margin < n:
            cand = np.argpartition(d2, margin - 1, axis=1)[:, :margin]
        else:
            cand = np.broadcast_to(np.arange(n), (yb.shape[0], n)).copy()
        diff = X[cand] - yb[:, None, :]
        dist = np.sqrt(np.einsum("ijk,ijk->ij", diff, diff))
        order = np.lexsort((cand, dist), axis=1)[:, :k]
        idx_out[s : s + chunk] = np.take_along_axis(cand, order, axis=1)
        d_out[s : s + chunk] = np.take_along_axis(dist, order, axis=1)
    return idx_out, d_out


def _fuzzy_union(rows: np.ndarray, cols: np.ndarray, vals: np.ndarray, n: int) -> sp.csr_matrix:
    A = sp.coo_matrix((vals, (rows, cols)), shape=(n, n)).tocsr()
    A.eliminate_zeros()
    W = A + A.T - A.multiply(A.T)
    W = sp.csr_matrix(W)
    W.setdiag(0)
    W.eliminate_zeros()
    W.sort_indices()
    return W


def knn_graph(X: np.ndarray, k: int) -> sp.csr_matrix:
    """Exact fuzzy kNN graph of the rows of ``X`` (``buildKNNGraph``).

    rho_i is the distance to the nearest neighbour at non-zero distance, sigma_i solves
    ``sum_j exp(-max(0, d_ij - rho_i) / sigma_i) = log2(k)`` by 64 bisection steps, and the
    directed affinities ``A`` are joined as ``A + A' - A .* A'``. Returns a symmetric sparse
    matrix with zero diagonal.
    """
    X = np.asarray(X, dtype=float)
    N = X.shape[0]
    k = min(int(k), N - 1)
    if k < 1:
        return sp.csr_matrix((N, N))
    idx, d = exact_knn(X, X, k + 1)
    # Drop each unit's own entry; without a self match drop the farthest neighbour instead.
    is_self = idx == np.arange(N)[:, None]
    no_self = ~is_self.any(axis=1)
    is_self[no_self, -1] = True
    first_self = np.argmax(is_self, axis=1)
    keep = np.ones_like(is_self)
    keep[np.arange(N), first_self] = False
    idx = idx[keep].reshape(N, k)
    d = d[keep].reshape(N, k)

    dpos = np.where(d <= 0, np.inf, d)
    rho = dpos.min(axis=1)
    rho[np.isinf(rho)] = 0.0

    target = np.log2(k)
    lo = np.zeros(N)
    hi = np.full(N, np.inf)
    sigma = np.ones(N)
    dr = np.maximum(d - rho[:, None], 0.0)
    with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
        for _ in range(64):
            psum = np.exp(-dr / sigma[:, None]).sum(axis=1)
            too_big = psum > target
            hi[too_big] = sigma[too_big]
            lo[~too_big] = sigma[~too_big]
            fin = np.isfinite(hi)
            sigma[fin] = (lo[fin] + hi[fin]) / 2
            sigma[~fin] = sigma[~fin] * 2
        sigma = np.maximum(sigma, 1e-3 * d.mean(axis=1))
        sigma[sigma <= 0] = _EPS
        a = np.exp(-dr / sigma[:, None])
    rows = np.repeat(np.arange(N), k)
    return _fuzzy_union(rows, idx.ravel(), a.ravel(), N)


def _embed_modality(Xm: np.ndarray, n_pc: int = 30) -> np.ndarray:
    Xm = np.where(np.isfinite(Xm), Xm, 0.0)
    Xm = Xm - Xm.mean(axis=0)
    n_pc = min(n_pc, Xm.shape[1], Xm.shape[0] - 1)
    U, S, _ = np.linalg.svd(Xm, full_matrices=False)
    E = U[:, :n_pc] * S[:n_pc]
    return E / np.maximum(np.linalg.norm(E, axis=1), 1e-12)[:, None]


def wnn_graph(
    X: np.ndarray, is_acg: np.ndarray, k: int, k_modality: int = 20
) -> tuple[sp.csr_matrix, dict]:
    """Weighted-nearest-neighbour graph of the ACG and waveform columns (``buildWNNGraph``).

    Each modality is reduced to up to 30 L2-normalised principal components; every unit gets
    its own modality weights from how well its neighbours in each modality predict its
    features compared with its neighbours in the other. Experimental. Returns ``(W, info)``
    with ``info["weights"]`` (N x 2, [ACG, waveform]).
    """
    X = np.asarray(X, dtype=float)
    is_acg = np.asarray(is_acg, dtype=bool)
    N = X.shape[0]
    k = min(int(k), N - 1)
    k_modality = min(int(k_modality), N - 1)
    mods = [_embed_modality(X[:, is_acg]), _embed_modality(X[:, ~is_acg])]

    nn, d1, sig = [], [], []
    for m in mods:
        idx, d = exact_knn(m, m, max(k, k_modality) + 1)
        idx, d = idx[:, 1:], d[:, 1:]
        nn.append(idx)
        d1.append(d[:, 0])
        sig.append(np.maximum(d[:, k_modality - 1] - d[:, 0], 1e-12))

    def kern(dist, m, i):
        return np.exp(-np.maximum(dist - d1[m][i], 0.0) / sig[m][i])

    all_i = np.arange(N)
    ratio = np.zeros((N, 2))
    for m in range(2):
        other = 1 - m
        within = np.empty_like(mods[m])
        cross = np.empty_like(mods[m])
        for s in range(0, N, 2048):
            sl = slice(s, s + 2048)
            within[sl] = mods[m][nn[m][sl, :k_modality]].mean(axis=1)
            cross[sl] = mods[m][nn[other][sl, :k_modality]].mean(axis=1)
        th_w = kern(np.linalg.norm(mods[m] - within, axis=1), m, all_i)
        th_c = kern(np.linalg.norm(mods[m] - cross, axis=1), m, all_i)
        ratio[:, m] = th_w / (th_c + 1e-4)
    weights = ratio / np.maximum(ratio.sum(axis=1, keepdims=True), 1e-12)

    rows, cols, vals = [], [], []
    for i in range(N):
        cand = np.unique(np.concatenate([nn[0][i, :k], nn[1][i, :k]]))
        s = np.zeros(cand.size)
        for m in range(2):
            dist = np.linalg.norm(mods[m][cand] - mods[m][i], axis=1)
            s += weights[i, m] * kern(dist, m, i)
        top = np.argsort(-s, kind="stable")[:k]
        rows.append(np.full(top.size, i))
        cols.append(cand[top])
        vals.append(s[top])
    W = _fuzzy_union(np.concatenate(rows), np.concatenate(cols), np.concatenate(vals), N)
    return W, {"weights": weights, "modalities": ("ACG", "Waveform")}
