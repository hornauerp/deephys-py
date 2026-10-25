"""Brain Connectivity Toolbox functions used by DeePhys, ported from MATLAB.

Ported from BCT version 2019_03_03 (https://sites.google.com/site/bctnet/, Rubinov and Sporns,
NeuroImage 2010), as bundled with DeePhys; ``eigenvector_centrality_dir`` is a DeePhys
addition. Function names, argument order and return order follow the MATLAB originals. Vector
results are 1-D arrays (MATLAB row or column vectors), community labels are 0-based. Matrix
algebra is kept as in the originals, so results agree with MATLAB to rounding error.

Stochastic functions (``community_louvain``, ``randmio_dir``, ``randmio_und``) take ``rng``
(an ``np.random.Generator`` or an integer seed) instead of MATLAB's global generator; their
random streams cannot match MATLAB's.

Licensed GPL-3.0-or-later like the rest of the package; the original BCT is GPL-3 as well.
"""

from __future__ import annotations

import numpy as np
from numba import njit

# ---------------------------------------------------------------------------------------
# degree, strength, density
# ---------------------------------------------------------------------------------------


def degrees_dir(CIJ):
    """``degrees_dir`` (BCT 2019_03_03): in-, out- and total degree of a directed graph."""
    CIJ = (np.asarray(CIJ) != 0).astype(float)
    id_ = CIJ.sum(axis=0)
    od = CIJ.sum(axis=1)
    return id_, od, id_ + od


def degrees_und(CIJ):
    """``degrees_und`` (BCT 2019_03_03): node degree of an undirected graph."""
    return (np.asarray(CIJ) != 0).astype(float).sum(axis=0)


def strengths_dir(CIJ):
    """``strengths_dir`` (BCT 2019_03_03): in-, out- and total strength."""
    CIJ = np.asarray(CIJ, dtype=float)
    is_ = CIJ.sum(axis=0)
    os_ = CIJ.sum(axis=1)
    return is_, os_, is_ + os_


def strengths_und(CIJ):
    """``strengths_und`` (BCT 2019_03_03): node strength (column sums)."""
    return np.asarray(CIJ, dtype=float).sum(axis=0)


def density_dir(CIJ):
    """``density_dir`` (BCT 2019_03_03): density, node count, link count of a directed graph."""
    CIJ = np.asarray(CIJ)
    N = CIJ.shape[0]
    K = int(np.count_nonzero(CIJ))
    with np.errstate(all="ignore"):
        return np.float64(K) / np.float64(N**2 - N), N, K


def density_und(CIJ):
    """``density_und`` (BCT 2019_03_03): density, node count, link count (upper triangle
    including the diagonal, as in the original) of an undirected graph."""
    CIJ = np.asarray(CIJ)
    N = CIJ.shape[0]
    K = int(np.count_nonzero(np.triu(CIJ)))
    with np.errstate(all="ignore"):
        return np.float64(K) / (np.float64(N**2 - N) / 2), N, K


def weight_conversion(W, wcm):
    """``weight_conversion`` (BCT 2019_03_03) with ``wcm`` in binarize, normalize, lengths,
    autofix. The autofix symmetrisation reproduces the original expression ``(W+W).'/2``."""
    W = np.array(W, dtype=float)
    if wcm == "binarize":
        return (W != 0).astype(float)
    if wcm == "normalize":
        with np.errstate(all="ignore"):
            return W / np.abs(W).max()
    if wcm == "lengths":
        E = W != 0
        W[E] = 1.0 / W[E]
        return W
    if wcm == "autofix":
        n = W.shape[0]
        W[np.arange(n), np.arange(n)] = 0
        W[np.isnan(W) | np.isinf(W)] = 0
        if np.count_nonzero(np.unique(W)) > 1:
            idx0 = np.abs(W) < 1e-10
            idx1 = np.abs(W - 1) < 1e-10
            if np.all(idx0 | idx1):
                W[idx0] = 0
                W[idx1] = 1
        if not np.array_equal(W, W.T) and np.abs(W - W.T).max() < 1e-10:
            W = (W + W).T / 2
        return W
    raise ValueError("Unknown weight-conversion command.")


# ---------------------------------------------------------------------------------------
# clustering and assortativity
# ---------------------------------------------------------------------------------------


def clustering_coef_bd(A):
    """``clustering_coef_bd`` (BCT 2019_03_03): clustering coefficient, binary directed."""
    A = np.asarray(A, dtype=float)
    S = A + A.T
    K = S.sum(axis=1)
    cyc3 = np.diag(S @ S @ S) / 2
    K = np.where(cyc3 == 0, np.inf, K)
    CYC3 = K * (K - 1) - 2 * np.diag(A @ A)
    with np.errstate(all="ignore"):
        return cyc3 / CYC3


def clustering_coef_bu(G):
    """``clustering_coef_bu`` (BCT 2019_03_03): clustering coefficient, binary undirected."""
    G = np.asarray(G, dtype=float)
    mask = (G != 0).astype(float)
    k = mask.sum(axis=1)
    # sum of G over the neighbour sub-matrix G(V,V), V = find(G(u,:))
    s = ((mask @ G) * mask).sum(axis=1)
    C = np.zeros(G.shape[0])
    ok = k >= 2
    C[ok] = s[ok] / (k[ok] ** 2 - k[ok])
    return C


def clustering_coef_wd(W):
    """``clustering_coef_wd`` (BCT 2019_03_03): clustering coefficient, weighted directed."""
    W = np.asarray(W, dtype=float)
    A = (W != 0).astype(float)
    S = np.power(W, 1 / 3) + np.power(W.T, 1 / 3)
    K = (A + A.T).sum(axis=1)
    cyc3 = np.diag(S @ S @ S) / 2
    K = np.where(cyc3 == 0, np.inf, K)
    CYC3 = K * (K - 1) - 2 * np.diag(A @ A)
    with np.errstate(all="ignore"):
        return cyc3 / CYC3


def clustering_coef_wu(W):
    """``clustering_coef_wu`` (BCT 2019_03_03): clustering coefficient, weighted undirected."""
    W = np.asarray(W, dtype=float)
    K = (W != 0).sum(axis=1).astype(float)
    Wc = np.power(W, 1 / 3)
    cyc3 = np.diag(Wc @ Wc @ Wc)
    K = np.where(cyc3 == 0, np.inf, K)
    with np.errstate(all="ignore"):
        return cyc3 / (K * (K - 1))


def _assort(x_i, x_j):
    K = x_i.size
    with np.errstate(all="ignore"):
        m = np.sum(0.5 * (x_i + x_j)) / K
        return (np.sum(x_i * x_j) / K - m**2) / (np.sum(0.5 * (x_i**2 + x_j**2)) / K - m**2)


def assortativity_bin(CIJ, flag):
    """``assortativity_bin`` (BCT 2019_03_03): assortativity coefficient of a binary graph;
    ``flag`` 0 undirected, 1 out/in, 2 in/out, 3 out/out, 4 in/in degree."""
    CIJ = np.asarray(CIJ)
    if flag == 0:
        deg = degrees_und(CIJ)
        i, j = np.nonzero(np.triu(CIJ, 1) > 0)
        return _assort(deg[i], deg[j])
    id_, od, _ = degrees_dir(CIJ)
    i, j = np.nonzero(CIJ > 0)
    pick = {1: (od, id_), 2: (id_, od), 3: (od, od), 4: (id_, id_)}[flag]
    return _assort(pick[0][i], pick[1][j])


def assortativity_wei(CIJ, flag):
    """``assortativity_wei`` (BCT 2019_03_03): assortativity coefficient of a weighted graph
    (strength based); ``flag`` as in :func:`assortativity_bin`."""
    CIJ = np.asarray(CIJ, dtype=float)
    if flag == 0:
        s = strengths_und(CIJ)
        i, j = np.nonzero(np.triu(CIJ, 1) > 0)
        return _assort(s[i], s[j])
    is_, os_, _ = strengths_dir(CIJ)
    i, j = np.nonzero(CIJ > 0)
    pick = {1: (os_, is_), 2: (is_, os_), 3: (os_, os_), 4: (is_, is_)}[flag]
    return _assort(pick[0][i], pick[1][j])


# ---------------------------------------------------------------------------------------
# rich club
# ---------------------------------------------------------------------------------------


def _rich_club(CIJ, degree, klevel):
    R = np.zeros(klevel)
    Nk = np.zeros(klevel)
    Ek = np.zeros(klevel)
    for k in range(1, klevel + 1):
        keep = degree > k
        sub = CIJ[np.ix_(keep, keep)]
        Nk[k - 1] = sub.shape[1]
        Ek[k - 1] = sub.sum()
        with np.errstate(all="ignore"):
            R[k - 1] = Ek[k - 1] / (Nk[k - 1] * (Nk[k - 1] - 1))
    return R, Nk, Ek


def rich_club_bd(CIJ, klevel=None):
    """``rich_club_bd`` (BCT 2019_03_03): rich-club coefficient, number of nodes and links of
    the subgraph of nodes with total degree above k, for k = 1..klevel."""
    CIJ = np.asarray(CIJ, dtype=float)
    degree = degrees_dir(CIJ)[2]
    if klevel is None:
        klevel = int(degree.max())
    return _rich_club(CIJ, degree, int(klevel))


def rich_club_bu(CIJ, klevel=None):
    """``rich_club_bu`` (BCT 2019_03_03): rich-club coefficient, binary undirected."""
    CIJ = np.asarray(CIJ, dtype=float)
    degree = CIJ.sum(axis=0)
    if klevel is None:
        klevel = int(degree.max())
    return _rich_club(CIJ, degree, int(klevel))


# ---------------------------------------------------------------------------------------
# distance, path length, efficiency
# ---------------------------------------------------------------------------------------


def distance_bin(A):
    """``distance_bin`` (BCT 2019_03_03): matrix of shortest path lengths (inf if unreachable)."""
    A = (np.asarray(A) != 0).astype(float)
    n = A.shape[0]
    Lpath = A
    D = A.copy()
    idx = np.ones_like(A, dtype=bool)
    l = 1
    while idx.any():
        l += 1
        Lpath = Lpath @ A
        idx = (Lpath != 0) & (D == 0)
        D[idx] = l
    D[D == 0] = np.inf
    D[np.arange(n), np.arange(n)] = 0
    return D


def charpath(D, diagonal_dist=False, infinite_dist=True):
    """``charpath`` (BCT 2019_03_03): characteristic path length, efficiency, eccentricity,
    radius and diameter. Like the original, ``infinite_dist=False`` ignores infinite paths."""
    D = np.array(D, dtype=float)
    n = D.shape[0]
    if np.isnan(D).any():
        raise ValueError("The distance matrix must not contain NaN values")
    if not diagonal_dist:
        D[np.arange(n), np.arange(n)] = np.nan
    if not infinite_dist:
        D[np.isinf(D)] = np.nan
    Dv = D[~np.isnan(D)]
    nan = float("nan")
    with np.errstate(all="ignore"):
        lam = Dv.mean() if Dv.size else nan
        eff = (1.0 / Dv).mean() if Dv.size else nan
    valid = ~np.isnan(D)
    ecc = np.where(valid.any(axis=1), np.where(valid, D, -np.inf).max(axis=1), nan)
    finite = ecc[~np.isnan(ecc)]
    radius = finite.min() if finite.size else nan
    diameter = finite.max() if finite.size else nan
    return lam, eff, ecc, radius, diameter


def _distance_inv(A):
    n = A.shape[0]
    Lpath = A
    D = A.copy()
    idx = np.ones_like(A, dtype=bool)
    l = 1
    while idx.any():
        l += 1
        Lpath = Lpath @ A
        idx = (Lpath != 0) & (D == 0)
        D[idx] = l
    D[(D == 0) | np.eye(n, dtype=bool)] = np.inf
    return 1.0 / D


@njit(cache=True)
def _distance_inv_wei(W):
    n = W.shape[0]
    D = np.full((n, n), np.inf)
    for u in range(n):
        D[u, u] = 0.0
        S = np.ones(n, dtype=np.bool_)
        W1 = W.copy()
        V = np.array([u])
        while True:
            for v in V:
                S[v] = False
            for v in V:
                W1[:, v] = 0.0
            for v in V:
                for t in range(n):
                    if W1[v, t] != 0:
                        c = D[u, v] + W1[v, t]
                        if c < D[u, t]:
                            D[u, t] = c
            minD = np.inf
            anyS = False
            for t in range(n):
                if S[t]:
                    anyS = True
                    if D[u, t] < minD:
                        minD = D[u, t]
            if (not anyS) or np.isinf(minD):
                break
            V = np.where(D[u] == minD)[0]
    for i in range(n):
        for j in range(n):
            D[i, j] = 1.0 / D[i, j] if D[i, j] != 0 else np.inf
    for i in range(n):
        D[i, i] = 0.0
    return D


def efficiency_bin(A, local=False):
    """``efficiency_bin`` (BCT 2019_03_03): global efficiency (scalar) or, with ``local``,
    local efficiency per node."""
    A = np.array(A, dtype=float)
    n = A.shape[0]
    A[np.arange(n), np.arange(n)] = 0
    A = (A != 0).astype(float)
    if local:
        E = np.zeros(n)
        for u in range(n):
            V = np.nonzero((A[u, :] != 0) | (A[:, u] != 0))[0]
            sa = A[u, V] + A[V, u]
            e = _distance_inv(A[np.ix_(V, V)])
            se = e + e.T
            numer = np.sum(np.outer(sa, sa) * se) / 2
            if numer != 0:
                denom = sa.sum() ** 2 - np.sum(sa**2)
                E[u] = numer / denom
        return E
    e = _distance_inv(A)
    return e.sum() / (n**2 - n)


def efficiency_wei(W, local=0):
    """``efficiency_wei`` (BCT 2019_03_03): global efficiency (scalar), or with ``local`` 1
    (Rubinov and Sporns) or 2 (modified, Wang et al. 2017) the local efficiency per node."""
    W = np.asarray(W, dtype=float)
    n = W.shape[0]
    ot = 1 / 3
    L = W.copy()
    A = W > 0
    L[A] = 1.0 / L[A]
    A = A.astype(float)
    if local:
        E = np.zeros(n)
        if local not in (1, 2):
            return E
        cbrt_W = np.power(W, ot)
        cbrt_L = np.power(L, ot)
        for u in range(n):
            V = np.nonzero((A[u, :] != 0) | (A[:, u] != 0))[0]
            sw = cbrt_W[u, V] + cbrt_W[V, u]
            if local == 1:
                di = _distance_inv_wei(np.ascontiguousarray(L[np.ix_(V, V)]))
                se = np.power(di, ot) + np.power(di.T, ot)
            else:
                di = _distance_inv_wei(np.ascontiguousarray(cbrt_L[np.ix_(V, V)]))
                se = di + di.T
            numer = np.sum(np.outer(sw, sw) * se) / 2
            if numer != 0:
                sa = A[u, V] + A[V, u]
                denom = sa.sum() ** 2 - np.sum(sa**2)
                E[u] = numer / denom
        return E
    di = _distance_inv_wei(np.ascontiguousarray(L))
    return di.sum() / (n**2 - n)


# ---------------------------------------------------------------------------------------
# betweenness
# ---------------------------------------------------------------------------------------


def betweenness_bin(G):
    """``betweenness_bin`` (BCT 2019_03_03): node betweenness centrality of a binary graph."""
    G = np.asarray(G, dtype=float)
    n = G.shape[0]
    I = np.eye(n, dtype=bool)
    d = 1
    NPd = G
    NSPd = NPd
    NSP = NSPd.copy()
    NSP[I] = 1
    L = NSPd.copy()
    L[I] = 1
    while NSPd.any():
        d += 1
        NPd = NPd @ G
        NSPd = NPd * (L == 0)
        NSP = NSP + NSPd
        L = L + d * (NSPd != 0)
    L[L == 0] = np.inf
    L[I] = 0
    NSP[NSP == 0] = 1
    Gt = G.T
    DP = np.zeros((n, n))
    diam = d - 1
    for d in range(diam, 1, -1):
        with np.errstate(all="ignore"):
            DPd1 = (((L == d) * (1 + DP) / NSP) @ Gt) * ((L == (d - 1)) * NSP)
        DP = DP + DPd1
    return DP.sum(axis=0)


@njit(cache=True)
def _betweenness_wei(G):
    n = G.shape[0]
    BC = np.zeros(n)
    for u in range(n):
        D = np.full(n, np.inf)
        D[u] = 0.0
        NP = np.zeros(n)
        NP[u] = 1.0
        S = np.ones(n, dtype=np.bool_)
        P = np.zeros((n, n), dtype=np.bool_)
        Q = np.zeros(n, dtype=np.int64)
        q = n - 1
        G1 = G.copy()
        V = np.array([u])
        while True:
            for v in V:
                S[v] = False
            for v in V:
                G1[:, v] = 0.0
            for v in V:
                Q[q] = v
                q -= 1
                for w in range(n):
                    if G1[v, w] != 0:
                        Duw = D[v] + G1[v, w]
                        if Duw < D[w]:
                            D[w] = Duw
                            NP[w] = NP[v]
                            P[w, :] = False
                            P[w, v] = True
                        elif Duw == D[w]:
                            NP[w] = NP[w] + NP[v]
                            P[w, v] = True
            minD = np.inf
            anyS = False
            for t in range(n):
                if S[t]:
                    anyS = True
                    if D[t] < minD:
                        minD = D[t]
            if not anyS:
                break
            if np.isinf(minD):
                k = 0
                for t in range(n):
                    if np.isinf(D[t]):
                        Q[k] = t
                        k += 1
                break
            V = np.where(D == minD)[0]
        DP = np.zeros(n)
        for qi in range(n - 1):
            w = Q[qi]
            BC[w] += DP[w]
            for v in range(n):
                if P[w, v]:
                    DP[v] += (1 + DP[w]) * NP[v] / NP[w]
    return BC


def betweenness_wei(G):
    """``betweenness_wei`` (BCT 2019_03_03): node betweenness of a weighted graph given as
    a connection-length matrix (e.g. ``weight_conversion(W, 'lengths')``)."""
    return _betweenness_wei(np.ascontiguousarray(G, dtype=float))


# ---------------------------------------------------------------------------------------
# eigenvector centrality
# ---------------------------------------------------------------------------------------


def _leading_eigenvector(CIJ, by_abs):
    n = CIJ.shape[0]
    if n < 1000:
        if np.array_equal(CIJ, CIJ.T):
            w, V = np.linalg.eigh(CIJ)  # ascending, as MATLAB's symmetric eig
        else:
            w, V = np.linalg.eig(CIJ)
    else:
        from scipy.sparse import csr_matrix
        from scipy.sparse.linalg import eigs

        w, V = eigs(csr_matrix(CIJ), k=6)
    idx = int(np.argmax(np.abs(w) if (by_abs or np.iscomplexobj(w)) else w))
    return np.abs(V[:, idx])


def eigenvector_centrality_und(CIJ):
    """``eigenvector_centrality_und`` (BCT 2019_03_03): eigenvector of the largest eigenvalue."""
    return _leading_eigenvector(np.asarray(CIJ, dtype=float), by_abs=False)


def eigenvector_centrality_dir(CIJ):
    """``eigenvector_centrality_dir`` (DeePhys addition to BCT 2019_03_03): eigenvector of
    the eigenvalue of largest magnitude of a possibly asymmetric matrix."""
    return _leading_eigenvector(np.asarray(CIJ, dtype=float), by_abs=True)


# ---------------------------------------------------------------------------------------
# stochastic functions
# ---------------------------------------------------------------------------------------


def _seed_of(rng) -> int:
    if rng is None:
        rng = np.random.default_rng()
    if isinstance(rng, (int, np.integer)):
        rng = np.random.default_rng(int(rng))
    return int(rng.integers(0, 2**31 - 1))


@njit(cache=True)
def _louvain_core(B, M0, seed):
    np.random.seed(seed)
    n = B.shape[0]
    Mb = M0.copy()
    M = Mb.copy()
    Hnm = np.zeros((n, n))
    for m in range(Mb.max() + 1):
        for i in range(n):
            s = 0.0
            for j in range(n):
                if Mb[j] == m:
                    s += B[i, j]
            Hnm[i, m] = s
    Q0 = -np.inf
    Q = 0.0
    for i in range(n):
        for j in range(n):
            if M0[i] == M0[j]:
                Q += B[i, j]
    first = True
    while Q - Q0 > 1e-10:
        flag = True
        while flag:
            flag = False
            for u in np.random.permutation(n):
                ma = Mb[u]
                dQ = Hnm[u, :] - Hnm[u, ma] + B[u, u]
                dQ[ma] = 0.0
                mb = 0
                max_dQ = dQ[0]
                for k in range(1, dQ.size):
                    if dQ[k] > max_dQ:
                        max_dQ = dQ[k]
                        mb = k
                if max_dQ > 1e-10:
                    flag = True
                    Mb[u] = mb
                    Hnm[:, mb] += B[:, u]
                    Hnm[:, ma] -= B[:, u]
        # relabel modules 0..k-1 in order of their old label
        present = np.zeros(Hnm.shape[1], dtype=np.bool_)
        for i in range(Mb.size):
            present[Mb[i]] = True
        newlab = np.zeros(Hnm.shape[1], dtype=np.int64)
        c = 0
        for k in range(present.size):
            if present[k]:
                newlab[k] = c
                c += 1
        for i in range(Mb.size):
            Mb[i] = newlab[Mb[i]]
        Mold = M.copy()
        if first:
            M = Mb.copy()
            first = False
        else:
            for i in range(M.size):
                M[i] = Mb[Mold[i]]
        nm = c
        B1 = np.zeros((nm, nm))
        for i in range(B.shape[0]):
            for j in range(B.shape[0]):
                B1[Mb[i], Mb[j]] += B[i, j]
        B = B1
        Mb = np.arange(nm)
        Hnm = B.copy()
        n = nm
        Q0 = Q
        Q = 0.0
        for i in range(nm):
            Q += B[i, i]
    return M, Q


def community_louvain(W, gamma=1.0, M0=None, B="modularity", rng=None):
    """``community_louvain`` (BCT 2019_03_03): Louvain community detection. Returns 0-based
    module labels ``M`` and the objective value ``Q``. ``B`` is 'modularity', 'potts',
    'negative_sym', 'negative_asym' or a custom objective matrix. Random node order comes
    from ``rng``; not reproducible against MATLAB."""
    W = np.asarray(W, dtype=float)
    n = W.shape[0]
    s = W.sum()
    type_B = B if isinstance(B, str) else None
    if type_B in ("negative_sym", "negative_asym"):
        W0 = W * (W > 0)
        s0 = W0.sum()
        B0 = W0 - gamma * np.outer(W0.sum(axis=1), W0.sum(axis=0)) / s0
        W1 = -W * (W < 0)
        s1 = W1.sum()
        B1 = W1 - gamma * np.outer(W1.sum(axis=1), W1.sum(axis=0)) / s1 if s1 else 0
    elif W.min() < -1e-10:
        raise ValueError("The input connection matrix contains negative weights. "
                         "Specify 'negative_sym' or 'negative_asym' objective-function types.")
    if type_B == "potts" and np.any(W != (W != 0)):
        raise ValueError("Potts-model Hamiltonian requires a binary W.")
    with np.errstate(all="ignore"):
        if type_B == "modularity":
            Bm = (W - gamma * np.outer(W.sum(axis=1), W.sum(axis=0)) / s) / s
        elif type_B == "potts":
            Bm = W - gamma * (W == 0)
        elif type_B == "negative_sym":
            Bm = B0 / (s0 + s1) - B1 / (s0 + s1)
        elif type_B == "negative_asym":
            Bm = B0 / s0 - B1 / (s0 + s1)
        elif type_B is None:
            Bm = np.asarray(B, dtype=float)
            if Bm.shape != W.shape:
                raise ValueError("W and B must have the same size.")
        else:
            raise ValueError("Unknown objective function.")
    M0 = np.arange(n) if M0 is None else np.asarray(M0).ravel()
    if M0.size != n:
        raise ValueError("M0 must contain n elements.")
    _, M0 = np.unique(M0, return_inverse=True)
    Bm = np.ascontiguousarray((Bm + Bm.T) / 2)
    M, Q = _louvain_core(Bm, M0.astype(np.int64), _seed_of(rng))
    return M, float(Q)


@njit(cache=True)
def _randmio_dir(R, ITER, seed):
    np.random.seed(seed)
    n = R.shape[0]
    ii, jj = np.nonzero(R.T)  # column-major order of find(R)
    i = jj.copy()
    j = ii.copy()
    K = i.size
    if K < 2:
        raise ValueError("rewiring needs at least two links")
    total = K * ITER
    max_attempts = int(np.floor(n * K / (n * (n - 1)) + 0.5))
    eff = 0
    for _ in range(total):
        att = 0
        while att <= max_attempts:
            tries = 0
            while True:
                tries += 1
                if tries > 1000000:
                    raise ValueError("randmio_dir: no pair of links with four distinct nodes")
                e1 = min(int(K * np.random.random()), K - 1)
                e2 = min(int(K * np.random.random()), K - 1)
                while e2 == e1:
                    e2 = min(int(K * np.random.random()), K - 1)
                a = i[e1]
                b = j[e1]
                c = i[e2]
                d = j[e2]
                if a != c and a != d and b != c and b != d:
                    break
            if not (R[a, d] != 0 or R[c, b] != 0):
                R[a, d] = R[a, b]
                R[a, b] = 0
                R[c, b] = R[c, d]
                R[c, d] = 0
                j[e1] = d
                j[e2] = b
                eff += 1
                break
            att += 1
    return R, eff


@njit(cache=True)
def _randmio_und(R, ITER, seed):
    np.random.seed(seed)
    n = R.shape[0]
    ii, jj = np.nonzero(np.tril(R).T)
    i = jj.copy()
    j = ii.copy()
    K = i.size
    if K < 2:
        raise ValueError("rewiring needs at least two links")
    total = K * ITER
    max_attempts = int(np.floor(n * K / (n * (n - 1)) + 0.5))
    eff = 0
    for _ in range(total):
        att = 0
        while att <= max_attempts:
            tries = 0
            while True:
                tries += 1
                if tries > 1000000:
                    raise ValueError("randmio_und: no pair of links with four distinct nodes")
                e1 = min(int(K * np.random.random()), K - 1)
                e2 = min(int(K * np.random.random()), K - 1)
                while e2 == e1:
                    e2 = min(int(K * np.random.random()), K - 1)
                a = i[e1]
                b = j[e1]
                c = i[e2]
                d = j[e2]
                if a != c and a != d and b != c and b != d:
                    break
            if np.random.random() > 0.5:
                i[e2] = d
                j[e2] = c
                c = i[e2]
                d = j[e2]
            if not (R[a, d] != 0 or R[c, b] != 0):
                R[a, d] = R[a, b]
                R[a, b] = 0
                R[d, a] = R[b, a]
                R[b, a] = 0
                R[c, b] = R[c, d]
                R[c, d] = 0
                R[b, c] = R[d, c]
                R[d, c] = 0
                j[e1] = d
                j[e2] = b
                eff += 1
                break
            att += 1
    return R, eff


def randmio_dir(R, ITER, rng=None):
    """``randmio_dir`` (BCT 2019_03_03): degree-preserving random rewiring of a directed
    graph, ``ITER`` rewirings per link. Returns the rewired matrix and the number of swaps.
    Raises instead of looping forever when no two links have four distinct end nodes."""
    R = np.array(R, dtype=float)
    return _randmio_dir(R, int(ITER), _seed_of(rng))


def randmio_und(R, ITER, rng=None):
    """``randmio_und`` (BCT 2019_03_03): degree-preserving random rewiring of an undirected
    graph (symmetric input; the lower triangle defines the links)."""
    R = np.array(R, dtype=float)
    return _randmio_und(R, int(ITER), _seed_of(rng))
