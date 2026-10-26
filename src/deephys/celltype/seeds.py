"""Community seeds: Leiden restarts, responder enrichment per community, training seeds."""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.stats import hypergeom

from ..ml.stats import fdr_correction
from ..pipeline.rng import int_seed


class NoEnrichedCommunityError(RuntimeError):
    """No responder lies in an enriched community in at least half of the restarts."""


@dataclass
class CommunityResult:
    """Leiden restarts: the best-modularity partition and all restart partitions (0-based)."""

    labels: np.ndarray
    modularity: float
    partitions: list[np.ndarray]
    q_all: np.ndarray
    ari_median: float
    n_best: int
    resolution: float
    algorithm: str = "leiden"

    @property
    def n_comm(self) -> int:
        return int(self.labels.max()) + 1


def modularity(A: sp.spmatrix, labels: np.ndarray, resolution: float = 1.0) -> float:
    """Q = 1/(2m) sum_ij (A_ij - gamma k_i k_j / 2m) delta(c_i, c_j); diagonal ignored."""
    A = sp.csr_matrix(A, dtype=float)
    A.setdiag(0)
    A.eliminate_zeros()
    k = np.asarray(A.sum(axis=1)).ravel()
    m2 = k.sum()
    if m2 == 0:
        return 0.0
    _, lab = np.unique(labels, return_inverse=True)
    coo = A.tocoo()
    same = lab[coo.row] == lab[coo.col]
    inside = np.bincount(lab[coo.row[same]], weights=coo.data[same], minlength=lab.max() + 1)
    tot = np.bincount(lab, weights=k)
    return float(np.sum(inside / m2 - resolution * (tot / m2) ** 2))


def adjusted_rand(p: np.ndarray, q: np.ndarray) -> float:
    """Adjusted Rand index between two label vectors."""
    _, p = np.unique(p, return_inverse=True)
    _, q = np.unique(q, return_inverse=True)
    n = p.size
    tab = sp.coo_matrix((np.ones(n), (p, q))).tocsr()
    c2 = lambda x: x * (x - 1) / 2  # noqa: E731
    s_ij = c2(tab.data).sum()
    s_a = c2(np.asarray(tab.sum(axis=1)).ravel()).sum()
    s_b = c2(np.asarray(tab.sum(axis=0)).ravel()).sum()
    e = s_a * s_b / c2(n)
    denom = (s_a + s_b) / 2 - e
    return float((s_ij - e) / denom) if denom != 0 else 1.0


def _relabel_largest_first(labels: np.ndarray) -> np.ndarray:
    _, lab = np.unique(labels, return_inverse=True)
    order = np.argsort(-np.bincount(lab), kind="stable")
    new = np.empty(order.size, dtype=np.int64)
    new[order] = np.arange(order.size)
    return new[lab]


def leiden_communities(
    G: sp.spmatrix,
    resolution: float = 1.0,
    restarts: int = 30,
    seed: int = 1,
) -> CommunityResult:
    """Best-modularity Leiden partition over ``restarts`` runs (``louvainBest``, "leiden").

    The graph is fixed, so restarts differ only in the random node order; the partition with
    the highest Q (first one on ties) is the result and every restart partition is kept for
    consensus voting. Self-loops are ignored (the diagonal is zeroed first). Labels are
    0-based, largest community first.
    """
    import igraph as ig
    import leidenalg as la

    A = sp.csr_matrix(G, dtype=float)
    A.setdiag(0)
    A.eliminate_zeros()
    n = A.shape[0]
    if A.nnz and (abs(A - A.T)).max() > 1e-12 * max(abs(A).max(), 1.0):
        A = (A + A.T) / 2
    if A.nnz and A.data.min() < 0:
        raise ValueError("Weights must be non-negative.")
    if A.nnz == 0:
        lab = np.arange(n)
        return CommunityResult(lab, 0.0, [lab], np.zeros(1), 1.0, 1, resolution)
    U = sp.triu(A, k=1).tocoo()
    g = ig.Graph(n=n, edges=list(zip(U.row.tolist(), U.col.tolist())))
    g.es["weight"] = U.data.tolist()

    parts: list[np.ndarray] = []
    qs: list[float] = []
    best, best_q = None, -np.inf
    for r in range(1, restarts + 1):
        s = int_seed(seed, "leiden", r) & 0x7FFFFFFF
        try:
            p = la.find_partition(
                g, la.RBConfigurationVertexPartition, weights="weight",
                resolution_parameter=resolution, n_iterations=-1, seed=s,
            )
            lab = _relabel_largest_first(np.asarray(p.membership))
            q = modularity(A, lab, resolution)
        except Exception as exc:  # noqa: BLE001
            warnings.warn(f"leiden restart {r}/{restarts} failed: {exc}", RuntimeWarning)
            continue
        parts.append(lab)
        qs.append(q)
        if q > best_q:
            best, best_q = lab, q
    if best is None:
        raise RuntimeError("all Leiden restarts failed")
    ari = np.array([adjusted_rand(p, best) for p in parts])
    return CommunityResult(
        best, best_q, parts, np.array(qs), float(np.median(ari)), int((ari > 0.999).sum()), resolution
    )


def _stratified_tails(a, N, R, n, cache) -> tuple[float, float]:
    """P(A >= a), P(A <= a) for a sum of independent hypergeometric counts, one per stratum."""
    pmf = np.ones(1)
    lo = 0
    for kk in np.flatnonzero(n > 0):
        key = (int(N[kk]), int(R[kk]), int(n[kk]))
        hit = cache.get(key)
        if hit is None:
            x = np.arange(max(0, key[2] + key[1] - key[0]), min(key[2], key[1]) + 1)
            hit = (hypergeom.pmf(x, key[0], key[1], key[2]), int(x[0]))
            cache[key] = hit
        pmf = np.convolve(pmf, hit[0])
        lo += hit[1]
    idx = int(a) - lo
    if idx < 0:
        return 1.0, 0.0
    if idx > pmf.size - 1:
        return 0.0, 1.0
    return min(1.0, float(pmf[idx:].sum())), min(1.0, float(pmf[: idx + 1].sum()))


def community_enrichment(
    M, eligible, responsive, fdr: float = 0.05, strata=None
) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    """Responder enrichment and depletion per community (``communityEnrichmentTest``).

    Within each stratum (culture) the responder count of a community is hypergeometric given
    the stratum's eligible units and responders and the community's units in it; strata are
    summed by convolution (exact conditional stratified test). One stratum gives the plain
    hypergeometric test. Benjamini-Hochberg across tested communities per direction.

    ``M`` holds 0-based community labels. Returns ``(table, enriched, depleted)`` with the
    table columns Community, NEligible, NResponsive, Expected, pEnriched, pDepleted,
    qEnriched, qDepleted, and the significant communities (q < fdr) as index arrays.
    """
    M = np.asarray(M).ravel().astype(np.int64)
    elig = np.asarray(eligible).ravel().astype(bool)
    resp = np.asarray(responsive).ravel().astype(bool) & elig
    if strata is None or len(strata) == 0:
        s = np.zeros(M.size, dtype=np.int64)
    else:
        _, s = np.unique(np.asarray(strata).ravel(), return_inverse=True)
    K = int(M.max()) + 1
    S = int(s[elig].max()) + 1 if elig.any() else 0
    N_s = np.bincount(s[elig], minlength=S)
    R_s = np.bincount(s[resp], minlength=S)
    n_cs = np.zeros((K, S), dtype=np.int64)
    np.add.at(n_cs, (M[elig], s[elig]), 1)
    r_c = np.bincount(M[resp], minlength=K)
    n_c = n_cs.sum(axis=1)
    expected = n_cs @ (R_s / np.maximum(N_s, 1))
    tested = n_c > 0
    p_enr = np.ones(K)
    p_dep = np.ones(K)
    cache: dict = {}
    for c in np.flatnonzero(tested):
        p_enr[c], p_dep[c] = _stratified_tails(r_c[c], N_s, R_s, n_cs[c], cache)
    q_enr = np.ones(K)
    q_dep = np.ones(K)
    q_enr[tested] = fdr_correction(p_enr[tested])
    q_dep[tested] = fdr_correction(p_dep[tested])
    T = pd.DataFrame(
        {
            "Community": np.arange(K), "NEligible": n_c, "NResponsive": r_c, "Expected": expected,
            "pEnriched": p_enr, "pDepleted": p_dep, "qEnriched": q_enr, "qDepleted": q_dep,
        }
    )
    return T, np.flatnonzero(tested & (q_enr < fdr)), np.flatnonzero(tested & (q_dep < fdr))


@dataclass
class SeedSelection:
    """Training seeds. ``*_global`` are indices into the graph; ``*_local`` into ``subset``."""

    inhibitory_global: np.ndarray
    excitatory_global: np.ndarray
    inhibitory_local: np.ndarray
    excitatory_local: np.ndarray
    responder_in_enriched: np.ndarray  # per responder (subset order): in enriched community
    communities: CommunityResult
    enrichment: pd.DataFrame
    enriched_communities: np.ndarray
    inh_freq: np.ndarray
    exc_freq: np.ndarray
    n_inhibitory_before_balance: int
    n_excitatory_pool: int
    info: dict = field(default_factory=dict)


def _any_mixed_stratum(strata, elig, resp) -> bool:
    _, g = np.unique(np.asarray(strata).ravel()[elig], return_inverse=True)
    n_resp = np.bincount(g, weights=resp[elig].astype(float))
    n_all = np.bincount(g)
    return bool(np.any((n_resp > 0) & (n_resp < n_all)))


def _split_ties_sorted(primary: np.ndarray, cand: np.ndarray) -> np.ndarray:
    return cand[np.lexsort((cand, primary))]


def select_enrichment_seeds(
    G: sp.spmatrix,
    responsive,
    eligible,
    *,
    subset=None,
    strata=None,
    resolution: float = 1.0,
    restarts: int = 30,
    fdr: float = 0.05,
    seed: int = 1,
) -> SeedSelection:
    """Training seeds from communities enriched / depleted in responders (``selectEnrichmentSeeds``).

    ``responsive`` and ``eligible`` are boolean per graph node; ``subset`` the training-subset
    node indices (default all); ``strata`` the culture per node (None = pooled test).
    Inhibitory seeds are responders in an enriched community in at least half of the restarts;
    the excitatory pool is the eligible non-responders in a depleted community in at least
    half. Excitatory seeds are allocated to pool communities of the best partition in
    proportion to size, taken where the neighbourhood holds the fewest responders, as many as
    inhibitory seeds; surplus inhibitory seeds are then dropped (highest responder density
    kept) to balance the classes.
    """
    G = sp.csr_matrix(G, dtype=float)
    N = G.shape[0]
    subset = np.arange(N) if subset is None else np.asarray(subset, dtype=np.int64)
    resp_all = np.asarray(responsive).ravel().astype(bool)
    in_subset = np.zeros(N, bool)
    in_subset[subset] = True
    elig = np.asarray(eligible).ravel().astype(bool) & in_subset
    strata = None if strata is None else np.asarray(strata).ravel()

    comm = leiden_communities(G, resolution, restarts, seed)
    M, n_comm = comm.labels, comm.n_comm
    if strata is not None and not _any_mixed_stratum(strata, elig, resp_all):
        warnings.warn(
            "No culture holds both labelled classes; the enrichment test is pooled over "
            "cultures instead of stratified.", RuntimeWarning,
        )
        strata = None
    T, inh_comm, _ = community_enrichment(M, elig, resp_all, fdr, strata)

    inh_vote = np.zeros(N)
    exc_vote = np.zeros(N)
    for Mr in comm.partitions:
        _, ic, ec = community_enrichment(Mr, elig, resp_all, fdr, strata)
        inh_vote += np.isin(Mr, ic)
        exc_vote += np.isin(Mr, ec)
    R = len(comm.partitions)
    inh_freq, exc_freq = inh_vote / R, exc_vote / R

    resp_global = subset[resp_all[subset]]
    in_inh = inh_freq[resp_global] >= 0.5
    clean = resp_global[in_inh]
    if clean.size == 0:
        raise NoEnrichedCommunityError(
            f"No responder lies in a significantly enriched community (FDR {fdr:.2f}) in at "
            f"least half of the {R} restarts; the responder calls are not reflected in the "
            "feature graph. Check the responder calls, the features, or the neighbour count."
        )

    deg = np.asarray(G.sum(axis=1)).ravel()
    deg[deg == 0] = 1
    dens = (G.T @ (resp_all & in_subset).astype(float)) / deg

    pool = elig & ~resp_all & (exc_freq >= 0.5)
    if not pool.any():
        warnings.warn(
            "No unit lies in a significantly depleted community in at least half of the "
            "restarts; excitatory seeds are taken from non-responders outside enriched "
            "communities.", RuntimeWarning,
        )
        pool = elig & ~resp_all & (inh_freq < 0.5)
    exc_comm = np.unique(M[pool])
    n_target = clean.size
    pool_c = np.bincount(M[pool], minlength=n_comm).astype(float)
    alloc = np.zeros(n_comm)
    alloc[exc_comm] = pool_c[exc_comm] / max(pool_c[exc_comm].sum(), 1) * n_target
    alloc = np.floor(alloc)
    short = int(n_target - alloc.sum())
    in_exc = np.isin(np.arange(n_comm), exc_comm)
    order = np.argsort(-(pool_c * in_exc - alloc), kind="stable")
    for c in order[: max(0, min(short, order.size))]:
        alloc[c] += 1
    ce_parts = []
    for c in exc_comm:
        cand = np.flatnonzero(pool & (M == c))
        if cand.size == 0 or alloc[c] == 0:
            continue
        ce_parts.append(_split_ties_sorted(dens[cand], cand)[: int(min(alloc[c], cand.size))])
    ce = np.concatenate(ce_parts) if ce_parts else np.zeros(0, dtype=np.int64)

    n_inh_all = clean.size
    if ce.size and ce.size < n_inh_all:
        n_keep = ce.size
        Mi = M[clean]
        cnt = np.bincount(Mi, minlength=n_comm).astype(float)
        want = cnt / n_inh_all * n_keep
        alloc_i = np.floor(want)
        order = np.argsort(-(want - alloc_i), kind="stable")
        for c in order[: int(n_keep - alloc_i.sum())]:
            alloc_i[c] += 1
        keep = []
        for c in np.unique(Mi):
            cand = clean[Mi == c]
            keep.append(_split_ties_sorted(-dens[cand], cand)[: int(min(alloc_i[c], cand.size))])
        clean = np.sort(np.concatenate(keep))

    pos = np.full(N, -1, dtype=np.int64)
    pos[subset] = np.arange(subset.size)
    return SeedSelection(
        inhibitory_global=clean, excitatory_global=ce,
        inhibitory_local=pos[clean], excitatory_local=pos[ce],
        responder_in_enriched=in_inh, communities=comm, enrichment=T,
        enriched_communities=inh_comm, inh_freq=inh_freq, exc_freq=exc_freq,
        n_inhibitory_before_balance=int(n_inh_all), n_excitatory_pool=int(pool.sum()),
        info={"restarts": R, "n_responders": int(resp_global.size)},
    )
