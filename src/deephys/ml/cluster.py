"""Single-cell clustering (port of the legacy MATLAB ``RecordingGroup`` clustering).

Sources: ``clusterByFeatures`` (clustering of units / recordings / cultures on raw features, a
PCA / UMAP embedding or the UMAP graph), ``calculateClusterPurity``, ``plot_cluster_proportions``
(the relative counts only), ``assignUnitClusterIdx`` with ``MEArecording.calculateClusterSingleCellFeatures``
(per-recording, per-cluster averaged unit features) and ``classifyClusteredUnits`` (the clustered
features feed the phenotype classifiers through ``useClustered``).

Labels are 0-based consecutive integers, numbered by first appearance.

Methods and MATLAB equivalents
------------------------------
``kmeans``        ``kmeans(x, k)``: k-means++, squared Euclidean, one replicate, 100 iterations.
``hierarchical``  ``clusterdata(x, k)``: single linkage on Euclidean distances, cut at ``k``
                  clusters (``maxclust``). MATLAB treats ``clusterdata(x, 1)`` as an
                  inconsistency cutoff, not as one cluster; here ``k = 1`` is one cluster.
``spectral``      ``spectralcluster(x, k)``: kNN similarity graph with
                  ``ceil(log(N))`` neighbours joined by union, weights ``exp(-d^2)``, random-walk
                  Laplacian, k-means on the ``k`` smallest eigenvectors (5 replicates).
``gmm``           ``cluster(fitgmdist(x, k), x)``: full covariances, k-means++ initialisation,
                  100 iterations. A covariance floor of 1e-6 is added (MATLAB: none).
``louvain``       ``community_louvain(graph, resolution)`` (a single randomised run).
``leiden``        Leiden on the same graph (best modularity of ``restarts`` runs); a faster
                  alternative that handles large graphs. Not in MATLAB.

Automatic cluster number: ``evalclusters(x, fun, "silhouette", "KList", 1:10)``, i.e. the k with
the highest mean silhouette (squared Euclidean distance, singletons score 1). k = 1 has no
silhouette (NaN), so it is never selected. MATLAB's undefined behaviour for Louvain without
``N_clust`` is replaced by a plain run at ``resolution``.
"""

from __future__ import annotations

import logging
import warnings
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
import scipy.sparse as sp

log = logging.getLogger(__name__)

__all__ = [
    "ClusterResult",
    "cluster",
    "cluster_proportions",
    "cluster_purity",
    "clustered_unit_features",
    "resolution_for_n_clusters",
    "silhouette_criterion",
]

METHODS = ("kmeans", "hierarchical", "spectral", "gmm", "louvain", "leiden")
GRAPH_METHODS = ("louvain", "leiden")


@dataclass
class ClusterResult:
    """Labels (0-based) and diagnostics of :func:`cluster`.

    ``criterion`` holds the mean silhouette for each k in ``k_list`` when the number of clusters
    was selected automatically (NaN where undefined). ``resolution`` is the resolution used by a
    graph method; ``modularity`` the objective of the graph partition.
    """

    labels: np.ndarray
    n_clusters: int
    method: str
    k_list: list[int] | None = None
    criterion: np.ndarray | None = None
    resolution: float | None = None
    modularity: float | None = None
    params: dict[str, Any] = field(default_factory=dict)


# --------------------------------------------------------------- utilities


def _relabel(labels: np.ndarray) -> np.ndarray:
    """Consecutive 0-based integers in order of first appearance."""
    codes, _ = pd.factorize(np.asarray(labels))
    return codes.astype(int)


def silhouette_criterion(X: np.ndarray, labelings: Sequence[np.ndarray], chunk: int = 512) -> np.ndarray:
    """Mean silhouette of each labelling (``silhouette`` with squared Euclidean distance).

    A point in a singleton cluster scores 1; a labelling with a single cluster gives NaN.
    Distances are computed in row chunks so memory stays O(chunk x N).
    """
    from scipy.spatial.distance import cdist

    X = np.asarray(X, float)
    n = len(X)
    codes, counts, onehots = [], [], []
    for lab in labelings:
        c = _relabel(lab)
        k = c.max() + 1
        codes.append(c)
        counts.append(np.bincount(c, minlength=k).astype(float))
        onehots.append(sp.csr_matrix((np.ones(n), (np.arange(n), c)), shape=(n, k)))
    totals = [np.zeros(n) for _ in labelings]
    for start in range(0, n, chunk):
        D = cdist(X[start:start + chunk], X, "sqeuclidean")
        rows = np.arange(start, min(start + chunk, n))
        for i, (c, cnt, oh) in enumerate(zip(codes, counts, onehots)):
            if len(cnt) < 2:
                totals[i][rows] = np.nan
                continue
            sums = np.asarray(oh.T.dot(D.T).T)  # (chunk, k): summed distance to each cluster
            own = c[rows]
            own_n = cnt[own]
            with np.errstate(invalid="ignore", divide="ignore"):
                a = sums[np.arange(len(rows)), own] / (own_n - 1)
                mean_to = sums / cnt
            mean_to[np.arange(len(rows)), own] = np.inf
            b = mean_to.min(axis=1)
            with np.errstate(invalid="ignore", divide="ignore"):
                s = (b - a) / np.maximum(a, b)
            s[own_n == 1] = 1.0
            totals[i][rows] = s
    return np.array([t.mean() for t in totals])


def _graph_matrix(graph: Any) -> np.ndarray:
    G = graph.toarray() if sp.issparse(graph) else np.asarray(graph, float)
    if G.ndim != 2 or G.shape[0] != G.shape[1]:
        raise ValueError("graph must be a square adjacency matrix")
    return G


def _run_graph(graph: Any, method: str, resolution: float, seed: int, restarts: int):
    if method == "louvain":
        from deephys.graph.bct import community_louvain

        G = _graph_matrix(graph)
        if len(G) > 5000:
            log.warning("Dense Louvain on %d nodes is slow and memory hungry; consider 'leiden'.", len(G))
        lab, q = community_louvain(G, gamma=resolution, rng=seed)
        return _relabel(lab), q
    from deephys.celltype.seeds import leiden_communities

    res = leiden_communities(graph, resolution=resolution, restarts=restarts, seed=seed)
    return _relabel(res.labels), float(res.modularity)


def resolution_for_n_clusters(
    graph: Any, n_clusters: int, method: str = "louvain", start: float = 0.9, step: float = 0.01,
    max_steps: int = 500, seed: int = 0, restarts: int = 10,
) -> tuple[np.ndarray, float]:
    """Raise the resolution from ``start`` in ``step``s until a graph method finds ``n_clusters``.

    As the loop of ``calculateClusterPurity`` (start 0.9, step 0.01, run until the number of
    clusters reaches the target). Fails if the count jumps over the target or ``max_steps`` is
    exhausted. Returns ``(labels, resolution)``; the seed advances with every step.
    """
    res = start
    for i in range(max_steps):
        labels, _ = _run_graph(graph, method, res, seed + i, restarts)
        k = labels.max() + 1
        if k == n_clusters:
            return labels, res
        if k > n_clusters:
            raise ValueError(f"Could not find a resolution giving {n_clusters} clusters "
                             f"(got {k} at resolution {res:.2f}).")
        res += step
    raise ValueError(f"No resolution up to {res:.2f} gives {n_clusters} clusters.")


def _spectral_labels(X: np.ndarray, k: int, seed: int) -> np.ndarray:
    """``spectralcluster(X, k)`` with MATLAB's defaults (see module docstring)."""
    from scipy.sparse.linalg import eigsh
    from sklearn.cluster import KMeans
    from sklearn.neighbors import NearestNeighbors

    n = len(X)
    if k > n:
        raise ValueError("More clusters than observations")
    num_n = max(int(np.ceil(np.log(n))), 1)
    nn = NearestNeighbors(n_neighbors=min(num_n + 1, n)).fit(X)
    dist, idx = nn.kneighbors(X)
    rows = np.repeat(np.arange(n), idx.shape[1])
    w = np.exp(-(dist.ravel() ** 2))
    S = sp.csr_matrix((w, (rows, idx.ravel())), shape=(n, n))
    S.setdiag(0)
    S.eliminate_zeros()
    S = S.maximum(S.T)  # 'complete' kNN graph: neighbour of either point
    deg = np.asarray(S.sum(axis=1)).ravel()
    inv_sqrt = np.where(deg > n * np.finfo(float).eps * max(deg.max(), 1.0), 1 / np.sqrt(np.maximum(deg, 1e-300)), 0.0)
    M = sp.diags(inv_sqrt) @ S @ sp.diags(inv_sqrt)
    if n <= 1000 or k >= n - 1:
        vals, vecs = np.linalg.eigh(M.toarray())
        vecs = vecs[:, np.argsort(vals)[::-1][:k]]
    else:
        vals, vecs = eigsh(M, k=k, which="LA", v0=np.random.default_rng(seed).normal(size=n))
    V = vecs * inv_sqrt[:, None]  # eigenvectors of D^-1 S (random-walk Laplacian)
    norm = np.linalg.norm(V, axis=0)
    V = V / np.where(norm > 0, norm, 1.0)
    return KMeans(k, init="k-means++", n_init=5, random_state=seed).fit_predict(V)


def _make_fit(method: str, X: np.ndarray, seed: int) -> Callable[[int], np.ndarray]:
    """Function k -> labels for a feature-space method."""
    if method == "kmeans":
        from sklearn.cluster import KMeans

        return lambda k: KMeans(k, init="k-means++", n_init=1, max_iter=100,
                                random_state=seed).fit_predict(X)
    if method == "hierarchical":
        from scipy.cluster.hierarchy import fcluster, linkage

        Z = linkage(X, method="single", metric="euclidean") if len(X) > 1 else None

        def fit(k: int) -> np.ndarray:
            return np.zeros(len(X), int) if k <= 1 else fcluster(Z, k, criterion="maxclust") - 1
        return fit
    if method == "spectral":
        return lambda k: np.zeros(len(X), int) if k <= 1 else _spectral_labels(X, k, seed)
    if method == "gmm":
        from sklearn.exceptions import ConvergenceWarning
        from sklearn.mixture import GaussianMixture

        if X.shape[0] <= X.shape[1]:
            raise ValueError("GMM needs more samples than variables")
        def fit(k: int) -> np.ndarray:
            gm = GaussianMixture(k, covariance_type="full", init_params="k-means++", n_init=1,
                                 max_iter=100, tol=1e-6 / len(X), reg_covar=1e-6, random_state=seed)
            with warnings.catch_warnings():  # MATLAB fitgmdist only reports, like this
                warnings.simplefilter("ignore", ConvergenceWarning)
                labels = gm.fit_predict(X)
            if not gm.converged_:
                log.info("GMM with k=%d did not converge in 100 iterations", k)
            return labels
        return fit
    raise ValueError(f"Unknown method {method!r}; use one of {METHODS}")


# ----------------------------------------------------------------- cluster


def cluster(
    X: Any = None,
    method: str = "kmeans",
    n_clusters: int | None = None,
    resolution: float | None = None,
    graph: Any = None,
    seed: int = 0,
    k_list: Sequence[int] = tuple(range(1, 11)),
    restarts: int = 10,
) -> ClusterResult:
    """Cluster rows (``RecordingGroup.clusterByFeatures``).

    ``X`` is a feature matrix, an embedding or a :class:`~deephys.ml.reduce.DimReduction`
    (its embedding and, for UMAP, its graph are used). Feature-space methods (``kmeans``,
    ``hierarchical``, ``spectral``, ``gmm``) take ``n_clusters``; ``None`` selects it by the
    silhouette over ``k_list`` (MATLAB ``evalclusters``). Graph methods (``louvain``, ``leiden``)
    need ``graph`` (the UMAP fuzzy graph) and a ``resolution`` (default 1; MATLAB passes
    ``N_clust`` as resolution). With ``n_clusters`` they scan the resolution upwards from 0.9
    as ``calculateClusterPurity`` does. ``seed`` fixes all randomised steps.
    """
    method = method.lower()
    if method not in METHODS:
        raise ValueError(f"Unknown method {method!r}; use one of {METHODS}")
    if hasattr(X, "embedding"):  # DimReduction
        graph = graph if graph is not None else X.graph
        X = X.embedding
    if method in GRAPH_METHODS:
        if graph is None:
            raise ValueError("Graph methods need the UMAP graph (reduce with method 'UMAP')")
        if n_clusters is not None:
            if resolution is not None:
                raise ValueError("Give either n_clusters or resolution for graph methods")
            labels, res = resolution_for_n_clusters(graph, n_clusters, method, seed=seed,
                                                    restarts=restarts)
            return ClusterResult(labels, int(labels.max()) + 1, method, resolution=res)
        res = 1.0 if resolution is None else float(resolution)
        labels, q = _run_graph(graph, method, res, seed, restarts)
        return ClusterResult(labels, int(labels.max()) + 1, method, resolution=res,
                             modularity=q)
    if X is None:
        raise ValueError("X is required for feature-space methods")
    X = np.asarray(X, float)
    if X.ndim == 1:
        X = X[:, None]
    if not np.isfinite(X).all():
        raise ValueError("X contains NaN or Inf")
    fit = _make_fit(method, X, seed)
    if n_clusters is not None:
        labels = _relabel(fit(int(n_clusters)))
        return ClusterResult(labels, int(labels.max()) + 1, method)
    ks = [k for k in k_list if k <= len(X) - 1] or [1]
    labelings = [fit(k) for k in ks]
    crit = silhouette_criterion(X, labelings)
    if np.isnan(crit).all():
        raise ValueError("No number of clusters has a defined silhouette")
    best = int(np.nanargmax(crit))  # first maximum, as evalclusters
    labels = _relabel(labelings[best])
    return ClusterResult(labels, int(labels.max()) + 1, method, k_list=ks, criterion=crit)


# --------------------------------------------------------- summaries


def cluster_purity(labels: Any, ground_truth: Any) -> float:
    """Purity of a clustering (``calculateClusterPurity``).

    The confusion matrix has the ground-truth classes in rows and the clusters in columns;
    purity is the sum of the column maxima divided by the number of rows.
    """
    labels = np.asarray(labels).ravel()
    truth = np.asarray(ground_truth).ravel()
    if len(labels) != len(truth) or len(labels) == 0:
        raise ValueError("labels and ground_truth must be non-empty and equally long")
    cm = pd.crosstab(pd.Series(truth), pd.Series(labels)).to_numpy()
    return float(cm.max(axis=0).sum() / len(labels))


def cluster_proportions(labels: Any, group_ids: Any, n_clusters: int | None = None) -> pd.DataFrame:
    """Relative cluster sizes per recording / culture (``plot_cluster_proportions``).

    Rows are the sorted unique ``group_ids``, columns the clusters ``0..n_clusters-1`` (default
    ``max(labels) + 1``); empty clusters count 0 and every row sums to 1. Rows with a negative or
    missing label are ignored. The MATLAB bins (``histcounts`` with ``BinLimits``) do not
    align with integer cluster ids; the intended per-cluster counts are returned.
    """
    lab = pd.Series(np.asarray(labels).ravel(), dtype=float)
    grp = pd.Series(np.asarray(group_ids).ravel())
    if len(lab) != len(grp):
        raise ValueError("labels and group_ids must be equally long")
    ok = lab.notna() & (lab >= 0)
    k = int(lab[ok].max()) + 1 if n_clusters is None else int(n_clusters)
    counts = pd.crosstab(grp[ok], lab[ok].astype(int)).reindex(columns=range(k), fill_value=0)
    counts = counts.reindex(sorted(grp.unique()), fill_value=0)
    counts.index.name, counts.columns.name = None, None
    return counts.div(counts.sum(axis=1), axis=0)


def clustered_unit_features(
    unit_table: pd.DataFrame,
    labels: Any,
    feature_columns: Sequence[str],
    group_column: str = "recording_id",
    agg: str | Callable = "mean",
    n_clusters: int | None = None,
    group_ids: Sequence[Any] | None = None,
) -> pd.DataFrame:
    """Unit features aggregated per group and cluster (``calculateClusterSingleCellFeatures``).

    One row per group (``group_ids`` or the groups of ``unit_table`` in order of appearance),
    columns ``<feature>_C<k>`` for every cluster ``k`` (cluster-major, as MATLAB concatenates
    the clusters; ``k`` is the 0-based label) and ``NumUnitClusters``. ``agg`` is ``"mean"``
    (MATLAB: mean ignoring NaN; its optional outlier removal is not applied) or ``"median"``.
    A cluster without units in a group is filled with zeros, as MATLAB does; a cluster whose
    values are all missing stays NaN. ``NumUnitClusters`` is ``n_clusters`` (default
    ``max(labels) + 1`` over all units, as ``assignUnitClusterIdx``).
    """
    lab = np.asarray(labels, float).ravel()
    if len(lab) != len(unit_table):
        raise ValueError("labels must have one entry per unit-table row")
    feats = list(feature_columns)
    valid = np.isfinite(lab) & (lab >= 0)
    k = int(lab[valid].max()) + 1 if n_clusters is None else int(n_clusters)
    df = unit_table[[group_column, *feats]].copy()
    df["_cluster"] = lab
    df = df[valid]
    df["_cluster"] = df["_cluster"].astype(int)
    groups = pd.Index(unit_table[group_column].drop_duplicates() if group_ids is None else group_ids)
    stat = df.groupby([group_column, "_cluster"])[feats].agg(agg)
    size = df.groupby([group_column, "_cluster"]).size()
    full = pd.MultiIndex.from_product([groups, range(k)], names=[group_column, "_cluster"])
    stat = stat.reindex(full)
    empty = size.reindex(full, fill_value=0).to_numpy() == 0
    stat[empty] = 0.0
    blocks = []
    for c in range(k):
        b = stat.xs(c, level="_cluster")
        b.columns = [f"{f}_C{c}" for f in feats]
        blocks.append(b)
    out = pd.concat(blocks, axis=1) if blocks else pd.DataFrame(index=groups)
    out.index.name = group_column
    out["NumUnitClusters"] = k
    return out
