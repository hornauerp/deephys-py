"""Dimensionality reduction on plain feature tables (port of MATLAB DeePhys ``DimReducer``).

``reduce(X, method="UMAP" | "PCA" | "tSNE", ...)`` normalises the features as
``MLUtils.normalizeAll`` does (median imputation, per-group z-score when ``norm_groups`` is given,
global z-score, clipping at +-5, max-abs scaling, columns that stay NaN dropped) and embeds the
rows. The normalisation is fitted on all rows: this is an exploratory embedding, not a model
input, so there is no train / test split.

Methods
-------
``PCA``   SVD of the centred matrix. Component signs follow MATLAB ``pca``: the entry with the
          largest magnitude of every loading vector is positive (first index on ties). At most
          ``min(N - 1, F)`` components exist; more requested dimensions are clamped with a warning.
``tSNE``  ``sklearn.manifold.TSNE`` with the MATLAB ``tsne`` settings: Euclidean distance,
          random initialisation (1e-4 scale), learning rate 500, early exaggeration 4,
          1000 iterations; exact algorithm for N <= 2000 or more than 3 dimensions, Barnes-Hut
          (theta 0.5) otherwise.
``UMAP``  ``umap-learn`` (optional dependency) with ``n_neighbors``, ``min_dist`` and ``spread``
          as DimReducer. The MATLAB ``run_umap`` is a different implementation, so embeddings
          are equivalent in structure but not numerically identical; ``graph`` is umap-learn's
          fuzzy simplicial set (``graph_``) instead of MATLAB's ``search_graph``.

Auto parameters (resolved once N is known): ``n_neighbors = round(sqrt(N))`` clamped to
[5, 200] and then to N - 1; ``perplexity = round(N / 3)`` clamped to [5, 50] and (N - 1) / 3.
"""

from __future__ import annotations

import logging
import warnings
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

log = logging.getLogger(__name__)

__all__ = [
    "DimReduction",
    "normalize_features",
    "pca_scores",
    "reduce",
    "resolve_n_neighbors",
    "resolve_perplexity",
]

_METHODS = {"umap": "UMAP", "pca": "PCA", "tsne": "tSNE"}


@dataclass
class DimReduction:
    """Result of :func:`reduce` (``DimReductionResult``).

    ``embedding`` is (N, n_dims); ``row_ids`` identifies its rows (the index of the input table).
    ``feature_names`` are the columns that survived normalisation. ``explained_variance_ratio``
    and ``components`` (loadings, features x components) are set for PCA only (MATLAB's
    ``explained`` is this ratio in percent); ``graph`` (sparse N x N fuzzy graph) for UMAP only.
    ``normalized`` is the normalised input matrix.
    """

    embedding: np.ndarray
    method: str
    params: dict[str, Any]
    row_ids: np.ndarray
    feature_names: list[str]
    explained_variance_ratio: np.ndarray | None = None
    components: np.ndarray | None = None
    graph: Any = None
    normalized: np.ndarray | None = field(default=None, repr=False)

    def to_frame(self) -> pd.DataFrame:
        """Embedding as a DataFrame (columns ``<METHOD>1..``) indexed by ``row_ids``."""
        cols = [f"{self.method}{i + 1}" for i in range(self.embedding.shape[1])]
        return pd.DataFrame(self.embedding, index=self.row_ids, columns=cols)


# ------------------------------------------------------------------ helpers


def resolve_n_neighbors(value: int | str, n: int) -> int:
    """``resolveNNeighbors``: "auto" = round(sqrt(N)); clamp to [5, 200], then to N - 1."""
    k = round(np.sqrt(n)) if isinstance(value, str) else int(round(float(value)))
    k = min(max(5, min(k, 200)), n - 1)
    if k < 2:
        warnings.warn(f"N={n} is too small for a meaningful UMAP embedding (n_neighbors={k}).",
                      stacklevel=3)
    return int(k)


def resolve_perplexity(value: int | str, n: int) -> int:
    """``resolvePerplexity``: "auto" = round(N / 3); clamp to [5, min(50, floor((N - 1) / 3))]."""
    p = round(n / 3) if isinstance(value, str) else int(round(float(value)))
    return int(max(5, min(p, min(50, (n - 1) // 3))))


def normalize_features(X: np.ndarray, norm_groups: Any = None,
                       names: list[str] | None = None) -> tuple[np.ndarray, list[str]]:
    """``MLUtils.normalizeAll``: impute NaN, normalise all rows, drop columns that stay NaN.

    NaN are replaced by the column median (0 for all-NaN columns). With ``norm_groups`` the
    ``group_then_global`` pipeline is used (per-group z-score, global z-score, clip, max-abs),
    otherwise ``global_only``.
    """
    import sklearn

    from .normalize import make_normalization

    mat = np.array(X, dtype=float, copy=True)
    names = list(names) if names is not None else [f"F{i + 1}" for i in range(mat.shape[1])]
    all_nan = np.zeros(mat.shape[1], bool)
    for j in range(mat.shape[1]):
        miss = np.isnan(mat[:, j])
        if miss.any():
            all_nan[j] = bool(miss.all())
            mat[miss, j] = 0.0 if miss.all() else np.median(mat[~miss, j])
    if all_nan.any():
        log.warning("%d feature column(s) are entirely NaN and were imputed with 0.", all_nan.sum())
    if norm_groups is not None:
        groups = np.asarray(norm_groups).ravel()
        if len(groups) != len(mat):
            raise ValueError(f"norm_groups has {len(groups)} entries for {len(mat)} rows")
        with sklearn.config_context(enable_metadata_routing=True):
            out = make_normalization("group_then_global").fit_transform(mat, groups=groups)
    else:
        out = make_normalization("global_only").fit_transform(mat)
    bad = np.isnan(out).any(axis=0)
    return out[:, ~bad], [n for n, b in zip(names, bad) if not b]


def pca_scores(X: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """MATLAB ``pca`` (SVD algorithm): ``(score, coeff, latent)``.

    Columns are centred, not scaled; there are ``min(N - 1, F)`` components and every loading
    vector has its largest-magnitude entry positive.
    """
    X = np.asarray(X, float)
    n, p = X.shape
    Xc = X - X.mean(axis=0)
    _, s, Vt = np.linalg.svd(Xc, full_matrices=False)
    d = min(n - 1, p)
    coeff = Vt.T[:, :d]
    latent = s[:d] ** 2 / (n - 1)
    sign = np.sign(coeff[np.argmax(np.abs(coeff), axis=0), np.arange(d)])
    sign[sign == 0] = 1.0
    coeff = coeff * sign
    return Xc @ coeff, coeff, latent


# ------------------------------------------------------------------- reduce


def reduce(
    X: Any,
    method: str = "UMAP",
    n_dims: int = 2,
    n_neighbors: int | str = "auto",
    perplexity: int | str = "auto",
    min_dist: float = 0.1,
    spread: float = 1.0,
    norm_groups: Any = None,
    seed: int | None = 0,
    n_jobs: int = 1,
    normalize: bool = True,
    row_ids: Any = None,
) -> DimReduction:
    """Embed the rows of the feature table ``X`` (``DimReducer.reduce``).

    Defaults are DimReducer's (``Method`` UMAP, ``NDims`` 2, ``NNeighbors`` / ``Perplexity``
    "auto", ``MinDist`` 0.1, ``Spread`` 1.0). ``norm_groups`` gives one label per row for the
    per-group z-score. ``seed`` replaces MATLAB's optional ``Seed`` (default there: unseeded;
    here 0 so results are reproducible; ``None`` leaves the generators unseeded). UMAP is only
    deterministic for a fixed seed (umap-learn then runs single-threaded). ``normalize=False``
    embeds ``X`` as given (it must then be finite). ``row_ids`` default to the DataFrame index.
    """
    key = _METHODS.get(str(method).lower())
    if key is None:
        raise ValueError(f"Unknown method {method!r}. Use UMAP, PCA, or tSNE.")
    if isinstance(X, pd.DataFrame):
        names = [str(c) for c in X.columns]
        ids = X.index.to_numpy() if row_ids is None else np.asarray(row_ids)
        mat = X.to_numpy(dtype=float)
    else:
        mat = np.asarray(X, float)
        names = None
        ids = np.arange(len(mat)) if row_ids is None else np.asarray(row_ids)
    if normalize:
        data, names = normalize_features(mat, norm_groups, names)
    else:
        data, names = mat, names or [f"F{i + 1}" for i in range(mat.shape[1])]
    n = data.shape[0]
    if data.shape[1] == 0 or n < 2:
        raise ValueError("Need at least two rows and one usable feature to reduce.")
    nn = resolve_n_neighbors(n_neighbors, n)
    perp = resolve_perplexity(perplexity, n)

    explained = components = graph = None
    if key == "PCA":
        score, coeff, latent = pca_scores(data)
        if n_dims > score.shape[1]:
            warnings.warn(f"n_dims={n_dims} exceeds the {score.shape[1]} available PCA components "
                          f"for N={n} observations. Clamping.", stacklevel=2)
            n_dims = score.shape[1]
        emb = score[:, :n_dims]
        explained = latent / latent.sum() if latent.sum() > 0 else np.zeros_like(latent)
        components = coeff
    elif key == "tSNE":
        from sklearn.manifold import TSNE

        algo = "exact" if (n <= 2000 or n_dims > 3) else "barnes_hut"
        # MATLAB tsne: Euclidean, random init, learning rate 500, exaggeration 4, 1000 iterations.
        emb = TSNE(n_components=n_dims, perplexity=perp, method=algo, metric="euclidean",
                   init="random", learning_rate=500.0, early_exaggeration=4.0, max_iter=1000,
                   angle=0.5, random_state=seed, n_jobs=n_jobs).fit_transform(data)
    else:
        try:
            import umap
        except ImportError as e:  # pragma: no cover - depends on the environment
            raise ImportError("UMAP needs the optional dependency umap-learn "
                              "(install the 'plots' extra or umap-learn).") from e
        model = umap.UMAP(n_components=n_dims, n_neighbors=nn, min_dist=min_dist, spread=spread,
                          metric="euclidean", random_state=seed)
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message=".*n_jobs.*")
            emb = model.fit_transform(data)
        graph = model.graph_
    log.info("%s: %d rows, %d features, %d dims", key, n, data.shape[1], emb.shape[1])
    params = {"n_dims": int(emb.shape[1]), "n_neighbors": nn, "perplexity": perp,
              "min_dist": min_dist, "spread": spread, "seed": seed}
    return DimReduction(np.asarray(emb, float), key, params, ids, names, explained, components,
                        graph, data)
