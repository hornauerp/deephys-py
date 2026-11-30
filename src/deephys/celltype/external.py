"""Transfer of cell-type labels to external units, cut-off inference and label evaluation.

Ports classifyExternalUnits, private/inferExternalCutoff and CellTypeClassifier.evaluateLabels.
The default transfer is inductive: each external unit takes the P(inhibitory) of its nearest
training units (:func:`classify_external_knn`). Label propagation over the joint graph of
training and external units (:func:`classify_external_graph`) stays available; external units
from another preparation often form their own cluster in that graph, reach the training units
through a few of them, and all get about the same probability (decisions.md 24).
Labels: 1 = excitatory, 2 = inhibitory, NaN = unreached / unclassified.
"""

from __future__ import annotations

from typing import Callable

import numpy as np
import scipy.sparse as sp

from deephys.pipeline.rng import make_rng

from .graph import exact_knn


def propagate_labels(G, seed_idx, seed_y, *, max_iter: int = 1000, tol: float = 1e-6):
    """Label propagation with clamped seeds (CellTypeClassifier.propagateLabels).

    ``G``: (N, N) non-negative graph; ``seed_y`` 1 = excitatory, other = inhibitory. Returns
    ``(F, unreached, converged, n_iter)`` with ``F`` (N, 2) = [P(exc) P(inh)] after seed-count
    normalisation.
    """
    G = sp.csr_matrix(G) if sp.issparse(G) else np.asarray(G, float)
    n = G.shape[0]
    rs = np.asarray(G.sum(axis=1)).ravel()
    rs[rs == 0] = 1.0
    W = sp.diags(1.0 / rs) @ G if sp.issparse(G) else G / rs[:, None]
    seed_idx = np.asarray(seed_idx, int).ravel()
    seed_y = np.asarray(seed_y, float).ravel()
    clamp = np.column_stack([seed_y == 1, seed_y != 1]).astype(float)
    F = np.full((n, 2), 0.5)
    F[seed_idx] = clamp
    converged, n_iter = False, 0
    for n_iter in range(1, max_iter + 1):
        Fn = np.asarray(W @ F)
        s = Fn.sum(axis=1)
        s[s == 0] = 1.0
        Fn = Fn / s[:, None]
        Fn[seed_idx] = clamp
        done = np.max(np.abs(Fn - F)) < tol
        F = Fn
        if done:
            converged = True
            break
    unreached = (np.all(np.abs(F - 0.5) < 1e-12, axis=1)) | np.all(F == 0, axis=1)
    unreached[seed_idx] = False
    n_seed = clamp.sum(axis=0)
    if np.all(n_seed > 0) and n_seed[0] != n_seed[1]:
        F = F / n_seed
        s = F.sum(axis=1)
        s[s == 0] = 1.0
        F = F / s[:, None]
    return F, unreached, converged, n_iter


def classify_external_graph(
    G, n_train: int, train_ids, y_train, *, cutoff: float | str = 0.5, max_iter: int = 1000,
    tol: float = 1e-6, min_dbic: float = 10,
) -> dict:
    """Label external units from a joint graph (the core of classifyExternalUnits).

    ``G``: graph over the ``n_train`` training-domain units followed by the external units;
    ``train_ids`` (indices into the first ``n_train``) and ``y_train`` are the seeds.
    ``cutoff``: a number in (0, 1) or "auto" (:func:`infer_external_cutoff` on the external
    P(inhibitory)). Returns dict: labels (n_ext), confidence (n_ext), probability (n_ext, 2),
    cutoff, cutoff_info, n_unreached.
    """
    _check_cutoff(cutoff)
    F, unreached, converged, _ = propagate_labels(G, train_ids, y_train, max_iter=max_iter, tol=tol)
    Fe, ue = F[n_train:], unreached[n_train:]
    return {**_threshold(Fe, ue, cutoff, min_dbic), "converged": converged}


def _check_cutoff(cutoff) -> None:
    auto = isinstance(cutoff, str)
    if auto and cutoff.lower() != "auto":
        raise ValueError('cutoff must be a number in (0, 1) or "auto"')
    if not auto and not 0 < cutoff < 1:
        raise ValueError('cutoff must be a number in (0, 1) or "auto"')


def _threshold(Fe, unreached, cutoff, min_dbic) -> dict:
    """Labels and confidence from [P(exc) P(inh)] per external unit at a fixed or inferred cut-off."""
    p_inh = Fe[:, 1].copy()
    p_inh[unreached] = np.nan
    info = {"method": "fixed", "dBIC": np.nan, "inhibitory_share": np.nan, "bimodal": False}
    if isinstance(cutoff, str):
        cutoff, info = infer_external_cutoff(p_inh, min_dbic)
    labels = np.where(Fe[:, 1] > cutoff, 2.0, 1.0)
    conf = np.where(Fe[:, 1] > cutoff, Fe[:, 1], Fe[:, 0])
    labels[unreached] = np.nan
    conf[unreached] = np.nan
    return {"labels": labels, "confidence": conf, "probability": Fe, "cutoff": float(cutoff),
            "cutoff_info": info, "n_unreached": int(unreached.sum())}


def classify_external(
    X_train, y_train, X_external, graph_fn: Callable[[np.ndarray], object], **kwargs
) -> dict:
    """Label external units from feature rows in the training feature space.

    ``X_train`` (n_train, F) with ``y_train`` (1/2, NaN = not a seed; those units still shape
    the graph), ``X_external`` (n_ext, F), already normalised alike. ``graph_fn`` maps the
    stacked rows to the joint graph (e.g. the kNN graph of the pipeline). Other arguments as
    :func:`classify_external_graph`.
    """
    X_train = np.asarray(X_train, float)
    y = np.asarray(y_train, float).ravel()
    G = graph_fn(np.vstack([X_train, np.asarray(X_external, float)]))
    seeds = np.flatnonzero(~np.isnan(y))
    return classify_external_graph(G, X_train.shape[0], seeds, y[seeds], **kwargs)


def classify_external_knn(
    X_train, p_train, X_external, *, k: int = 50, cutoff: float | str = 0.5, min_dbic: float = 10,
) -> dict:
    """Label external units from their ``k`` nearest training units (the default transfer).

    ``X_train`` (n_train, F) with ``p_train``, the training units' own P(inhibitory) (NaN =
    unclassified, left out), and ``X_external`` (n_ext, F), normalised alike. Each external
    unit gets the mean P(inhibitory) of its ``k`` nearest classified training units, weighted
    by 1 / distance. Unlike propagation over the joint graph, external units pass no
    probability to each other, so external units that reach the training data only through a
    few of them are not pulled to one value. ``cutoff`` and the result as
    :func:`classify_external_graph` (``converged`` is always True).
    """
    _check_cutoff(cutoff)
    X_train = np.asarray(X_train, float)
    p_train = np.asarray(p_train, float).ravel()
    X_external = np.asarray(X_external, float)
    n_ext = X_external.shape[0]
    have = np.isfinite(p_train)
    if not have.any() or n_ext == 0:
        none = np.ones(n_ext, dtype=bool)
        return {**_threshold(np.full((n_ext, 2), np.nan), none,
                             0.5 if isinstance(cutoff, str) else cutoff, min_dbic), "converged": True}
    idx, d = exact_knn(X_train[have], X_external, int(k))
    w = 1.0 / np.maximum(d, 1e-9)
    p = (w * p_train[have][idx]).sum(axis=1) / w.sum(axis=1)
    Fe = np.column_stack([1.0 - p, p])
    return {**_threshold(Fe, np.zeros(n_ext, dtype=bool), cutoff, min_dbic), "converged": True}


def classify_external_units(result, X_external, *, method: str = "knn", k: int | None = None,
                            cutoff: float | str = 0.5, min_dbic: float = 10) -> dict:
    """Label external units with a cell-type result (MATLAB ``classifyExternalUnits``).

    ``result``: the :class:`~deephys.celltype.pipeline.CellTypeResult` of the training data;
    ``X_external``: the external units in its feature space
    (:func:`~deephys.celltype.features.transform_external`). ``method``: ``"knn"`` (default,
    :func:`classify_external_knn`) or ``"propagation"`` (the seeds propagated over the joint
    kNN graph, :func:`classify_external`). ``k``: neighbours, default the pipeline's
    ``n_neighbors``. External rows with non-finite features stay unclassified (NaN). Returns
    the dict of the chosen method with its per-unit entries in the rows of ``X_external``,
    plus ``method`` and ``k``.
    """
    from .graph import knn_graph

    if method not in ("knn", "propagation"):
        raise ValueError('method must be "knn" or "propagation"')
    k = int(result.params.n_neighbors if k is None else k)
    X = np.asarray(result.features.X, float)
    keep = np.isfinite(X).all(axis=1)
    Xe = np.asarray(X_external, float)
    ok = np.isfinite(Xe).all(axis=1)
    if method == "knn":
        p_train = result.units["p_inhibitory"].to_numpy(float)[keep]
        out = classify_external_knn(X[keep], p_train, Xe[ok], k=k, cutoff=cutoff, min_dbic=min_dbic)
    else:
        # Training units: response seeds and, with metadata labels, the labelled units
        role = result.units["seed"].to_numpy()
        y = np.where(np.isin(role, ["inhibitory_seed", "inhibitory_label"]), 2.0,
                     np.where(np.isin(role, ["excitatory_seed", "excitatory_label"]), 1.0, np.nan))
        out = classify_external(X[keep], y[keep], Xe[ok], lambda Z: knn_graph(Z, k), cutoff=cutoff,
                                min_dbic=min_dbic)
    n = Xe.shape[0]
    for key in ("labels", "confidence"):
        full = np.full(n, np.nan)
        full[ok] = out[key]
        out[key] = full
    prob = np.full((n, 2), np.nan)
    prob[ok] = out["probability"]
    out["probability"] = prob
    out["n_unreached"] = int(out["n_unreached"] + (~ok).sum())
    out["method"], out["k"] = method, k
    return out


def _gmm1(x, reg):
    mu = x.mean()
    var = x.var() + reg
    ll = np.sum(-0.5 * np.log(2 * np.pi * var) - (x - mu) ** 2 / (2 * var))
    return mu, var, ll


def _gmm2(x, reg, starts, max_iter=5000, tol=1e-12):
    """Best of EM fits of a two-component 1-D Gaussian mixture (log-likelihood criterion)."""
    n = x.size
    best = None
    for c in starts:
        mu = c.copy()
        d = np.abs(x[:, None] - mu[None, :])
        r = np.zeros((n, 2))
        r[np.arange(n), d.argmin(axis=1)] = 1.0
        ll_old = -np.inf
        for _ in range(max_iter):
            nk = r.sum(axis=0) + 10 * np.finfo(float).eps
            w = nk / n
            mu = (r * x[:, None]).sum(axis=0) / nk
            var = (r * (x[:, None] - mu) ** 2).sum(axis=0) / nk + reg
            lp = np.log(w) - 0.5 * np.log(2 * np.pi * var) - (x[:, None] - mu) ** 2 / (2 * var)
            m = lp.max(axis=1, keepdims=True)
            lse = m[:, 0] + np.log(np.exp(lp - m).sum(axis=1))
            ll = lse.sum()
            r = np.exp(lp - lse[:, None])
            if abs(ll - ll_old) < tol * max(1.0, abs(ll)):
                break
            ll_old = ll
        if best is None or ll > best[0]:
            best = (ll, w, mu, var)
    return best


def infer_external_cutoff(p, min_dbic: float = 10, *, n_starts: int = 20, seed: int = 0):
    """Label-free threshold on external P(inhibitory) (inferExternalCutoff, ``Cutoff="auto"``).

    Two-component Gaussian mixture on logit(p) (variance regularisation 1e-4; best of
    ``n_starts`` k-means++ starts, where MATLAB uses 20 random replicates); the threshold is
    where both components are equally probable. Used only if BIC(1) - BIC(2) >= ``min_dbic``,
    else 0.5. Returns ``(t, info)`` with method, dBIC, inhibitory_share, bimodal.
    """
    p = np.asarray(p, float).ravel()
    p = p[~np.isnan(p)]
    info = {"method": "gmm", "dBIC": np.nan, "inhibitory_share": np.nan, "bimodal": False}
    if p.size < 20:
        info["method"] = "fixed (too few units)"
        return 0.5, info
    pc = np.clip(p, 1e-4, 1 - 1e-4)
    x = np.log(pc / (1 - pc))
    n = x.size
    rng = make_rng(seed, "infer_external_cutoff")
    reg = 1e-4
    starts = []
    for _ in range(n_starts):
        c1 = x[rng.integers(n)]
        d2 = (x - c1) ** 2
        c2 = x[rng.choice(n, p=d2 / d2.sum())] if d2.sum() > 0 else c1
        starts.append(np.array([c1, c2]))
    starts.append(np.quantile(x, [0.25, 0.75]))
    _, _, ll1 = _gmm1(x, 0.0)
    ll2, w, mu, var = _gmm2(x, reg, starts)
    bic1 = -2 * ll1 + 2 * np.log(n)
    bic2 = -2 * ll2 + 5 * np.log(n)
    info["dBIC"] = float(bic1 - bic2)
    hi = int(np.argmax(mu))
    info["inhibitory_share"] = float(w[hi])
    if info["dBIC"] < min_dbic:
        info["method"] = "fixed (scores not bimodal)"
        return 0.5, info
    grid = np.linspace(mu.min(), mu.max(), 2000)
    lp = np.log(w) - 0.5 * np.log(2 * np.pi * var) - (grid[:, None] - mu) ** 2 / (2 * var)
    post_hi = np.exp(lp[:, hi] - np.logaddexp(lp[:, 0], lp[:, 1]))
    k = int(np.argmin(np.abs(post_hi - 0.5)))
    info["bimodal"] = True
    return float(1 / (1 + np.exp(-grid[k]))), info


def evaluate_labels(y_pred, y_true) -> dict:
    """Accuracy and confusion matrix against ground truth (CellTypeClassifier.evaluateLabels).

    NaN in either vector is excluded. Keys as MATLAB: accuracy, confusionMatrix (rows true,
    columns predicted), perClassAccuracy, classLabels, nValid, nExcluded; plus
    balancedAccuracy.
    """
    yp = np.asarray(y_pred, float).ravel()
    yt = np.asarray(y_true, float).ravel()
    if yp.size != yt.size:
        raise ValueError(f"y_pred ({yp.size}) and y_true ({yt.size}) must have the same length")
    valid = ~np.isnan(yp) & ~np.isnan(yt)
    yp, yt = yp[valid], yt[valid]
    cm = np.array([[np.sum((yt == a) & (yp == b)) for b in (1, 2)] for a in (1, 2)], float)
    n_true = cm.sum(axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        per = np.where(n_true > 0, np.diag(cm) / n_true, np.nan)
    return {
        "accuracy": float(np.trace(cm) / max(cm.sum(), 1)),
        "confusionMatrix": cm,
        "perClassAccuracy": per,
        "classLabels": np.array([1, 2]),
        "nValid": int(valid.sum()),
        "nExcluded": int((~valid).sum()),
        "balancedAccuracy": float(np.nanmean(per)) if np.any(~np.isnan(per)) else float("nan"),
    }
