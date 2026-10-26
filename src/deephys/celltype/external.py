"""Transfer of cell-type labels to external units, cut-off inference and label evaluation.

Ports classifyExternalUnits (label propagation over the joint graph of training and external
units), private/inferExternalCutoff and CellTypeClassifier.evaluateLabels. The joint graph is an
input (or built by a caller-supplied ``graph_fn``), so no feature code is needed here.
Labels: 1 = excitatory, 2 = inhibitory, NaN = unreached / unclassified.
"""

from __future__ import annotations

from typing import Callable

import numpy as np
import scipy.sparse as sp

from deephys.pipeline.rng import make_rng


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
    auto = isinstance(cutoff, str)
    if auto and cutoff.lower() != "auto":
        raise ValueError('cutoff must be a number in (0, 1) or "auto"')
    if not auto and not 0 < cutoff < 1:
        raise ValueError('cutoff must be a number in (0, 1) or "auto"')
    F, unreached, converged, _ = propagate_labels(G, train_ids, y_train, max_iter=max_iter, tol=tol)
    Fe, ue = F[n_train:], unreached[n_train:]
    p_inh = Fe[:, 1].copy()
    p_inh[ue] = np.nan
    info = {"method": "fixed", "dBIC": np.nan, "inhibitory_share": np.nan, "bimodal": False}
    if auto:
        cutoff, info = infer_external_cutoff(p_inh, min_dbic)
    labels = np.where(Fe[:, 1] > cutoff, 2.0, 1.0)
    conf = np.where(Fe[:, 1] > cutoff, Fe[:, 1], Fe[:, 0])
    labels[ue] = np.nan
    conf[ue] = np.nan
    return {"labels": labels, "confidence": conf, "probability": Fe, "cutoff": float(cutoff),
            "cutoff_info": info, "n_unreached": int(ue.sum()), "converged": converged}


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
