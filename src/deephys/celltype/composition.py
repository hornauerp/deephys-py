"""Cell-type composition per culture, confident labels and spike-count reliability.

Ports estimateComposition / estimateClassComposition / adjustClassPrior / confidentLabels /
selectConfident / spikeCountReliability of the MATLAB CellTypeClassifier. Inputs are arrays;
rows are neurons (labels 1 = excitatory, 2 = inhibitory, NaN = unclassified).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Sequence

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold

from deephys.pipeline.rng import int_seed, make_rng

_REALMIN = np.finfo(float).tiny


def adjust_class_prior(
    p, train_prior: float, *, tol: float = 1e-6, max_iter: int = 500, init: float = 0.5
) -> tuple[float, np.ndarray, int]:
    """EM re-estimate of a group's positive fraction under prior shift (Saerens et al. 2002).

    ``p``: calibrated P(positive) at class fraction ``train_prior``. Returns the estimated
    fraction ``q``, the adjusted posteriors and the iterations used. Empty ``p`` gives NaN.
    """
    p = np.asarray(p, float).ravel()
    if not 0 < train_prior < 1:
        raise ValueError("train_prior must be in (0, 1)")
    if p.size and (p.min() < 0 or p.max() > 1):
        raise ValueError("p must lie in [0, 1]")
    q, post, n_iter = float(init), p.copy(), 0
    if p.size == 0:
        return float("nan"), post, 0
    for n_iter in range(1, max_iter + 1):
        post = _posterior(p, q, train_prior)
        q_new = float(post.mean())
        if abs(q_new - q) < tol:
            q = q_new
            break
        q = q_new
    return q, post, n_iter


def _posterior(p, q, train_prior):
    w1 = q / train_prior * p
    w0 = (1 - q) / (1 - train_prior) * (1 - p)
    return w1 / np.maximum(w1 + w0, _REALMIN)


@dataclass
class CompositionModel:
    """PCA (``coeff``, ``mu``) and ridge logistic classifier; scores new feature rows."""

    coeff: np.ndarray
    mu: np.ndarray
    classifier: LogisticRegression

    def score(self, X) -> np.ndarray:
        """P(inhibitory) at the training prior for normalised feature rows ``X``."""
        Z = (np.asarray(X, float) - self.mu) @ self.coeff
        return self.classifier.predict_proba(Z)[:, 1]


def _fit_logistic(Z, y, lam) -> LogisticRegression:
    # fitclinear objective mean(loss) + lam/2 |b|^2  <=>  C = 1 / (n lam)
    c = 1.0 / (len(y) * lam)
    return LogisticRegression(C=c, tol=1e-10, max_iter=10000).fit(Z, y)


def estimate_class_composition(
    Z,
    train_rows,
    y,
    groups,
    *,
    n_folds: int = 5,
    n_boot: int = 200,
    lam: float | None = None,
    seed: int = 1,
    known_labels=None,
) -> tuple[pd.DataFrame, np.ndarray, np.ndarray, LogisticRegression]:
    """Per-group positive fraction and per-unit posterior (estimateClassComposition).

    Ridge logistic regression on the training rows (``y`` 1/2, 2 = positive; out-of-fold
    probabilities for them, folds by group), then per group the EM prior adjustment with a
    bootstrap interval. ``known_labels`` (N, NaN = unknown) marks units counted with their
    label instead of entering the EM. Returns ``(table, post, p, model)``.
    """
    Z = np.asarray(Z, float)
    n = Z.shape[0]
    train_rows = np.asarray(train_rows)
    if train_rows.dtype == bool:
        train_rows = np.flatnonzero(train_rows)
    train_rows = train_rows.astype(int).ravel()
    yb = np.asarray(y, float).ravel() == 2
    if train_rows.size != yb.size:
        raise ValueError("train_rows and y must have the same length")
    if not (yb.any() and (~yb).any()):
        raise ValueError("Training labels need both classes")
    groups = np.asarray(groups).astype(str).ravel()
    lam = 1.0 / train_rows.size if lam is None else float(lam)
    rng = make_rng(seed, "composition")

    mdl_all = _fit_logistic(Z[train_rows], yb, lam)
    p = mdl_all.predict_proba(Z)[:, 1]

    # folds by group: culture mates would otherwise inform each other's probabilities
    gnames, gi = np.unique(groups[train_rows], return_inverse=True)
    fold = np.zeros(train_rows.size, int)
    if len(gnames) >= 2:
        k = min(n_folds, len(gnames))
        fold = (rng.permutation(len(gnames)) % k + 1)[gi]
    else:
        k = min(n_folds, int(yb.sum()), int((~yb).sum()))
        if k >= 2:
            skf = StratifiedKFold(k, shuffle=True, random_state=int_seed(seed, "composition", "cv"))
            for f, (_, te) in enumerate(skf.split(np.zeros(yb.size), yb), start=1):
                fold[te] = f
    for f in range(1, fold.max() + 1):
        te = fold == f
        tr = ~te
        if not yb[tr].any() or yb[tr].all():
            continue
        mdl = _fit_logistic(Z[train_rows[tr]], yb[tr], lam)
        p[train_rows[te]] = mdl.predict_proba(Z[train_rows[te]])[:, 1]
    pi_tr = float(yb.mean())

    known = np.full(n, np.nan)
    if known_labels is not None and np.size(known_labels):
        known = np.asarray(known_labels, float).ravel()
    names, G = np.unique(groups, return_inverse=True)
    ng = len(names)
    frac, lo, hi, counted, meanp = (np.full(ng, np.nan) for _ in range(5))
    n_units = np.zeros(ng, int)
    post = np.full(n, np.nan)
    for g in range(ng):
        rows = np.flatnonzero(G == g)
        is_known = ~np.isnan(known[rows])
        est = rows[~is_known]
        k_pos = int((known[rows[is_known]] == 2).sum())
        pg = p[est]
        q = adjust_class_prior(pg, pi_tr)[0] if est.size else 0.0
        post[rows] = _posterior(p[rows], q, pi_tr)
        # Known units are counted with their label in the fraction, so their identity is
        # that label too. MATLAB applies the prior of the other units to them, which can flip
        # seeds when the seeds hold most of a culture's positives.
        post[rows[is_known]] = (known[rows[is_known]] == 2).astype(float)

        def combine(qq):
            return (est.size * qq + k_pos) / rows.size

        frac[g] = combine(q)
        boot = np.full(n_boot, frac[g])
        if est.size:
            for b in range(n_boot):
                boot[b] = combine(adjust_class_prior(pg[rng.integers(0, pg.size, pg.size)], pi_tr)[0])
        lo[g], hi[g] = np.percentile(boot, [2.5, 97.5], method="hazen")
        counted[g] = ((pg > 0.5).sum() + k_pos) / rows.size
        meanp[g] = (pg.sum() + k_pos) / rows.size
        n_units[g] = rows.size
    table = pd.DataFrame(
        {"Group": names, "NUnits": n_units, "Fraction": frac, "CILow": lo, "CIHigh": hi,
         "Counted": counted, "MeanProbability": meanp}
    )
    return table, post, p, mdl_all


@dataclass
class Composition:
    """Result of :func:`estimate_composition` (rows as the input)."""

    table: pd.DataFrame
    probability: np.ndarray  # adjusted P(inhibitory)
    raw_probability: np.ndarray  # at the training prior
    labels: np.ndarray  # 1 / 2 (probability > 0.5)
    n_spikes: np.ndarray | None
    train_prior: float
    n_components: int
    training: str
    n_train: int
    model: CompositionModel = field(repr=False)


def estimate_composition(
    X,
    groups,
    train_idx,
    y_train,
    *,
    n_components: int = 30,
    n_folds: int = 5,
    n_boot: int = 200,
    lam: float | None = None,
    seed: int = 1,
    seeds_are_known: bool = True,
    n_spikes=None,
) -> Composition:
    """Inhibitory fraction per culture and identity per unit (estimateComposition).

    ``X``: normalised feature matrix (non-finite entries set to 0), ``groups``: culture per row,
    ``train_idx`` / ``y_train``: training rows and labels. ``seeds_are_known=True`` (graph
    seeds, a balanced typical subset) counts them with their label outside the EM; ``False``
    (every labelled unit of pure cultures) lets them enter the EM like any unit.
    """
    X = np.array(X, float)
    X[~np.isfinite(X)] = 0.0
    n_pc = int(min(n_components, X.shape[1], X.shape[0] - 1))
    mu = X.mean(axis=0)
    _, _, vt = np.linalg.svd(X - mu, full_matrices=False)
    coeff = vt[:n_pc].T
    Z = (X - mu) @ coeff
    train_idx = np.asarray(train_idx, int).ravel()
    y_train = np.asarray(y_train, float).ravel()
    known = None
    if seeds_are_known:
        known = np.full(X.shape[0], np.nan)
        known[train_idx] = y_train
    table, post, p, mdl = estimate_class_composition(
        Z, train_idx, y_train, groups, n_folds=n_folds, n_boot=n_boot, lam=lam, seed=seed,
        known_labels=known,
    )
    return Composition(
        table=table, probability=post, raw_probability=p, labels=1 + (post > 0.5).astype(float),
        n_spikes=None if n_spikes is None else np.asarray(n_spikes, float),
        train_prior=float(np.mean(y_train == 2)), n_components=n_pc,
        training="seeds" if seeds_are_known else "labelled", n_train=int(train_idx.size),
        model=CompositionModel(coeff, mu, mdl),
    )


def select_confident(p_inh, n_spikes, min_p: float = 0.8, min_spikes: float = 0):
    """Labels of units with P >= ``min_p`` or <= 1 - ``min_p`` and enough spikes (selectConfident).

    Returns ``(labels, kept, expected_error)``: labels 1/2 or NaN, the kept mask, and the mean
    of min(P, 1 - P) over the kept units (share of wrong labels if P is calibrated; NaN if none).
    """
    p = np.asarray(p_inh, float).ravel()
    ns = np.asarray(n_spikes, float).ravel()
    with np.errstate(invalid="ignore"):
        kept = ((p >= min_p) | (p <= 1 - min_p)) & (ns >= min_spikes) & ~np.isnan(p)
    labels = np.full(p.shape, np.nan)
    labels[kept] = 1 + (p[kept] > 0.5)
    err = float(np.mean(np.minimum(p[kept], 1 - p[kept]))) if kept.any() else float("nan")
    return labels, kept, err


def graph_probability(labels, confidence) -> np.ndarray:
    """P(inhibitory) from graph labels (1/2) and the confidence of the assigned class."""
    lab = np.asarray(labels, float).ravel()
    conf = np.asarray(confidence, float).ravel()
    p = conf.copy()
    p[lab == 1] = 1 - conf[lab == 1]
    p[np.isnan(lab)] = np.nan
    return p


def confident_labels(p_inh, n_spikes=None, *, min_probability: float = 0.8, min_spikes=None,
                     source: str = "composition") -> tuple[np.ndarray, dict]:
    """Confident labels and summary (confidentLabels).

    ``source`` "composition": ``p_inh`` calibrated, ``ExpectedError`` reported; "graph":
    ``p_inh`` ranks only (see :func:`graph_probability`), no error rate. ``min_spikes``
    defaults to 0 (no spike filter).
    """
    if source not in ("composition", "graph"):
        raise ValueError("source must be 'composition' or 'graph'")
    if not 0.5 <= min_probability <= 1:
        raise ValueError("min_probability must be in [0.5, 1]")
    p = np.asarray(p_inh, float).ravel()
    ns = np.full(p.shape, np.inf) if n_spikes is None else np.asarray(n_spikes, float).ravel()
    ms = 0 if min_spikes is None else min_spikes
    labels, kept, err = select_confident(p, ns, min_probability, ms)
    if source == "graph":
        err = float("nan")
    info = {
        "Source": source, "MinProbability": min_probability, "MinSpikes": ms, "Kept": kept,
        "Probability": p, "NSpikes": ns, "Coverage": float(kept.mean()) if kept.size else np.nan,
        "NExcitatory": int((labels == 1).sum()), "NInhibitory": int((labels == 2).sum()),
        "ExpectedError": err,
    }
    return labels, info


def thin_spike_train(spikes, n: int, rng: np.random.Generator) -> np.ndarray:
    """Random sorted subset of ``n`` spikes (all if ``n`` >= the number of spikes)."""
    spikes = np.asarray(spikes, float).ravel()
    if n < spikes.size:
        return np.sort(spikes[rng.choice(spikes.size, n, replace=False)])
    return spikes


def reliability_row(p_all, p_thin) -> dict:
    """Agreement statistics of thinned vs full-train P(inhibitory) (one spike count)."""
    p_all = np.asarray(p_all, float)
    p_thin = np.asarray(p_thin, float)
    same = (p_thin > 0.5) == (p_all > 0.5)
    conf = (p_all >= 0.8) | (p_all <= 0.2)
    return {
        "NUnits": p_all.size,
        "Agreement": same.mean(),
        "AgreementConfident": same[conf].mean() if conf.any() else np.nan,
        "FlipToConfident": np.mean(~same & ((p_thin >= 0.8) | (p_thin <= 0.2))),
        "MeanAbsDelta": np.mean(np.abs(p_thin - p_all)),
        "Spearman": spearmanr(p_thin, p_all).statistic,
    }


_ROW_KEYS = ("NUnits", "Agreement", "AgreementConfident", "FlipToConfident", "MeanAbsDelta", "Spearman")


def min_spikes_from_agreement(counts, agreement, target: float = 0.9) -> float:
    """Smallest count from which on every tested count reaches ``target`` agreement."""
    counts = np.asarray(counts, float)
    agr = np.asarray(agreement, float)
    ok = (agr >= target) | np.isnan(agr)
    bad = np.flatnonzero(~ok)
    first = bad[-1] + 1 if bad.size else 0  # index of the count after the last failing one
    if first < counts.size and not np.isnan(agr[first]):
        return float(counts[first])
    return float("nan")


def spike_count_reliability(
    spike_trains: Sequence[np.ndarray],
    score_fn: Callable[[Sequence[np.ndarray], np.ndarray], np.ndarray],
    *,
    counts: Sequence[int] = (25, 50, 100, 200, 400, 800, 1600, 3200),
    n_units: int = 1000,
    min_source_factor: float = 4,
    target_agreement: float = 0.9,
    units=None,
    seed: int = 1,
) -> dict:
    """Label stability under spike-train thinning (spikeCountReliability).

    ``score_fn(trains, idx)`` returns P(inhibitory) for spike trains ``trains`` of the units
    ``idx`` (indices into ``spike_trains``), recomputing features as the composition model
    expects. Returns ``{"Table", "MinSpikes", "TargetAgreement", "Units"}``.
    """
    rng = make_rng(seed, "spike_count_reliability")
    n_spk = np.array([len(s) for s in spike_trains])
    counts = np.sort(np.asarray(counts, int))
    rows, units_out = [], []
    for c in counts:
        src = np.flatnonzero(n_spk >= min_source_factor * c)
        if units is not None:
            src = np.intersect1d(src, np.asarray(units, int))
        if src.size < 20:
            rows.append({"Count": c, **dict.fromkeys(_ROW_KEYS, np.nan)})
            continue
        if src.size > n_units:
            src = np.sort(rng.choice(src, n_units, replace=False))
        p_all = np.asarray(score_fn([spike_trains[i] for i in src], src), float)
        thin = [thin_spike_train(spike_trains[i], int(c), rng) for i in src]
        p_thin = np.asarray(score_fn(thin, src), float)
        rows.append({"Count": c, **reliability_row(p_all, p_thin)})
        units_out.append(pd.DataFrame({"UniqueUnit": src, "Count": c, "PAll": p_all, "PThin": p_thin}))
    table = pd.DataFrame(rows)
    return {
        "Table": table,
        "MinSpikes": min_spikes_from_agreement(table["Count"], table["Agreement"], target_agreement),
        "TargetAgreement": target_agreement,
        "Units": pd.concat(units_out, ignore_index=True) if units_out else pd.DataFrame(),
    }
