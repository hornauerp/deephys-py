"""Feature normalisation as scikit-learn transformers.

Ports of MATLAB DeePhys ``NormalizationPipeline`` (``group_zscore``, ``global_zscore``, ``clip``,
``max_abs_scale``, ``combat``) and of the bridge normalisation ``zscoreByGroup``.

Culture / batch labels are passed as ``groups`` metadata, which scikit-learn routes to ``fit`` and
``transform`` when metadata routing is enabled::

    sklearn.set_config(enable_metadata_routing=True)
    pipe = make_normalization("combat_then_global")
    cross_validate(make_pipeline(pipe, clf), X, y, cv=GroupKFold(5), params={"groups": g})

Leakage. Every statistic is estimated inside ``fit`` from the rows it is given, so inside a
cross-validation fold only training rows contribute. The correction applied by ``transform`` never
uses class labels; labels (``covariate`` or the target ``y``) only inform ``fit`` and only those of
the training rows. ComBat's protected covariate is therefore not added back to held-out rows. The
earlier MATLAB version applied a covariate-aware correction using the labels of the rows being
transformed and was fitted on all rows before cross-validation, which let a random label score far
above chance; the current MATLAB code and this module use the label-free form.

Unseen groups at ``transform`` (the held-out recording in grouped CV) are normalised with
statistics of their own rows, which needs no labels. ``groups=None`` at ``transform`` treats all
rows as one such group.
"""

from __future__ import annotations

import warnings
from collections.abc import Sequence
from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, OneToOneFeatureMixin, TransformerMixin
from sklearn.pipeline import Pipeline

__all__ = [
    "Bridge",
    "Clip",
    "ComBat",
    "GlobalZScore",
    "GroupZScore",
    "MaxAbsScale",
    "combat_apply",
    "combat_fit",
    "group_zscore_apply",
    "group_zscore_fit",
    "make_normalization",
    "zscore_by_group",
]

_NONE_LABEL = "__none__"


# ------------------------------------------------------------------ helpers


def _keys(labels: Any, n: int | None = None) -> np.ndarray:
    """Labels as strings; integral numbers print without a decimal point (MATLAB ``string``)."""
    if labels is None:
        return np.full(n or 0, _NONE_LABEL, dtype=object)
    a = np.asarray(labels).ravel()
    if a.dtype.kind == "f":
        return np.array(
            [str(int(v)) if np.isfinite(v) and v == int(v) else f"{v:.15g}" for v in a], dtype=object
        )
    return a.astype(str).astype(object)


def _count(X: np.ndarray) -> np.ndarray:
    return np.sum(~np.isnan(X), axis=0)


def _nanmean(X: np.ndarray) -> np.ndarray:
    n = _count(X)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(n > 0, np.nansum(X, axis=0) / n, np.nan)


def _nanvar(X: np.ndarray) -> np.ndarray:
    """Sample variance (N-1) ignoring NaN; 0 for one observation, NaN for none."""
    n = _count(X)
    mu = _nanmean(X)
    with np.errstate(invalid="ignore", divide="ignore"):
        v = np.nansum((X - mu) ** 2, axis=0) / (n - 1)
    return np.where(n > 1, v, np.where(n == 1, 0.0, np.nan))


def _nanstd(X: np.ndarray) -> np.ndarray:
    return np.sqrt(_nanvar(X))


def _nanmax(X: np.ndarray) -> np.ndarray:
    n = _count(X)
    with np.errstate(invalid="ignore"):
        m = np.where(n > 0, np.nanmax(np.where(np.isnan(X), -np.inf, X), axis=0), np.nan)
    return m


def _standardise(X: np.ndarray, mu: np.ndarray, sd: np.ndarray) -> np.ndarray:
    """(X - mu) / sd; constant columns (sd == 0) become 0."""
    with np.errstate(invalid="ignore", divide="ignore"):
        out = (X - mu) / sd
    out[:, sd == 0] = 0.0
    return out


# ------------------------------------------------------------ zscoreByGroup


def zscore_by_group(
    X: np.ndarray,
    groups: Any,
    is_ref: np.ndarray | None = None,
    min_ref: int = 20,
    constant_as: float = 0.0,
    stats: dict | None = None,
) -> tuple[np.ndarray, list[int], dict]:
    """Z-score rows within each group using the statistics of its reference rows.

    Mirrors MATLAB ``zscoreByGroup``. Groups with fewer than ``min_ref`` reference rows use all
    their rows (their 0-based index, order of first appearance, is returned in ``fallback``).
    With ``stats`` (``Group``, ``Mu``, ``SD``) stored statistics are applied instead; rows of
    groups missing from ``stats`` become NaN.
    """
    X = np.array(X, dtype=float, copy=True)
    keys = _keys(groups)
    names, first = np.unique(keys, return_index=True)
    order = np.argsort(first)
    names = names[order]
    idx = {g: i for i, g in enumerate(names)}
    gi = np.array([idx[k] for k in keys])
    if stats is not None:
        pos = {str(g): i for i, g in enumerate(stats["Group"])}
        for g, name in enumerate(names):
            mask = gi == g
            if name not in pos:
                X[mask] = np.nan
                continue
            mu, sd = np.asarray(stats["Mu"])[pos[name]], np.asarray(stats["SD"])[pos[name]]
            flat = sd == 0
            sd = np.where(flat, 1.0, sd)
            X[mask] = (X[mask] - mu) / sd
            X[np.ix_(mask, flat)] = constant_as
        return X, [], stats
    ref = np.ones(len(X), bool) if is_ref is None else np.asarray(is_ref, bool).ravel()
    F = X.shape[1]
    mu_all, sd_all = np.full((len(names), F), np.nan), np.full((len(names), F), np.nan)
    fallback: list[int] = []
    for g in range(len(names)):
        mask = gi == g
        rmask = mask & ref
        if rmask.sum() < min_ref:
            if not ref.all():
                fallback.append(g)
            rmask = mask
        mu, sd = _nanmean(X[rmask]), _nanstd(X[rmask])
        mu_all[g], sd_all[g] = mu, sd
        flat = sd == 0
        sd = np.where(flat, 1.0, sd)
        X[mask] = (X[mask] - mu) / sd
        X[np.ix_(mask, flat)] = constant_as
    return X, fallback, {"Group": [str(n) for n in names], "Mu": mu_all, "SD": sd_all}


# -------------------------------------------------- NormalizationPipeline z-score


def group_zscore_fit(X: np.ndarray, groups: Any) -> tuple[np.ndarray, dict]:
    """Per-group z-score of ``NormalizationPipeline`` (``fitGroupZscore``).

    Groups with fewer than two rows get NaN statistics and the pooled statistics of the other
    groups (mean of their means / SDs) instead.
    """
    X = np.asarray(X, float)
    keys = _keys(groups, len(X))
    names = np.unique(keys)
    F = X.shape[1]
    means, sds = np.full((len(names), F), np.nan), np.full((len(names), F), np.nan)
    out = X.copy()
    singleton = np.zeros(len(X), bool)
    for g, name in enumerate(names):
        mask = keys == name
        if mask.sum() < 2:
            singleton |= mask
            continue
        means[g], sds[g] = _nanmean(X[mask]), _nanstd(X[mask])
        out[mask] = _standardise(X[mask], means[g], sds[g])
    valid = ~np.isnan(means).any(axis=1)
    if singleton.any() and valid.any():
        fsd = sds[valid].mean(axis=0)
        fsd[fsd == 0] = 1.0
        with np.errstate(invalid="ignore", divide="ignore"):
            out[singleton] = (X[singleton] - means[valid].mean(axis=0)) / fsd
    return out, {"groups": names, "means": means, "sds": sds}


def group_zscore_apply(X: np.ndarray, groups: Any, fit: dict) -> np.ndarray:
    """Apply ``group_zscore_fit`` statistics (``applyGroupZscore``).

    Unseen groups with at least two rows use their own statistics; singleton or unseen
    single-row groups use the pooled training statistics.
    """
    X = np.asarray(X, float)
    keys = _keys(groups, len(X))
    out = X.copy()
    known = np.zeros(len(X), bool)
    fitted = [str(g) for g in fit["groups"]]
    for g, name in enumerate(fitted):
        mask = keys == name
        if mask.any() and not np.isnan(fit["means"][g]).any():
            out[mask] = _standardise(X[mask], fit["means"][g], fit["sds"][g])
            known |= mask
    rest = np.flatnonzero(~known)
    for name in np.unique(keys[rest]):
        r = rest[keys[rest] == name]
        if len(r) >= 2 and name not in fitted:
            out[r] = _standardise(X[r], _nanmean(X[r]), _nanstd(X[r]))
            known[r] = True
    if (~known).any():
        valid = ~np.isnan(fit["means"]).any(axis=1)
        if valid.any():
            fmu, fsd = fit["means"][valid].mean(axis=0), fit["sds"][valid].mean(axis=0)
        else:
            fmu, fsd = np.zeros(X.shape[1]), np.ones(X.shape[1])
        fsd = np.where(fsd == 0, 1.0, fsd)
        with np.errstate(invalid="ignore", divide="ignore"):
            out[~known] = (X[~known] - fmu) / fsd
    return out


# ------------------------------------------------------------------- ComBat


def _eb_posterior(S: np.ndarray, g_hat: np.ndarray, d_hat: np.ndarray):
    """Parametric empirical-Bayes batch location / scale (Johnson et al. 2007)."""
    n = _count(S).astype(float)
    has = n >= 2
    if has.sum() < 2 or S.shape[0] < 2:
        return g_hat, d_hat
    g_bar = g_hat[has].mean()
    t2 = np.var(g_hat[has], ddof=1)
    m = d_hat[has].mean()
    s2 = np.var(d_hat[has], ddof=1)
    if t2 <= 0 or s2 <= 0:
        return g_hat, d_hat
    a = (2 * s2 + m**2) / s2
    b = (m * s2 + m**3) / s2
    g_old, d_old = g_hat, d_hat
    for _ in range(100):
        g_new = (n * t2 * g_hat + d_old * g_bar) / (n * t2 + d_old)
        sum2 = np.nansum((S - g_new) ** 2, axis=0)
        d_new = (b + 0.5 * sum2) / (n / 2 + a - 1)
        with np.errstate(invalid="ignore", divide="ignore"):
            ch = np.concatenate(
                [
                    np.abs(g_new - g_old) / np.maximum(np.abs(g_old), np.finfo(float).eps),
                    np.abs(d_new - d_old) / np.maximum(np.abs(d_old), np.finfo(float).eps),
                ]
            )
        ch = ch[~np.isnan(ch)]
        g_old, d_old = g_new, d_new
        if ch.size and ch.max() < 1e-4:
            break
    return g_new, np.maximum(d_new, 1e-6)


def _batch_moments(S: np.ndarray):
    g, d = _nanmean(S), _nanvar(S)
    g = np.where(np.isfinite(g), g, 0.0)
    d = np.where((d <= 0) | ~np.isfinite(d), 1.0, d)
    return g, d


def combat_fit(X: np.ndarray, batch: Any, covariate: Any = None) -> dict:
    """Parametric ComBat fit (``fitComBat``); NaN entries stay missing.

    ``covariate`` (training rows only) separates biological class composition from batch
    effects during estimation; it is ignored if confounded with batch.
    """
    X = np.asarray(X, float)
    N, F = X.shape
    keys = _keys(batch, N)
    batches = np.unique(keys)
    nb = len(batches)
    B = (keys[:, None] == batches[None, :]).astype(float)
    n_per = B.sum(axis=0)
    C = np.zeros((N, 0))
    if covariate is not None:
        cv = np.asarray(covariate).ravel()
        cats = np.unique(cv)
        if len(cats) > 1:
            C = np.column_stack([(cv == c).astype(float) for c in cats[1:]])
    if C.shape[1] and np.linalg.matrix_rank(np.hstack([B, C])) < nb + C.shape[1]:
        warnings.warn("ComBat covariate is confounded with batch and is ignored.", stacklevel=3)
        C = np.zeros((N, 0))
    D = np.hstack([B, C])
    obs = ~np.isnan(X)
    beta = np.zeros((D.shape[1], F))
    full = obs.all(axis=0)
    if full.any():
        beta[:, full] = np.linalg.lstsq(D, X[:, full], rcond=None)[0]
    for f in np.flatnonzero(~full):
        r = obs[:, f]
        if r.any():
            beta[:, f] = np.linalg.lstsq(D[r], X[r, f], rcond=None)[0]
    alpha = (n_per / N) @ beta[:nb]
    beta_cov = beta[nb:]
    with np.errstate(invalid="ignore"):
        resid = (X - D @ beta) ** 2
        var_pooled = _nanmean(resid)
    var_pooled = np.where((var_pooled == 0) | ~np.isfinite(var_pooled), 1.0, var_pooled)
    sigma = np.sqrt(var_pooled)
    S = (X - alpha - C @ beta_cov) / sigma
    gamma, delta = np.zeros((nb, F)), np.ones((nb, F))
    for b in range(nb):
        gamma[b], delta[b] = _batch_moments(S[B[:, b] > 0])
    if nb < 2:
        gamma_star, delta_star = np.zeros_like(gamma), np.ones_like(delta)
    else:
        gamma_star, delta_star = gamma.copy(), delta.copy()
        for b in range(nb):
            gamma_star[b], delta_star[b] = _eb_posterior(S[B[:, b] > 0], gamma[b], delta[b])
    return {
        "batches": batches,
        "alpha": alpha,
        "sigma": sigma,
        "gamma_star": gamma_star,
        "delta_star": delta_star,
    }


def combat_apply(X: np.ndarray, batch: Any, fit: dict, unseen: str = "own") -> np.ndarray:
    """Apply a ComBat fit: ``alpha + (x - alpha - sigma * gamma_b) / sqrt(delta_b)``.

    Label-free. Batches not seen in ``fit`` follow ``unseen``: ``"own"`` (default, decision 8 and
    MATLAB ``applyComBat``) estimates location and scale from the batch's own rows with the same
    empirical-Bayes shrinkage; ``"identity"`` leaves them uncorrected. A single unseen row is
    never corrected.
    """
    if unseen not in ("own", "identity"):
        raise ValueError("unseen must be 'own' or 'identity'")
    X = np.asarray(X, float)
    keys = _keys(batch, len(X))
    S = (X - fit["alpha"]) / fit["sigma"]
    out = X.copy()
    fitted = [str(b) for b in fit["batches"]]
    for name in np.unique(keys):
        mask = keys == name
        if name in fitted:
            b = fitted.index(name)
            g, d = fit["gamma_star"][b], fit["delta_star"][b]
        elif unseen == "own" and mask.sum() >= 2:
            g, d = _batch_moments(S[mask])
            g, d = _eb_posterior(S[mask], g, d)
        else:
            continue
        out[mask] = fit["alpha"] + (S[mask] - g) / np.sqrt(d) * fit["sigma"]
    return out


# ------------------------------------------------------------- transformers


class _Base(OneToOneFeatureMixin, TransformerMixin, BaseEstimator):
    __metadata_request__fit: dict = {"groups": True}
    __metadata_request__transform: dict = {"groups": True}

    def _check(self, X, reset: bool) -> np.ndarray:
        if reset:
            if isinstance(X, pd.DataFrame):
                self.feature_names_in_ = np.asarray(X.columns, dtype=object)
            elif hasattr(self, "feature_names_in_"):
                del self.feature_names_in_
        A = np.asarray(X, dtype=float)
        if A.ndim != 2:
            raise ValueError("X must be 2-D")
        if reset:
            self.n_features_in_ = A.shape[1]
        elif A.shape[1] != self.n_features_in_:
            raise ValueError(f"X has {A.shape[1]} features, expected {self.n_features_in_}")
        return A

    def fit(self, X, y=None, groups=None, **kw):
        self._fit_transform(X, y, groups, **kw)
        return self

    def fit_transform(self, X, y=None, groups=None, **kw):
        return self._fit_transform(X, y, groups, **kw)

    def __sklearn_tags__(self):
        tags = super().__sklearn_tags__()
        tags.input_tags.allow_nan = True
        return tags


class GroupZScore(_Base):
    """Per-group z-score (``NormalizationPipeline`` step ``group_zscore``).

    Statistics use N-1 standard deviations over non-missing values; a feature constant within a
    group becomes 0. Groups with one row are scaled with the pooled statistics of the others.
    Unseen groups at transform are z-scored with their own rows (pooled statistics for a single
    row). Requires ``groups`` at fit.
    """

    def _fit_transform(self, X, y, groups):
        A = self._check(X, True)
        if groups is None:
            raise ValueError("GroupZScore needs groups at fit")
        out, fit = group_zscore_fit(A, groups)
        self.groups_, self.means_, self.sds_ = fit["groups"], fit["means"], fit["sds"]
        return out

    def transform(self, X, groups=None):
        A = self._check(X, False)
        fit = {"groups": self.groups_, "means": self.means_, "sds": self.sds_}
        return group_zscore_apply(A, groups, fit)


class Bridge(_Base):
    """Bridge normalisation (``zscoreByGroup``): z-score each group with its reference rows.

    ``is_ref`` (fit metadata, training rows) marks the bridge rows of equal composition in every
    group; default all rows. Groups with fewer than ``min_ref`` reference rows use all rows.
    Groups unseen at transform follow ``unseen``: ``"own"`` (z-score with own rows, default),
    ``"nan"`` (MATLAB: rows become NaN) or ``"error"``. ``constant_as`` is the value of features
    without variance in a group (``0`` or ``nan`` as MATLAB's ``normalize``).
    """

    __metadata_request__fit: dict = {"groups": True, "is_ref": True}

    def __init__(self, min_ref: int = 20, constant_as: float = 0.0, unseen: str = "own"):
        self.min_ref = min_ref
        self.constant_as = constant_as
        self.unseen = unseen

    def _fit_transform(self, X, y, groups, is_ref=None):
        A = self._check(X, True)
        if groups is None:
            raise ValueError("Bridge needs groups at fit")
        if self.unseen not in ("own", "nan", "error"):
            raise ValueError("unseen must be 'own', 'nan' or 'error'")
        out, self.fallback_, self.stats_ = zscore_by_group(
            A, groups, is_ref, self.min_ref, self.constant_as
        )
        return out

    def transform(self, X, groups=None):
        A = self._check(X, False)
        keys = _keys(groups, len(A))
        known = np.isin(keys, self.stats_["Group"])
        out = zscore_by_group(A, keys, constant_as=self.constant_as, stats=self.stats_)[0]
        if not known.all():
            if self.unseen == "error":
                raise ValueError("unseen groups: " + ", ".join(map(str, np.unique(keys[~known]))))
            if self.unseen == "own":
                u = ~known
                out[u] = zscore_by_group(
                    A[u], keys[u], min_ref=1, constant_as=self.constant_as
                )[0]
        return out


class GlobalZScore(_Base):
    """Column z-score with training mean / SD (N-1); constant columns become 0."""

    __metadata_request__fit: dict = {"groups": False}
    __metadata_request__transform: dict = {"groups": False}

    def _fit_transform(self, X, y, groups=None):
        A = self._check(X, True)
        self.mean_, self.scale_ = _nanmean(A), _nanstd(A)
        return _standardise(A, self.mean_, self.scale_)

    def transform(self, X):
        return _standardise(self._check(X, False), self.mean_, self.scale_)


class Clip(_Base):
    """Clip to [-range, range], keeping NaN."""

    __metadata_request__fit: dict = {"groups": False}
    __metadata_request__transform: dict = {"groups": False}

    def __init__(self, range: float = 5.0):  # noqa: A002
        self.range = range

    def _fit_transform(self, X, y, groups=None):
        self._check(X, True)
        return self.transform(X)

    def transform(self, X):
        A = self._check(X, False).copy()
        A[A > self.range] = self.range
        A[A < -self.range] = -self.range
        return A


class MaxAbsScale(_Base):
    """Divide by the training column maximum of |x| (1 where it is 0)."""

    __metadata_request__fit: dict = {"groups": False}
    __metadata_request__transform: dict = {"groups": False}

    def _fit_transform(self, X, y, groups=None):
        A = self._check(X, True)
        sf = _nanmax(np.abs(A))
        sf[sf == 0] = 1.0
        self.scale_ = sf
        return A / sf

    def transform(self, X):
        return self._check(X, False) / self.scale_


class ComBat(_Base):
    """Parametric empirical-Bayes batch correction (``NormalizationPipeline`` step ``combat``).

    ``groups`` are the batches. Biological variables can be protected during estimation with
    ``covariate`` (fit metadata, training rows only) or, with ``protect_target=True``, the
    training ``y``. Neither is used by ``transform``. Batches unseen at transform follow
    ``unseen`` (see ``combat_apply``). ``groups=None`` at transform means one unseen batch.
    """

    __metadata_request__fit: dict = {"groups": True, "covariate": True}

    def __init__(self, unseen: str = "own", protect_target: bool = False):
        self.unseen = unseen
        self.protect_target = protect_target

    def _fit_transform(self, X, y, groups, covariate=None):
        A = self._check(X, True)
        if groups is None:
            raise ValueError("ComBat needs groups (batches) at fit")
        if covariate is None and self.protect_target:
            covariate = y
        self.fit_ = combat_fit(A, groups, covariate)
        return combat_apply(A, groups, self.fit_, self.unseen)

    def transform(self, X, groups=None):
        return combat_apply(self._check(X, False), groups, self.fit_, self.unseen)


# ------------------------------------------------------------------ builder

_PRESETS: dict[str, list] = {
    "group_then_global": ["group_zscore", "global_zscore", ("clip", {"range": 5}), "max_abs_scale"],
    "global_only": ["global_zscore", ("clip", {"range": 5}), "max_abs_scale"],
    "combat_then_global": ["combat", "global_zscore", ("clip", {"range": 5}), "max_abs_scale"],
}
_STEPS = {
    "group_zscore": GroupZScore,
    "global_zscore": GlobalZScore,
    "clip": Clip,
    "max_abs_scale": MaxAbsScale,
    "combat": ComBat,
    "bridge": Bridge,
}


def make_normalization(steps: str | Sequence[Any]) -> Pipeline:
    """Compose steps like ``NormalizationPipeline``.

    ``steps`` is a preset (``"group_then_global"``, ``"global_only"``, ``"combat_then_global"``)
    or a sequence of step names, ``(name, params)`` pairs or transformer instances. Names:
    ``group_zscore``, ``global_zscore``, ``clip``, ``max_abs_scale``, ``combat``, ``bridge``.
    Enable ``sklearn.set_config(enable_metadata_routing=True)`` to pass ``groups`` through the
    pipeline.
    """
    seq = _PRESETS[steps] if isinstance(steps, str) else list(steps)
    out = []
    for i, s in enumerate(seq):
        if isinstance(s, str):
            name, est = s, None
        elif isinstance(s, tuple):
            name, est = s[0], None
        else:
            name, est = f"step{i}", s
        if est is None:
            if name not in _STEPS:
                raise ValueError(f"unknown normalisation step {name!r}")
            est = _STEPS[name](**(s[1] if isinstance(s, tuple) else {}))
        out.append((f"{i}_{name}", est))
    return Pipeline(out)
