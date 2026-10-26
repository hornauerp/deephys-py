"""Grouped cross-validation, result metrics and permutation test (port of GroupedCV,
Classifier.classify/permutationTest and Regressor.regress/permutationTest).

Folds keep every group (culture, recording) together. With class labels the groups are
stratified on their dominant class; the normaliser is fitted on the training rows of each
fold inside a scikit-learn Pipeline, with the normalisation groups routed to it by
metadata routing.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
import sklearn
from joblib import Parallel, delayed
from sklearn.base import clone, is_classifier
from sklearn.pipeline import Pipeline

from deephys.ml.importance import heldout_permutation_importance, oob_permutation_importance

# ---------------------------------------------------------------------------
# Fold assignment
# ---------------------------------------------------------------------------


def assign_folds(strata, n_splits: int, rng) -> np.ndarray:
    """Random fold ids with the members of every stratum spread evenly over the folds
    (counts per stratum and per fold differ by at most one)."""
    strata = np.asarray(strata)
    folds = np.empty(len(strata), dtype=int)
    offset = int(rng.integers(n_splits))
    for s in np.unique(strata):
        idx = rng.permutation(np.flatnonzero(strata == s))
        folds[idx] = (offset + np.arange(idx.size)) % n_splits
        offset = (offset + idx.size) % n_splits
    return folds


def _codes(groups):
    """Group index per row, numbered by first appearance."""
    codes, _ = pd.factorize(np.asarray(groups), sort=False)
    return codes


def _dominant_class(codes_y, group_codes, n_groups):
    out = np.empty(n_groups, dtype=int)
    for g in range(n_groups):
        out[g] = np.bincount(codes_y[group_codes == g]).argmax()  # ties: smallest label
    return out


class GroupedCV:
    """Hierarchy-aware K-fold: test folds are unions of whole groups.

    `y` (integer class codes) stratifies the groups on their dominant class. n_splits=-1 is
    leave-one-group-out; more folds than groups are reduced with a warning.
    """

    def __init__(self, groups, n_splits: int = 5, y=None, seed=None):
        self.group_codes = _codes(groups)
        n_groups = int(self.group_codes.max()) + 1
        if n_splits == -1:
            n_splits = n_groups
        if n_splits > n_groups:
            warnings.warn(f"Requested K={n_splits} folds but only {n_groups} unique groups "
                          f"available; reducing to {n_groups} folds.", stacklevel=2)
        self.n_splits = min(n_splits, n_groups)
        self.n_groups = n_groups
        strata = (np.zeros(n_groups, int) if y is None else
                  _dominant_class(np.asarray(y, dtype=int), self.group_codes, n_groups))
        self.group_fold = assign_folds(strata, self.n_splits, np.random.default_rng(seed))

    def fold(self, k: int):
        """Boolean (train, test) masks of fold k at the row level."""
        test = self.group_fold[self.group_codes] == k
        return ~test, test

    def split(self, X=None, y=None, groups=None):
        for k in range(self.n_splits):
            train, test = self.fold(k)
            yield np.flatnonzero(train), np.flatnonzero(test)

    def describe(self) -> dict:
        sizes = np.bincount(self.group_codes)
        return {"NumFolds": self.n_splits, "NumGroups": self.n_groups,
                "NumObjects": len(self.group_codes), "GroupSizes": sizes,
                "MeanGroupSize": sizes.mean(), "MinGroupSize": sizes.min(),
                "MaxGroupSize": sizes.max()}


def _splits(n, groups, y_codes, strat, cv, rng):
    """List of (train_idx, test_idx) for one repeat."""
    if hasattr(cv, "split"):
        return list(cv.split(np.zeros((n, 1)), y_codes, groups))
    if groups is not None:
        g = GroupedCV(groups, cv, y=y_codes, seed=int(rng.integers(2**31)))
        return list(g.split())
    k = n if cv == -1 else cv
    strata = np.zeros(n, int) if strat is None else strat
    f = assign_folds(strata, k, rng)
    return [(np.flatnonzero(f != i), np.flatnonzero(f == i)) for i in range(k)]


# ---------------------------------------------------------------------------
# Metrics (names as in ClassificationResult / RegressionResult)
# ---------------------------------------------------------------------------


def macro_scores(y_pred, y_true):
    """Macro precision, recall and F1 over the classes in y_true or y_pred."""
    y_pred, y_true = np.asarray(y_pred), np.asarray(y_true)
    p, r, f = [], [], []
    for c in np.union1d(y_pred, y_true):
        tp = np.sum((y_pred == c) & (y_true == c))
        fp = np.sum((y_pred == c) & (y_true != c))
        fn = np.sum((y_pred != c) & (y_true == c))
        pc, rc = tp / max(tp + fp, 1), tp / max(tp + fn, 1)
        p.append(pc)
        r.append(rc)
        f.append(2 * pc * rc / max(pc + rc, np.finfo(float).eps))
    return float(np.mean(p)), float(np.mean(r)), float(np.mean(f))


def confusion(y_true, y_pred, n_classes):
    m = np.zeros((n_classes, n_classes), dtype=int)
    np.add.at(m, (np.asarray(y_true, int), np.asarray(y_pred, int)), 1)
    return m


def balanced_accuracy(y_true, y_pred):
    """Mean per-class recall over the classes present in y_true."""
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    return float(np.mean([np.mean(y_pred[y_true == c] == c) for c in np.unique(y_true)]))


def auc_score(y_true, scores):
    """Binary: AUC of the second class. Multiclass: macro one-vs-rest AUC over the classes
    with both positives and negatives. NaN scores (class unseen in training) rank lowest."""
    from sklearn.metrics import roc_auc_score
    y_true, scores = np.asarray(y_true), np.asarray(scores, float)
    if scores.size == 0:
        return np.nan
    scores = np.where(np.isnan(scores), np.nanmin(scores, initial=0) - 1, scores)
    if scores.shape[1] == 2:
        return float(roc_auc_score(y_true, scores[:, 1])) if len(np.unique(y_true)) == 2 else np.nan
    aucs = [roc_auc_score(y_true == c, scores[:, c]) for c in range(scores.shape[1])
            if 0 < np.sum(y_true == c) < len(y_true)]
    return float(np.mean(aucs)) if aucs else np.nan


def classification_metrics(y_true, y_pred, n_classes):
    p, r, f = macro_scores(y_pred, y_true)
    return {"Accuracy": float(np.mean(np.asarray(y_pred) == np.asarray(y_true))),
            "N": len(y_true), "Precision": p, "Recall": r, "F1_score": f,
            "ConfusionMatrix": confusion(y_true, y_pred, n_classes)}


def regression_metrics(y_true, y_pred):
    y_true, y_pred = np.asarray(y_true, float), np.asarray(y_pred, float)
    res = y_pred - y_true
    mse = float(np.mean(res**2))
    ss_tot = np.sum((y_true - y_true.mean()) ** 2)
    constant = np.ptp(y_true) == 0 or np.ptp(y_pred) == 0
    return {"MSE": mse, "RMSE": float(np.sqrt(mse)), "MAE": float(np.mean(np.abs(res))),
            "R2": np.nan if ss_tot == 0 else float(1 - np.sum(res**2) / ss_tot),
            "Correlation": np.nan if constant or len(y_true) < 2
            else float(np.corrcoef(y_pred, y_true)[0, 1]),
            "N": len(y_true)}


def _sd(v):
    return float(np.std(v, ddof=1)) if len(v) > 1 else 0.0


# ---------------------------------------------------------------------------
# Results
# ---------------------------------------------------------------------------


@dataclass
class FoldResult:
    repeat: int
    fold: int
    test_index: np.ndarray
    y_true: np.ndarray  # class codes (classification) or targets
    y_pred: np.ndarray
    scores: np.ndarray | None  # (n_test, n_classes); NaN for classes unseen in training
    train_score: float  # OOB (forest) or resubstitution accuracy / R2
    mse_train: float | None = None
    importance: np.ndarray | None = None
    features: list[str] | None = None
    model: object = None


@dataclass
class PermutationResult:
    p_value: float
    null: np.ndarray
    observed: float
    scheme: str
    statistic: str


@dataclass
class CVResult:
    task: str
    folds: list[FoldResult]
    classes: np.ndarray | None = None  # original labels; codes are positions in this array
    n_repeats: int = 1
    permutation: PermutationResult | None = None

    @property
    def statistic_name(self):
        return "balanced_accuracy" if self.task == "classification" else "R2_pooled"

    def _repeat_summary(self, folds):
        if self.task == "classification":
            return self._summ_clf(folds)
        return self._summ_reg(folds)

    def _summ_clf(self, folds):
        n_cls = len(self.classes)
        ms = [classification_metrics(f.y_true, f.y_pred, n_cls) for f in folds]
        acc = np.array([m["Accuracy"] for m in ms])
        f1 = np.array([m["F1_score"] for m in ms])
        yt = np.concatenate([f.y_true for f in folds])
        yp = np.concatenate([f.y_pred for f in folds])
        sc = np.vstack([f.scores for f in folds]) if folds[0].scores is not None else None
        return {"mean_accuracy": acc.mean(), "std_accuracy": _sd(acc), "mean_F1": f1.mean(),
                "std_F1": _sd(f1), "balanced_accuracy": balanced_accuracy(yt, yp),
                "macro_F1": macro_scores(yp, yt)[2],
                "AUC": auc_score(yt, sc) if sc is not None else np.nan,
                "confusion_matrix": confusion(yt, yp, n_cls)}

    def _summ_reg(self, folds):
        ms = [regression_metrics(f.y_true, f.y_pred) for f in folds]
        yt = np.concatenate([f.y_true for f in folds])
        yp = np.concatenate([f.y_pred for f in folds])
        pooled = regression_metrics(yt, yp)
        return {"mean_MSE": np.mean([m["MSE"] for m in ms]),
                "mean_R2": np.nanmean([m["R2"] for m in ms]) if not all(
                    np.isnan(m["R2"]) for m in ms) else np.nan,
                "mean_Correlation": np.nanmean([m["Correlation"] for m in ms]) if not all(
                    np.isnan(m["Correlation"]) for m in ms) else np.nan,
                "R2_pooled": pooled["R2"], "RMSE": pooled["RMSE"], "MAE": pooled["MAE"]}

    def repeat_summaries(self) -> list[dict]:
        """Summary of each repeat, computed on its pooled out-of-fold predictions."""
        return [self._repeat_summary([f for f in self.folds if f.repeat == r])
                for r in range(self.n_repeats)]

    def summary(self) -> dict:
        """Scalars averaged over repeats; the confusion matrix is summed."""
        reps = self.repeat_summaries()
        out = {}
        for key in reps[0]:
            if key == "confusion_matrix":
                out[key] = sum(r[key] for r in reps)
            else:
                out[key] = float(np.mean([r[key] for r in reps]))
        out["n_repeats"] = self.n_repeats
        return out

    @property
    def statistic(self) -> float:
        return self.summary()[self.statistic_name]

    def fold_metrics(self) -> pd.DataFrame:
        rows = []
        for f in self.folds:
            if self.task == "classification":
                m = classification_metrics(f.y_true, f.y_pred, len(self.classes))
                m.pop("ConfusionMatrix")
            else:
                m = regression_metrics(f.y_true, f.y_pred)
                m["mse_train"] = f.mse_train
            m["train_score"] = f.train_score
            rows.append({"Repeat": f.repeat, "Fold": f.fold, **m})
        return pd.DataFrame(rows)

    def predictions(self) -> pd.DataFrame:
        """One row per out-of-fold prediction (original labels for classification)."""
        parts = []
        for f in self.folds:
            d = {"Repeat": f.repeat, "Fold": f.fold, "Row": f.test_index}
            if self.task == "classification":
                d["y_true"], d["y_pred"] = self.classes[f.y_true], self.classes[f.y_pred]
                for j in range(f.scores.shape[1]):
                    d[f"Score_{j + 1}"] = f.scores[:, j]
            else:
                d["y_true"], d["y_pred"] = f.y_true, f.y_pred
                d["Residual"] = f.y_pred - f.y_true
            parts.append(pd.DataFrame(d))
        return pd.concat(parts, ignore_index=True)

    def importance_table(self) -> pd.DataFrame:
        """Importance across folds (MLResult.summarizeImportance), sorted by the mean."""
        folds = [f for f in self.folds if f.importance is not None]
        if not folds:
            return pd.DataFrame()
        names = list(dict.fromkeys(n for f in folds for n in f.features))
        mat = np.full((len(folds), len(names)), np.nan)
        for i, f in enumerate(folds):
            mat[i, [names.index(n) for n in f.features]] = f.importance
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            sd = np.nanstd(mat, axis=0, ddof=1) if len(folds) > 1 else np.zeros(len(names))
            t = pd.DataFrame({"Feature": names, "MeanImportance": np.nanmean(mat, axis=0),
                              "StdImportance": sd, "MinImportance": np.nanmin(mat, axis=0),
                              "MaxImportance": np.nanmax(mat, axis=0)})
        return t.sort_values("MeanImportance", ascending=False, ignore_index=True)


# ---------------------------------------------------------------------------
# Engine
# ---------------------------------------------------------------------------

_GROUP_METHODS = ("fit", "transform", "fit_transform", "predict", "inverse_transform")


def _request_groups(obj):
    for m in _GROUP_METHODS:
        setter = getattr(obj, f"set_{m}_request", None)
        if setter is not None:
            try:
                setter(groups=True)
            except TypeError:
                pass
    return obj


def _build_pipeline(estimator, normalizer, with_groups):
    steps = []
    if normalizer is not None:
        norm = clone(normalizer)
        if with_groups:
            with sklearn.config_context(enable_metadata_routing=True):
                _request_groups(norm)
        steps.append(("normalizer", norm))
    if isinstance(estimator, Pipeline):
        steps += [(n, clone(s)) for n, s in estimator.steps]
    else:
        steps.append(("model", clone(estimator)))
    return Pipeline(steps)


def _seed_estimator(pipe, rng):
    for key, val in pipe.get_params(deep=True).items():
        if key.endswith("random_state") and val is None:
            pipe.set_params(**{key: int(rng.integers(2**31))})


def _scores(model, Xt, n_classes):
    if hasattr(model, "predict_proba"):
        s = model.predict_proba(Xt)
    elif hasattr(model, "decision_function"):
        s = np.asarray(model.decision_function(Xt))
        if s.ndim == 1:
            s = np.column_stack([-s, s])
    else:
        return None
    out = np.full((len(Xt), n_classes), np.nan)
    out[:, np.asarray(model.classes_, int)] = s
    return out


def _feature_names(pre, names, n_out):
    if pre is not None:
        try:
            got = list(pre.get_feature_names_out())
            if len(got) == n_out:
                return got
        except Exception:
            pass
    return list(names) if len(names) == n_out else [f"x{j}" for j in range(n_out)]


def _fit_fold(pipe0, X, y, g_norm, tr, te, task, n_classes, imp_method, names, rng,
              keep_models, repeat, fold):
    pipe = _build_pipeline(pipe0, None, False)  # clone only; pipe0 is already routed
    _seed_estimator(pipe, rng)
    kw_tr = {} if g_norm is None else {"groups": g_norm[tr]}
    kw_te = {} if g_norm is None else {"groups": g_norm[te]}
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message=".*OOB.*")  # forest OOB with few trees
        pipe.fit(X[tr], y[tr], **kw_tr)
    model = pipe.steps[-1][1]
    pre = pipe[:-1] if len(pipe.steps) > 1 else None
    Xt_tr = X[tr] if pre is None else pre.transform(X[tr], **kw_tr)
    Xt_te = X[te] if pre is None else pre.transform(X[te], **kw_te)
    y_pred = model.predict(Xt_te)

    if task == "classification":
        scores = _scores(model, Xt_te, n_classes)
        train = getattr(model, "oob_score_", None)
        train = float(np.mean(model.predict(Xt_tr) == y[tr])) if train is None else float(train)
        mse_train = None
    else:
        scores = None
        if hasattr(model, "oob_prediction_"):
            train, mse_train = float(model.oob_score_), float(np.nanmean(
                (model.oob_prediction_ - y[tr]) ** 2))
        else:
            res = model.predict(Xt_tr) - y[tr]
            ss = np.sum((y[tr] - y[tr].mean()) ** 2)
            train = np.nan if ss == 0 else float(1 - np.sum(res**2) / ss)
            mse_train = float(np.mean(res**2))

    imp = None
    if imp_method == "oob":
        imp = oob_permutation_importance(model, Xt_tr, y[tr], seed=int(rng.integers(2**31)))
    elif imp_method == "test":
        imp = heldout_permutation_importance(model, Xt_te, y[te], seed=int(rng.integers(2**31)))
    feats = _feature_names(pre, names, Xt_tr.shape[1])
    return FoldResult(repeat, fold, te, y[te], np.asarray(y_pred), scores, train, mse_train,
                      imp, feats, model if keep_models else None)


def _resolve_importance(spec, model, grouped):
    if spec in (None, False, "none"):
        return None
    forest = hasattr(type(model), "estimators_samples_")
    if spec == "auto":
        return ("test" if grouped else "oob") if forest else None
    if spec == "oob" and not forest:
        raise ValueError("importance='oob' needs a random forest")
    if spec not in ("oob", "test"):
        raise ValueError("importance must be None, 'auto', 'oob' or 'test'")
    return spec


def _run_cv(pipe, X, y, groups, g_norm, task, n_classes, cv, strat, seed, n_repeats,
            importance, names, keep_models):
    rng = np.random.default_rng(seed)
    final = pipe.steps[-1][1]
    method = _resolve_importance(importance, final, groups is not None)
    folds = []
    with sklearn.config_context(enable_metadata_routing=True):
        for r in range(n_repeats):
            y_codes = y if task == "classification" else None
            for k, (tr, te) in enumerate(_splits(len(y), groups, y_codes, strat, cv, rng)):
                if len(te) == 0 or len(tr) == 0:
                    warnings.warn(f"Fold {k} has an empty train or test set and is skipped.")
                    continue
                folds.append(_fit_fold(pipe, X, y, g_norm, tr, te, task, n_classes, method,
                                       names, rng, keep_models, r, k))
    return folds


def label_permuter(y, groups, rng):
    """Label shuffle that respects the CV groups: whole groups when y is constant within
    each group ("group"), otherwise within groups ("within-group"); "observation" without
    groups."""
    y = np.asarray(y)
    if groups is None:
        return (lambda: y[rng.permutation(len(y))]), "observation"
    g = _codes(groups)
    n_g = g.max() + 1
    rows = [np.flatnonzero(g == i) for i in range(n_g)]
    if all(np.all(y[r] == y[r[0]]) for r in rows):
        group_y = np.array([y[r[0]] for r in rows])
        return (lambda: group_y[rng.permutation(n_g)][g]), "group"

    def within():
        out = y.copy()
        for r in rows:
            out[r] = y[r[rng.permutation(len(r))]]
        return out

    return within, "within-group"


def _drop_missing(y, arrays):
    miss = pd.isna(y)
    if not miss.any():
        return y, arrays
    warnings.warn(f"{int(miss.sum())} of {len(y)} rows have no label / target and are left out.")
    keep = ~miss
    return y[keep], [None if a is None else a[keep] for a in arrays]


def cross_validate_model(X, y, groups, estimator, normalizer=None, cv=5, seed=None, *,
                         task="auto", norm_groups="groups", n_repeats=1, importance="auto",
                         n_permutations=0, n_jobs=1, keep_models=False, stratify=None,
                         feature_names=None) -> CVResult:
    """Grouped cross-validation of `estimator` on (X, y).

    groups          CV groups (culture, recording); None for ordinary K-fold (stratified on
                    the classes for classification, on `stratify` if given for regression).
    normalizer      transformer fitted on each training fold, in a Pipeline in front of
                    the estimator; it receives `norm_groups` (default: `groups`; None for
                    no groups) through metadata routing, so it needs groups in fit/transform.
    cv              K (-1: leave-one-group-out, leave-one-out without groups) or a splitter.
    task            "classification" or "regression"; "auto" follows the estimator.
    importance      None, "auto" (forest only: held-out for grouped CV, else OOB), "oob", "test".
    n_permutations  > 0 attaches `result.permutation` (see `permutation_test`).
    Classes are numbered in order of first appearance; Y_pred/scores columns use these codes
    (`result.classes` maps them back).
    """
    X, y, groups, g_norm, strat, names = _prepare(X, y, groups, norm_groups, stratify,
                                                  feature_names)
    est_last = estimator.steps[-1][1] if isinstance(estimator, Pipeline) else estimator
    if task == "auto":
        task = "classification" if is_classifier(est_last) else "regression"
    classes = None
    if task == "classification":
        codes, classes = pd.factorize(y, sort=False)
        y, n_classes = codes, len(classes)
        strat = codes
    else:
        y, n_classes = y.astype(float), 0
        if cv == -1 and groups is None:
            raise ValueError("cv=-1 (leave-one-group-out) requires groups for regression")
    if normalizer is None:
        g_norm = None
    pipe = _build_pipeline(estimator, normalizer, g_norm is not None)
    base = seed if seed is not None else int(np.random.SeedSequence().entropy % 2**31)

    def once(s, imp):
        return _run_cv(pipe, X, y, groups, g_norm, task, n_classes, cv, strat, s, n_repeats,
                       imp, names, keep_models)

    res = CVResult(task, once(base, importance), classes, n_repeats)
    if n_permutations > 0:
        res.permutation = _permute(res, once_factory=once, y=y, groups=groups, strat=strat,
                                   n_permutations=n_permutations, base=base, n_jobs=n_jobs,
                                   X=X, pipe=pipe, g_norm=g_norm, task=task,
                                   n_classes=n_classes, cv=cv, n_repeats=n_repeats,
                                   names=names, classes=classes)
    return res


def _prepare(X, y, groups, norm_groups, stratify, feature_names):
    names = feature_names
    if isinstance(X, pd.DataFrame):
        names = list(X.columns) if names is None else names
        X = X.to_numpy(dtype=float)
    X = np.asarray(X, dtype=float)
    if X.ndim != 2:
        raise ValueError("X must be 2-dimensional")
    y = np.asarray(y)
    if names is None:
        names = [f"x{j}" for j in range(X.shape[1])]
    groups = None if groups is None else np.asarray(groups)
    g_norm = groups if isinstance(norm_groups, str) and norm_groups == "groups" else (
        None if norm_groups is None else np.asarray(norm_groups))
    strat = None if stratify is None else np.asarray(stratify)
    for a in (groups, g_norm, strat):
        if a is not None and len(a) != len(y):
            raise ValueError("groups, norm_groups and stratify must have one entry per row")
    if len(X) != len(y):
        raise ValueError("X and y have different numbers of rows")
    y, (X, groups, g_norm, strat) = _drop_missing(y, [X, groups, g_norm, strat])
    return X, y, groups, g_norm, strat, names


def _permute(res, *, once_factory, y, groups, strat, n_permutations, base, n_jobs, X, pipe,
             g_norm, task, n_classes, cv, n_repeats, names, classes):
    obs = res.statistic
    if np.isnan(obs):
        raise ValueError("The observed out-of-fold statistic is undefined (constant target).")
    name = res.statistic_name
    _, scheme = label_permuter(y, groups, np.random.default_rng(0))

    def one(p):
        rng = np.random.default_rng(base + p + 1)
        perm_y, _ = label_permuter(y, groups, rng)
        yp = perm_y()
        s = base + p + 1
        folds = _run_cv(pipe, X, yp, groups, g_norm, task, n_classes, cv,
                        yp if task == "classification" else strat, s, n_repeats, None, names,
                        False)
        return CVResult(task, folds, classes, n_repeats).statistic

    null = np.array(Parallel(n_jobs=n_jobs, prefer="threads")(
        delayed(one)(p) for p in range(n_permutations)))
    p_value = (1 + np.sum((null >= obs) | np.isnan(null))) / (1 + n_permutations)
    return PermutationResult(float(p_value), null, obs, scheme, name)


def permutation_test(X, y, groups, estimator, normalizer=None, cv=5, seed=None, *,
                     n_permutations=100, **kwargs) -> PermutationResult:
    """Label-permutation significance of the cross-validated statistic (pooled balanced
    accuracy for classification, pooled out-of-fold R2 for regression).

    Labels are permuted between groups when constant within groups, else within groups,
    else between rows; every permutation reruns the whole CV (with a new partition,
    seed + p). One-sided p = (1 + #(null >= observed)) / (1 + n_permutations); undefined
    null statistics count as reaching the observed value.
    """
    kwargs.setdefault("importance", None)
    return cross_validate_model(X, y, groups, estimator, normalizer, cv, seed,
                                n_permutations=n_permutations, **kwargs).permutation
