"""Legacy ``published_2026`` cell-type method (optional; needs ``umap-learn``).

The published analysis used an older route than the default pipeline: label-free candidates
from a firing-rate test, an isolation forest in a UMAP of the features to clean the inhibitory
training set, distance-based counterexamples as excitatory training set, and a supervised
UMAP whose embedding positions the remaining units (MATLAB ``clf_transfer`` with
``identify_interneurons``, ``generate_train_labels``, ``classify_units``, ``supervised_umap``):

1. Responders: baseline vs the highest dose only (two windows of 20 s bins, 1000
   permutations, Normal fit to the null, alpha 1e-10). Only responders of candidate cultures
   are candidates (MATLAB: AAV filter in ``identify_interneurons``).
2. Features: harmonised waveforms and ACGs, z-scored per normalisation group
   (``build_features``).
3. ``generate_train_labels``: unsupervised 10-D UMAP of the training cultures' units
   (``n_neighbors`` 50, ``min_dist`` 0.1, ``spread`` 1); isolation forest on the candidates'
   coordinates (contamination 0.5, 50 observations per learner), inliers are the inhibitory
   training units; excitatory training units are drawn at random, 1:1, from the units farther
   from the inlier centroid than the 80th percentile of the inliers' own distances.
4. ``classify_units`` / ``supervised_umap``: 2-D supervised UMAP fitted on the training units
   (``n_neighbors`` 100); every other unit is transformed into that embedding and takes the
   label of its nearest training unit (``match_supervisors`` 3 = nearest neighbour only).

Deliberate differences from the MATLAB code: the UMAP is umap-learn, not the Java/C++ port, so
embeddings (and therefore single labels) differ in detail; counterexample indices are kept in
one index space (MATLAB mixes indices into the training subset and into all units when the
training set is a subset of the cultures); a class pool smaller than the inhibitory set
yields a smaller excitatory set (``randsample`` would error). Output labels use the default
pipeline's convention: 1 = excitatory, 2 = inhibitory, NaN = unclassified.
"""

from __future__ import annotations

import logging
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field

from ..pipeline.rng import int_seed, make_rng
from .features import FeatureParams
from .pipeline import CellTypeInputs
from .responders import ResponderParams

log = logging.getLogger(__name__)


def _published_responders() -> ResponderParams:
    # identify_interneurons: 20 s bins, 1000 iterations, alpha 1e-10, baseline vs last dose.
    return ResponderParams(method="two_window", direction="increase", bin_size=20.0, n_iter=1000,
                           alpha=1e-10)


def _published_features() -> FeatureParams:
    # clf_transfer: FullACG + ReferenceWaveform, normalised per chip; ACG +-100 ms, 1 ms bins.
    return FeatureParams(acg_bin_size=0.001, acg_lag=0.1, normalization_var="ChipID")


class PublishedParams(BaseModel):
    """Parameters of the published method; defaults are those of the reference run."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    responders: ResponderParams = Field(default_factory=_published_responders)
    features: FeatureParams = Field(default_factory=_published_features)
    # umap_params (clf_transfer.m)
    label_umap_dims: int = Field(default=10, gt=0)
    label_umap_neighbors: int = Field(default=50, gt=1)
    umap_min_dist: float = 0.1
    umap_spread: float = 1.0
    # outlier_params (clf_transfer.m)
    iforest_contamination: float = Field(default=0.5, gt=0, le=0.5)
    iforest_observations: int = Field(default=50, gt=1)  # NumObservationsPerLearner
    iforest_learners: int = Field(default=100, gt=0)  # MATLAB / sklearn default
    counterexample_percentile: float = Field(default=80.0, gt=0, lt=100)
    # supervised_umap.m (non-MLP branch)
    classifier_umap_dims: int = Field(default=2, gt=0)
    classifier_umap_neighbors: int = Field(default=100, gt=1)
    min_candidates: int = Field(default=10, gt=0)  # fewer inliers: no classification
    seed: int = 42


def published_2026() -> PublishedParams:
    """Preset ``published_2026``: the parameters of the published reference run."""
    return PublishedParams()


@dataclass
class PublishedResult:
    units: pd.DataFrame  # label, p_inhibitory (NaN), confidence, responsive, candidate, seed, ...
    responders: pd.DataFrame
    features: Any
    train_embedding: np.ndarray | None = None  # classifier UMAP of the training units
    test_embedding: np.ndarray | None = None
    label_embedding: np.ndarray | None = None  # 10-D UMAP of the training pool
    params: PublishedParams = field(default_factory=PublishedParams)


def _umap_cls():
    try:
        import umap
    except ImportError as e:  # pragma: no cover - depends on the environment
        raise ImportError("The published_2026 method needs umap-learn; install it with "
                          "`pip install deephys[published]`") from e
    return umap.UMAP


def _umap(p: PublishedParams, n_components: int, n_neighbors: int, n: int, seed: int):
    return _umap_cls()(n_components=n_components, n_neighbors=int(max(2, min(n_neighbors, n - 1))),
                       min_dist=p.umap_min_dist, spread=p.umap_spread, random_state=seed,
                       n_jobs=1)


def isolation_inliers(coords: np.ndarray, p: PublishedParams, seed: int) -> np.ndarray:
    """Inlier mask of an isolation forest (MATLAB ``iforest``; ``~tf`` is the inlier flag)."""
    from sklearn.ensemble import IsolationForest

    forest = IsolationForest(n_estimators=p.iforest_learners,
                             max_samples=min(p.iforest_observations, len(coords)),
                             contamination=p.iforest_contamination, random_state=seed)
    return forest.fit_predict(coords) == 1


def generate_train_labels(coords: np.ndarray, candidate: np.ndarray, p: PublishedParams,
                          rng: np.random.Generator, forest_seed: int):
    """Training units in the label embedding (MATLAB ``generate_train_labels``).

    ``coords``: label-UMAP coordinates of the training pool; ``candidate``: bool per row.
    Returns ``(inhibitory_rows, excitatory_rows)`` as row indices of ``coords``.
    """
    cand_rows = np.flatnonzero(candidate)
    inlier = isolation_inliers(coords[cand_rows], p, forest_seed)
    inh = cand_rows[inlier]
    if inh.size == 0:
        return inh, np.zeros(0, int)
    centroid = coords[inh].mean(axis=0)
    dists = np.linalg.norm(coords - centroid, axis=1)
    threshold = np.percentile(dists[inh], p.counterexample_percentile)
    far = np.setdiff1d(np.flatnonzero(dists > threshold), inh)
    n_ex = min(inh.size, far.size)
    if n_ex < inh.size:
        log.warning("only %d counterexamples for %d inhibitory training units", far.size, inh.size)
    exc = np.sort(rng.choice(far, size=n_ex, replace=False)) if n_ex else far[:0]
    return inh, exc


def run_published(inputs: CellTypeInputs, params: PublishedParams | None = None, *,
                  candidate_cultures: Sequence[str] | None = None,
                  training_cultures: Sequence[str] | None = None,
                  controls: pd.Series | None = None) -> PublishedResult:
    """Run the published_2026 method.

    ``candidate_cultures``: cultures whose responders are candidates (MATLAB: AAV 128 only);
    default all. ``training_cultures``: cultures whose units form the training pool (MATLAB:
    the cultures of the training batch); default the candidate cultures. All other units are
    classified by transfer into the supervised embedding.
    """
    from .features import build_features
    from .responders import call_responders

    p = params or PublishedParams()
    _umap_cls()  # fail early with the install hint
    units = inputs.units.copy()
    keys = units.index.to_numpy()
    n = len(keys)
    culture = units["culture"].astype(str).to_numpy()

    resp = call_responders(inputs.rates, p.responders, counts=inputs.counts, seed=p.seed,
                           controls=controls).reindex(keys)
    responsive = resp["responsive"].fillna(False).astype(bool).to_numpy()
    eligible = np.ones(n, bool) if candidate_cultures is None else np.isin(culture, list(candidate_cultures))
    candidates = responsive & eligible
    in_pool = eligible if training_cultures is None else np.isin(culture, list(training_cultures))
    log.info("published_2026: %d responders, %d candidates", responsive.sum(), candidates.sum())

    groups = units["norm_group"].to_numpy() if "norm_group" in units and units["norm_group"].notna().all() else None
    feats = build_features(inputs.waveforms, inputs.waveform_sr, inputs.acgs, inputs.acg_bin_size,
                           inputs.acg_lag, norm_groups=groups, params=p.features,
                           spike_trains=inputs.spike_trains)
    X = feats.X
    finite = np.isfinite(X).all(axis=1)
    if not finite.all():
        log.warning("%d units without finite features are left unclassified", (~finite).sum())

    out = pd.DataFrame(index=units.index)
    out["culture"] = culture
    out["responsive"] = responsive
    out["candidate"] = candidates
    for col in ("label", "p_inhibitory", "confidence"):
        out[col] = np.nan
    out["seed"] = ""
    out["training"] = False
    result = PublishedResult(units=out, responders=resp, features=feats, params=p)

    pool = np.flatnonzero(in_pool & finite)
    pool_cand = candidates[pool]
    if pool_cand.sum() < p.min_candidates or (~pool_cand).sum() == 0:
        log.warning("published_2026: %d candidates in the training pool (need %d); "
                    "no units are classified", pool_cand.sum(), p.min_candidates)
        return result

    # generate_train_labels
    label_umap = _umap(p, p.label_umap_dims, p.label_umap_neighbors, pool.size,
                       int_seed(p.seed, "published", "label_umap"))
    coords = label_umap.fit_transform(X[pool])
    result.label_embedding = coords
    inh, exc = generate_train_labels(coords, pool_cand, p, make_rng(p.seed, "published", "counterexamples"),
                                        int_seed(p.seed, "published", "iforest"))
    if inh.size < p.min_candidates or exc.size == 0:
        log.warning("published_2026: %d inhibitory / %d excitatory training units after "
                    "outlier removal; no units are classified", inh.size, exc.size)
        return result
    train = np.concatenate([pool[exc], pool[inh]])
    y_train = np.concatenate([np.full(exc.size, 1), np.full(inh.size, 2)])
    order = np.argsort(train)
    train, y_train = train[order], y_train[order]

    # classify_units / supervised_umap: fit on the training units, transform the rest
    clf = _umap(p, p.classifier_umap_dims, p.classifier_umap_neighbors, train.size,
                int_seed(p.seed, "published", "supervised_umap"))
    train_emb = clf.fit_transform(X[train], y=y_train)
    test = np.setdiff1d(np.flatnonzero(finite), train)
    labels = np.full(n, np.nan)
    labels[train] = y_train
    if test.size:
        from scipy.spatial import cKDTree

        test_emb = clf.transform(X[test])
        _, nearest = cKDTree(train_emb).query(test_emb, k=1)  # match_supervisors = 3
        labels[test] = y_train[nearest]
        result.test_embedding = test_emb
    result.train_embedding = train_emb

    out["label"] = labels
    out.loc[out.index[train], "confidence"] = 1.0  # as MATLAB: 1 for training units
    out.loc[out.index[train], "training"] = True
    role = np.full(n, "", dtype=object)
    role[train[y_train == 2]] = "inhibitory_seed"
    role[train[y_train == 1]] = "excitatory_seed"
    out["seed"] = role
    return result
