"""Normalisation transformers against the MATLAB reference and for label leakage."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import sklearn
from golden_io import list_cases, load_case
from scipy.io import loadmat
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold, cross_validate
from sklearn.pipeline import make_pipeline

from deephys.ml.normalize import (
    Bridge,
    Clip,
    ComBat,
    GlobalZScore,
    GroupZScore,
    MaxAbsScale,
    combat_apply,
    combat_fit,
    make_normalization,
    zscore_by_group,
)

ATOL = 1e-10
REF = Path(__file__).parent / "data" / "normalization_reference.mat"


@pytest.fixture
def routing():
    with sklearn.config_context(enable_metadata_routing=True):
        yield


def assert_same(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    assert a.shape == b.shape
    np.testing.assert_array_equal(np.isnan(a), np.isnan(b))
    np.testing.assert_allclose(a, b, atol=ATOL, rtol=0, equal_nan=True)


def vec(v):
    if isinstance(v, str):  # string lists are exported as JSON
        v = json.loads(v)
    return np.asarray(v).ravel()


# --------------------------------------------------------------- golden: ComBat


@pytest.mark.golden
@pytest.mark.parametrize("case", list_cases("ComBat") or ["_missing"])
def test_combat_golden(case):
    g = load_case("ComBat", case)
    X, batch = g.inputs["X"], g.inputs["batch"]
    cov = g.inputs.get("covariate")
    est = ComBat()
    out = est.fit_transform(X, groups=vec(batch), covariate=None if cov is None else vec(cov))
    assert_same(out, g.outputs["X_out"])
    ref = g.outputs["fit"]
    rb = ref["batches"]
    rb = json.loads(rb) if isinstance(rb, str) else [str(int(b)) for b in vec(rb)]
    assert list(est.fit_["batches"]) == [str(b) for b in rb]
    assert_same(est.fit_["alpha"], vec(ref["alpha"]))
    assert_same(est.fit_["sigma"], vec(ref["sigma"]))
    assert_same(est.fit_["gamma_star"], ref["gamma_star"])
    assert_same(est.fit_["delta_star"], ref["delta_star"])
    assert_same(est.transform(X, groups=vec(batch)), g.outputs["X_out"])
    if "X_new" in g.inputs:
        out = est.transform(g.inputs["X_new"], groups=vec(g.inputs["batch_new"]))
        assert_same(out, g.outputs["X_new_out"])


@pytest.mark.golden
def test_combat_unseen_batch_matches_matlab_own_estimate():
    g = load_case("ComBat", "transform_unseen_batch")
    batch, bn, Xn = vec(g.inputs["batch"]), vec(g.inputs["batch_new"]), g.inputs["X_new"]
    assert not set(bn) & set(batch)
    est = ComBat().fit(g.inputs["X"], groups=batch)
    assert_same(est.transform(Xn, groups=bn), g.outputs["X_new_out"])
    # without groups all rows form one unseen batch: the same here
    assert_same(est.transform(Xn), g.outputs["X_new_out"])
    ident = ComBat(unseen="identity").fit(g.inputs["X"], groups=batch)
    assert_same(ident.transform(Xn, groups=bn), Xn)


# ---------------------------------------------------------- golden: zscoreByGroup


def _stats(s):
    grp = s["Group"]
    return {"Group": json.loads(grp) if isinstance(grp, str) else list(grp), "Mu": s["Mu"], "SD": s["SD"]}


@pytest.mark.golden
@pytest.mark.parametrize("case", list_cases("zscoreByGroup") or ["_missing"])
def test_zscore_by_group_golden(case):
    g = load_case("zscoreByGroup", case)
    const = g.options["ConstantAs"]
    const = np.nan if const is None else const
    if case == "apply_stored_stats":
        out, _, _ = zscore_by_group(
            g.inputs["X"], vec(g.inputs["groups"]), constant_as=const, stats=_stats(g.inputs["stats"])
        )
        assert_same(out, g.outputs["X"])
        return
    is_ref = g.inputs.get("is_ref")
    is_ref = None if is_ref is None else vec(is_ref).astype(bool)
    out, fb, stats = zscore_by_group(g.inputs["X"], vec(g.inputs["groups"]), is_ref, g.options["min_ref"], const)
    assert_same(out, g.outputs["X"])
    assert fb == [int(i) for i in vec(g.outputs["fallback"])]
    assert_same(stats["Mu"], g.outputs["stats"]["Mu"])
    assert_same(stats["SD"], g.outputs["stats"]["SD"])
    tr = Bridge(min_ref=g.options["min_ref"], constant_as=const)
    assert_same(tr.fit_transform(g.inputs["X"], groups=vec(g.inputs["groups"]), is_ref=is_ref), g.outputs["X"])
    assert tr.fallback_ == fb
    assert_same(tr.transform(g.inputs["X"], groups=vec(g.inputs["groups"])), g.outputs["X"])


def test_bridge_unseen_group_modes():
    rng = np.random.default_rng(0)
    X, g = rng.normal(size=(40, 3)), np.repeat(["a", "b"], 20)
    new, gn = rng.normal(size=(10, 3)) + 5, np.repeat("c", 10)
    assert np.isnan(Bridge(unseen="nan").fit(X, groups=g).transform(new, groups=gn)).all()
    own = Bridge(unseen="own").fit(X, groups=g).transform(new, groups=gn)
    np.testing.assert_allclose(own.mean(axis=0), 0, atol=1e-12)
    with pytest.raises(ValueError):
        Bridge(unseen="error").fit(X, groups=g).transform(new, groups=gn)


# ----------------------------------------------- MATLAB-generated reference (.mat)
# Made by data/make_normalization_reference.m from NormalizationPipeline steps without a golden file.


@pytest.fixture(scope="module")
def ref():
    return loadmat(REF, squeeze_me=True, struct_as_record=False)


def test_group_zscore_matches_matlab(ref):
    for key in ("gz", "gz2"):  # NaNs, constant and all-missing columns, singleton and unseen groups
        r = ref[key]
        est = GroupZScore()
        assert_same(est.fit_transform(r.X, groups=r.g), r.Xo)
        assert_same(est.transform(r.Xn, groups=r.gn), r.Xno)


def test_global_steps_match_matlab(ref):
    go = ref["go"]
    for est, r in [(GlobalZScore(), ref["gl"]), (MaxAbsScale(), ref["ma"]), (Clip(range=2), ref["cl"])]:
        assert_same(est.fit_transform(go.X), r.Xo)
        assert_same(est.transform(go.Xn), r.Xno)
    pipe = make_normalization("global_only")
    assert_same(pipe.fit_transform(go.X), go.Xo)
    assert_same(pipe.transform(go.Xn), go.Xno)


def test_full_pipelines_match_matlab(ref, routing):
    r, c = ref["gtg"], ref["ctg"]
    pipe = make_normalization("group_then_global")
    assert_same(pipe.fit_transform(r.X, groups=r.g), r.Xo)
    assert_same(pipe.transform(r.Xn, groups=r.gn), r.Xno)
    pipe = make_normalization("combat_then_global")
    assert_same(pipe.fit_transform(r.X, groups=r.g, covariate=c.cov), c.Xo)
    assert_same(pipe.transform(r.Xn, groups=r.gn), c.Xno)


# --------------------------------------------------------------- sklearn behaviour


def test_clone_and_feature_names():
    X = pd.DataFrame(np.random.default_rng(1).normal(size=(30, 3)), columns=list("abc"))
    est = clone(ComBat(unseen="identity")).fit(X, groups=np.repeat([1, 2, 3], 10))
    assert list(est.get_feature_names_out()) == ["a", "b", "c"]
    assert est.unseen == "identity"


def test_missing_groups_at_fit_raises():
    with pytest.raises(ValueError):
        GroupZScore().fit(np.zeros((4, 2)))


def test_unknown_step_raises():
    with pytest.raises(ValueError):
        make_normalization(["nope"])


# ------------------------------------------------------------ no label leakage


def _batch_data(rng, n_groups, per=12, f=6):
    g = np.repeat(np.arange(n_groups), per)
    off = rng.normal(scale=3, size=(n_groups, f))
    return rng.normal(size=(len(g), f)) + off[g], g


@pytest.mark.filterwarnings("ignore:ComBat covariate is confounded")
@pytest.mark.parametrize("step", ["combat", "group", "bridge"])
@pytest.mark.parametrize("model", ["logreg", "rf"])
def test_random_labels_give_chance_accuracy(routing, step, model):
    """Normalisation inside the pipeline, grouped CV: random labels stay at chance."""
    scores = []
    for seed in range(3):
        rng = np.random.default_rng(seed)
        X, g = _batch_data(rng, 40)
        row_labels = rng.integers(0, 2, size=len(g))
        recording_labels = rng.integers(0, 2, size=g.max() + 1)[g]
        for target in (row_labels, recording_labels):
            norm = {"combat": ComBat(protect_target=True), "group": GroupZScore(), "bridge": Bridge(min_ref=5)}[step]
            clf = LogisticRegression() if model == "logreg" else RandomForestClassifier(30, random_state=0)
            pipe = make_pipeline(norm, GlobalZScore(), clf)
            res = cross_validate(pipe, X, target, cv=GroupKFold(5), params={"groups": g})
            scores.append(res["test_score"].mean())
    assert abs(np.mean(scores) - 0.5) < 0.06, scores


def test_transform_uses_neither_labels_nor_other_rows_of_the_fold():
    rng = np.random.default_rng(5)
    X, g = _batch_data(rng, 10)
    tr, te = g < 8, g >= 8
    fit = combat_fit(X[tr], g[tr])
    a = combat_apply(X[te], g[te], fit)
    est = ComBat(protect_target=True).fit(X[tr], rng.integers(0, 2, tr.sum()), groups=g[tr])
    b = est.transform(X[te], groups=g[te])
    # the correction of a held-out batch depends on that batch only
    one = g[te] == 8
    assert_same(est.transform(X[te][one], groups=g[te][one]), b[one])
    assert_same(ComBat().fit(X[tr], groups=g[tr]).transform(X[te], groups=g[te]), a)
