"""Composition against the MATLAB reference (data/composition_reference.mat) and simulations."""

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import scipy.io as sio

from deephys.celltype import composition as comp

REF = Path(__file__).parent / "data" / "composition_reference.mat"


@pytest.fixture(scope="module")
def ref():
    d = sio.loadmat(REF, squeeze_me=True, struct_as_record=False)
    return SimpleNamespace(**{k: x for k, x in d.items() if not k.startswith('__')})


def v(a):
    return np.atleast_1d(np.asarray(a, float)).ravel()


@pytest.mark.parametrize("k", [1, 2, 3])
def test_adjust_class_prior_matches_matlab(ref, k):
    r = getattr(ref, f"adj{k}")
    q, post, n_iter = comp.adjust_class_prior(v(r.p), float(r.pi))
    np.testing.assert_allclose(q, float(r.prior), rtol=1e-8, atol=1e-12)
    np.testing.assert_allclose(post, v(r.post), rtol=1e-8, atol=1e-12)
    assert n_iter == int(r.n_iter)


def test_adjust_class_prior_empty():
    assert np.isnan(comp.adjust_class_prior([], 0.5)[0])


def test_select_confident_matches_matlab(ref):
    r = ref.conf
    lab, kept, err = comp.select_confident(v(r.p), v(r.ns), float(r.min_p), float(r.min_spikes))
    np.testing.assert_array_equal(kept, v(r.kept).astype(bool))
    np.testing.assert_allclose(lab, v(r.labels), equal_nan=True)
    np.testing.assert_allclose(err, float(r.err), rtol=1e-12)


def test_select_confident_none_kept():
    lab, kept, err = comp.select_confident([0.5, 0.6], [10, 10], 0.9, 0)
    assert not kept.any() and np.isnan(err) and np.isnan(lab).all()


def test_confident_labels_sources():
    p = np.array([0.95, 0.05, 0.5, np.nan, 0.9])
    lab, info = comp.confident_labels(p, [100, 100, 100, 100, 5], min_probability=0.8, min_spikes=10)
    np.testing.assert_allclose(lab, [2, 1, np.nan, np.nan, np.nan], equal_nan=True)
    assert info["Coverage"] == pytest.approx(0.4) and info["ExpectedError"] == pytest.approx(0.05)
    _, g = comp.confident_labels(p, source="graph")
    assert np.isnan(g["ExpectedError"])
    gp = comp.graph_probability([1, 2, np.nan], [0.9, 0.7, 0.5])
    np.testing.assert_allclose(gp, [0.1, 0.7, np.nan], equal_nan=True)


def test_em_on_matlab_probabilities(ref):
    # EM per group given the classifier's probabilities: exact
    r = ref.comp
    p, groups = v(r.p), v(r.groups)
    pi_tr = float(np.mean(v(r.y) == 2))
    for gi, g in enumerate(np.unique(groups)):
        rows = groups == g
        q, _, _ = comp.adjust_class_prior(p[rows], pi_tr)
        np.testing.assert_allclose(q, v(r.frac)[gi], rtol=1e-8)
        np.testing.assert_allclose(np.mean(p[rows] > 0.5), v(r.counted)[gi], rtol=1e-12)
        np.testing.assert_allclose(comp._posterior(p[rows], q, pi_tr), v(r.post)[rows], rtol=1e-8)


def test_class_composition_close_to_matlab(ref):
    # classifier (fitclinear tolerance) and cross-fit folds differ: statistical agreement
    r = ref.comp
    tr = v(r.tr).astype(int) - 1
    T, post, p, _ = comp.estimate_class_composition(
        v(r.Z).reshape(400, -1) if v(r.Z).size == 2000 else np.asarray(r.Z), tr, v(r.y),
        v(r.groups), n_boot=50, seed=3)
    # out-of-fold probabilities of training units depend on the random fold assignment
    assert np.mean(np.abs(T["Fraction"].to_numpy() - v(r.frac))) < 0.08
    nontrain = np.setdiff1d(np.arange(400), tr)
    np.testing.assert_allclose(p[nontrain], v(r.p)[nontrain], atol=2e-3)


def test_label_propagation_matches_matlab(ref):
    from deephys.celltype.external import propagate_labels

    r = ref.prop
    F, unr, conv, n_iter = propagate_labels(
        np.asarray(r.G), v(r.seeds).astype(int) - 1, v(r.sy), max_iter=500, tol=1e-9)
    np.testing.assert_allclose(F, np.asarray(r.F), rtol=1e-8, atol=1e-12)
    np.testing.assert_array_equal(unr, v(r.unreached).astype(bool))
    assert n_iter == int(r.n_iter)


def _simulate(fractions, n_per, rng, shift=0.0, sep=2.0):
    groups = np.repeat(np.arange(len(fractions)), n_per)
    lab = 1 + (rng.random(groups.size) < np.asarray(fractions)[groups])
    X = rng.normal(size=(groups.size, 6))
    X[:, 0] += sep * (lab - 1.5) + shift
    return X, groups, lab


def test_composition_recovers_fractions_with_miscalibration():
    rng = np.random.default_rng(0)
    fr = np.array([0.1, 0.2, 0.3, 0.45, 0.6, 0.15, 0.35, 0.5])
    X, groups, lab = _simulate(fr, 300, rng)
    # balanced seeds from the class extremes (typical units): probabilities are miscalibrated
    idx = np.arange(X.shape[0])
    exc = idx[(lab == 1) & (X[:, 0] < -1.2)][:150]
    inh = idx[(lab == 2) & (X[:, 0] > 1.2)][:150]
    tr = np.r_[exc, inh]
    res = comp.estimate_composition(X, groups, tr, lab[tr], n_components=6, n_boot=40,
                                    seeds_are_known=False)
    est = res.table["Fraction"].to_numpy()
    true = np.array([np.mean(lab[groups == g] == 2) for g in range(8)])
    assert np.mean(np.abs(est - true)) < 0.05
    assert res.table["CILow"].le(res.table["Fraction"]).all()
    assert res.table["Fraction"].le(res.table["CIHigh"]).all()
    nt = np.setdiff1d(idx, tr)[:20]
    np.testing.assert_allclose(res.model.score(X[nt]), res.raw_probability[nt], atol=1e-6)


def test_known_seeds_are_counted_with_their_label():
    rng = np.random.default_rng(1)
    X, groups, lab = _simulate([0.3, 0.3], 200, rng)
    tr = np.r_[np.flatnonzero(lab == 1)[:30], np.flatnonzero(lab == 2)[:30]]
    res = comp.estimate_composition(X, groups, tr, lab[tr], n_components=6, n_boot=10)
    assert res.training == "seeds" and res.n_train == 60
    assert res.table["NUnits"].sum() == 400


def test_reliability_helpers():
    counts = [25, 50, 100, 200]
    assert comp.min_spikes_from_agreement(counts, [0.7, 0.95, 0.85, 0.97], 0.9) == 200
    assert comp.min_spikes_from_agreement(counts, [0.95, 0.96, 0.97, 0.99], 0.9) == 25
    assert np.isnan(comp.min_spikes_from_agreement(counts, [0.7, 0.8, 0.85, 0.5], 0.9))
    row = comp.reliability_row([0.9, 0.1, 0.6, 0.3], [0.85, 0.95, 0.55, 0.2])
    assert row["Agreement"] == 0.75 and row["FlipToConfident"] == 0.25


def test_spike_count_reliability_runs():
    rng = np.random.default_rng(2)
    trains = [np.sort(rng.random(int(n))) for n in rng.integers(100, 2000, 80)]

    def score(tr, idx):
        r = np.array([len(t) for t in tr], float)
        return 1 / (1 + np.exp(-(r - 500) / 300))

    out = comp.spike_count_reliability(trains, score, counts=[25, 100], seed=1)
    assert list(out["Table"]["Count"]) == [25, 100]
    assert out["Table"]["NUnits"].notna().all()
