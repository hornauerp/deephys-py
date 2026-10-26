"""published_2026: isolation forest + supervised UMAP (needs umap-learn)."""

import numpy as np
import pytest

pytest.importorskip("umap")

from test_pipeline import _make_inputs  # noqa: E402

from deephys.celltype.features import FeatureParams  # noqa: E402
from deephys.celltype.published import PublishedParams, published_2026, run_published  # noqa: E402


def _params(**kw):
    return PublishedParams(features=FeatureParams(acg_smoothing=0.0, acg_bin_size=0.0005,
                                                  normalization_var="culture"),
                           min_candidates=5, **kw)


@pytest.fixture(scope="module")
def result():
    inputs, truth = _make_inputs()
    return run_published(inputs, _params(), candidate_cultures=["C0", "C1", "C2", "C3"]), truth


def test_defaults_are_reference_run():
    p = published_2026()
    r = p.responders
    assert (r.method, r.direction, r.bin_size, r.n_iter, r.alpha) == ("two_window", "increase", 20.0, 1000, 1e-10)
    assert (p.features.acg_bin_size, p.features.acg_lag) == (0.001, 0.1)
    assert (p.label_umap_dims, p.label_umap_neighbors, p.umap_min_dist, p.umap_spread) == (10, 50, 0.1, 1.0)
    assert (p.iforest_contamination, p.iforest_observations, p.counterexample_percentile) == (0.5, 50, 80.0)
    assert (p.classifier_umap_dims, p.classifier_umap_neighbors) == (2, 100)
    with pytest.raises(Exception):
        p.seed = 1
    with pytest.raises(Exception):
        PublishedParams(bogus=1)


def test_recovers_inhibitory_units(result):
    res, truth = result
    u = res.units
    lab = u["label"].notna()
    assert lab.mean() > 0.95
    assert (u.loc[lab, "label"] == truth[lab]).mean() > 0.9
    tr = u[u["training"]]
    assert (tr["seed"] == "inhibitory_seed").sum() == (tr["seed"] == "excitatory_seed").sum() > 5
    assert (tr["label"] == truth[tr.index]).mean() > 0.9
    assert set(u.columns) >= {"culture", "responsive", "candidate", "label", "p_inhibitory", "seed"}


def test_reproducible_from_seed(result):
    res, _ = result
    inputs, _ = _make_inputs()
    again = run_published(inputs, _params(), candidate_cultures=["C0", "C1", "C2", "C3"])
    np.testing.assert_array_equal(again.units["label"].to_numpy(), res.units["label"].to_numpy())


def test_candidates_restricted_to_candidate_cultures():
    inputs, truth = _make_inputs(seed=1)
    res = run_published(inputs, _params(), candidate_cultures=["C0", "C1"])
    u = res.units
    assert not u.loc[~u["culture"].isin(["C0", "C1"]), "candidate"].any()
    assert u["training"].any() and u.loc[u["training"], "culture"].isin(["C0", "C1"]).all()
    # units of the other cultures are classified by transfer
    assert u.loc[u["culture"].isin(["C2", "C3"]), "label"].notna().mean() > 0.95


def test_too_few_candidates_is_graceful(caplog):
    inputs, _ = _make_inputs(n_cultures=2, n_per=40)
    inputs.rates["firing_rate"] = 1.0
    inputs.counts = lambda k, r, b: np.random.default_rng(0).poisson(0.5, int(600 / b)).astype(float)
    res = run_published(inputs, _params(), candidate_cultures=["C0"])
    assert res.units["label"].isna().all() and not res.units["training"].any()
    assert "no units are classified" in caplog.text
