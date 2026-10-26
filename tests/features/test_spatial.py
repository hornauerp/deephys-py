from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import scipy.io as sio

from deephys.features import registry as reg
from deephys.features.registry import FamilyResult, FeatureContext, compute_families
from deephys.features.spatial import (SpatialParams, fit_exp_decay, is_label_column, spatial,
                                      spatial_burst_features, spatial_connectivity_features,
                                      spatial_ei_balance, spatial_features)

REF = Path(__file__).parent / "data" / "spatial_reference.mat"


@pytest.fixture(scope="module")
def ref():
    return sio.loadmat(REF, squeeze_me=True, struct_as_record=False)


def _s(ref, name):
    """MATLAB table-as-struct to a dict of arrays (empty struct: {})."""
    x = ref[name]
    if not hasattr(x, "_fieldnames"):
        return {}
    return {f: np.atleast_1d(getattr(x, f)).astype(float) for f in x._fieldnames}


def _check_network(got, want):
    assert list(got) == list(want)
    for k in want:
        np.testing.assert_allclose(got[k], want[k][0], rtol=1e-9, atol=1e-12, equal_nan=True,
                                   err_msg=k)


def _check_unit(got, want):
    assert list(got.columns) == list(want)
    for k in want:
        np.testing.assert_allclose(got[k].to_numpy(), want[k], rtol=1e-9, atol=1e-12,
                                   equal_nan=True, err_msg=k)


def _inputs(ref):
    return (np.atleast_2d(ref["coords"]), np.asarray(ref["xy"], float),
            np.asarray(ref["labels"], float), np.asarray(ref["fr"], float),
            np.asarray(ref["W"], float))


def test_core_with_labels(ref):
    coords, xy, labels, fr, _ = _inputs(ref)
    nw, unit = spatial_features(xy, coords, labels, fr, nn_k=5, ripley_enable=True)
    _check_network(nw, _s(ref, "core_lab"))
    _check_unit(unit, _s(ref, "core_lab_unit"))


def test_core_without_labels(ref):
    coords, xy, _, fr, _ = _inputs(ref)
    nw, unit = spatial_features(xy, coords, None, fr, nn_k=3)
    _check_network(nw, _s(ref, "core_nolab"))
    _check_unit(unit, _s(ref, "core_nolab_unit"))


def test_core_few_units(ref):
    coords, xy, labels, fr, _ = _inputs(ref)
    nw, unit = spatial_features(xy[:8], coords, labels[:8], fr[:8], ripley_enable=True)
    _check_network(nw, _s(ref, "core_small"))
    _check_unit(unit, _s(ref, "core_small_unit"))


@pytest.mark.parametrize("case,labels,flat,nn_k", [("conn_lab", True, False, 4),
                                                   ("conn_nolab", False, False, 5),
                                                   ("conn_flat", False, True, 5)])
def test_connectivity(ref, case, labels, flat, nn_k):
    _, xy, lab, _, W = _inputs(ref)
    if flat:
        W = np.asarray(ref["Wflat"], float)
    nw, nn = spatial_connectivity_features(xy, W, lab if labels else None, nn_k)
    _check_network(nw, _s(ref, case))
    np.testing.assert_allclose(nn, _s(ref, case + "_unit")["MeanFC_NearNeighbors"], rtol=1e-9,
                               atol=1e-12)
    assert np.isnan(nw["SpatialDecayTau"]) == flat


def _trains(ref):
    ids = np.atleast_1d(ref["ids"])
    t, u = np.atleast_1d(ref["spike_times"]), np.atleast_1d(ref["spike_units"])
    return [t[u == i] for i in ids]


@pytest.mark.parametrize("case,use_labels,min_units,empty", [("burst_lab", True, 5, False),
                                                             ("burst_nolab", False, 8, False),
                                                             ("burst_none", False, 5, True)])
def test_burst(ref, case, use_labels, min_units, empty):
    _, xy, labels, _, _ = _inputs(ref)
    t0, t1 = np.atleast_1d(ref["t_start"]), np.atleast_1d(ref["t_end"])
    if empty:
        t0 = t1 = np.empty(0)
    nw = spatial_burst_features(xy, _trains(ref), t0, t1, labels if use_labels else None,
                                min_units)
    _check_network(nw, _s(ref, case))
    if case == "burst_lab":
        assert np.isfinite(nw["MeanBurstPropagationSpeed"])


@pytest.mark.parametrize("case,kw", [("ei", {}),
                                     ("ei2", dict(kernel_bandwidth=60, grid_spacing=70))])
def test_ei_balance(ref, case, kw):
    _, xy, labels, _, _ = _inputs(ref)
    nw, viz = spatial_ei_balance(xy, labels, **kw)
    _check_network(nw, _s(ref, case))
    if case == "ei":
        np.testing.assert_allclose(viz["exc_fraction"], ref["ei_map"], rtol=1e-9, atol=1e-12,
                                   equal_nan=True)
        np.testing.assert_allclose(viz["grid_x"], ref["ei_gx"])


def test_ei_balance_needs_two_per_type():
    xy = np.random.default_rng(0).uniform(0, 500, (10, 2))
    nw, viz = spatial_ei_balance(xy, np.array([1, 2] + [np.nan] * 8))
    assert np.isnan(nw["SpatialEIMoransI"]) and viz == {}


def test_fit_exp_decay_recovers_tau():
    rng = np.random.default_rng(1)
    d = rng.uniform(20, 600, 300)
    w = 0.4 * np.exp(-d / 120) + 0.05 + 0.01 * rng.standard_normal(300)
    assert fit_exp_decay(d, w) == pytest.approx(120, rel=0.1)
    assert np.isnan(fit_exp_decay(d, -w))  # no decay: the fitted amplitude is negative


def test_label_columns():
    assert all(is_label_column(c) for c in
               ("CentroidSpread_E", "SpatialDecayTau_EI", "SpatialMixingIndex", "FractionExcNN"))
    assert not any(is_label_column(c) for c in
                   ("ConvexHullArea", "DistFromCentroid", "SpatialFRMoransI", "RipleysL_max"))


def _ctx(ref, **over):
    coords, xy, _, fr, W = _inputs(ref)
    n = len(xy)
    refch = np.asarray(ref["ref"]).astype(int)
    templates = np.zeros((n, 20, len(coords)))
    templates[np.arange(n), 10, refch] = -1.0
    ids = np.atleast_1d(ref["ids"]).astype(int)
    kw = dict(unit_ids=ids, spike_times=dict(zip(ids.tolist(), _trains(ref))), duration=130.0,
              sampling_frequency=20000.0, templates_raw=templates, channel_locations=coords)
    kw.update(over)
    return FeatureContext(**kw), W, fr


def test_family_matches_function_outputs(ref):
    ctx, W, fr = _ctx(ref)
    n = len(W)
    bursts = pd.DataFrame({"T_start": np.atleast_1d(ref["t_start"]),
                           "T_end": np.atleast_1d(ref["t_end"])})
    # stand-ins for the dependencies, with the reference inputs
    ctx.results.update({
        "activity": FamilyResult(unit=pd.DataFrame({"FiringRate": fr}, index=pd.Index(ctx.unit_ids))),
        "sttc": FamilyResult(extra={"connectivity": {"wu": W}}),
        "bursts": FamilyResult(extra={"bursts": bursts})})
    res = spatial(ctx, SpatialParams(nn_k=3))
    nw = res.network
    core, conn = _s(ref, "core_nolab"), _s(ref, "conn_nolab")
    for k in ("ConvexHullArea", "ChipCoverage", "MeanPairwiseDistance", "CentroidSpread",
              "SpatialFRMoransI", "CenterPeripheryFR_ratio"):
        np.testing.assert_allclose(nw[k], core[k][0], rtol=1e-9, equal_nan=True, err_msg=k)
    for k in ("SpatialDecayTau", "DistanceFCCorrelation"):
        np.testing.assert_allclose(nw[k], conn[k][0], rtol=1e-9, equal_nan=True, err_msg=k)
    assert not any(is_label_column(c) for c in nw)
    assert np.isfinite(nw["BurstOriginDispersion"])
    assert list(res.unit.columns) == ["DistFromCentroid", "MeanFC_NearNeighbors"]
    assert res.unit.index.tolist() == ctx.unit_ids.tolist() and len(res.unit) == n
    np.testing.assert_allclose(res.unit["DistFromCentroid"],
                               _s(ref, "core_nolab_unit")["DistFromCentroid"])
    rip = spatial(ctx, SpatialParams(ripley_enable=True)).network
    assert {"RipleysL_max", "ClusterScale"} <= set(rip)


def test_family_runs_with_dependencies(ref):
    ctx, _, _ = _ctx(ref)
    out = compute_families(ctx, ["spatial"], {"sttc": {"n_surrogates": 5}})
    assert {"activity", "bursts", "sttc", "spatial"} <= set(out)
    assert reg.REGISTRY["spatial"].version == "1"
    assert {"ConvexHullArea", "SpatialDecayTau"} <= set(out["spatial"].network)


def test_family_without_locations(ref):
    ctx, _, _ = _ctx(ref, channel_locations=None)
    res = spatial(ctx, SpatialParams())
    assert res.network == {} and res.extra["skipped"]
