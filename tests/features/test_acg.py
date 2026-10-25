import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parents[1]))
from golden_io import list_cases, load_case  # noqa: E402

from deephys.features.acg import compute_acg, n_bins_of, round_half_away  # noqa: E402
from deephys.features.registry import FeatureContext, compute_families  # noqa: E402


@pytest.mark.parametrize("case", list_cases("computeACG"))
def test_golden_counts_exact(case):
    g = load_case("computeACG", case)
    o = g.options
    a = compute_acg(g.inputs["spike_times"].ravel(), o["bin_size"], o["lag"], o["sampling_rate"])
    assert a.shape == g.outputs["acg"].ravel().shape
    np.testing.assert_array_equal(a, g.outputs["acg"].ravel())  # integer counts: exact


def test_golden_cases_exported():
    assert len(list_cases("computeACG")) == 3


def test_round_half_away():
    np.testing.assert_array_equal(round_half_away([0.5, 1.5, 2.5, -0.5, -2.5, 0.49]), [1, 2, 3, -1, -3, 0])


def test_grid_and_empty_trains():
    for bin_s, lag in [(0.0005, 0.1), (0.001, 0.05), (0.002, 0.3)]:
        n = n_bins_of(bin_s, lag)
        assert n == round(lag / bin_s) * 2 + 1
        assert compute_acg(np.empty(0), bin_s, lag).shape == (n,)
        assert not compute_acg(np.array([1.0]), bin_s, lag).any()


def test_matches_brute_force_pair_counting():
    rng = np.random.default_rng(1)
    t = np.sort(rng.uniform(0, 5, 300))
    a = compute_acg(t, 0.001, 0.05, 20000)
    s = np.round(t * 20000)  # sample times
    d = (s[None, :] - s[:, None])[~np.eye(t.size, dtype=bool)]
    keep = np.abs(d) < 20 * 50.5  # strictly inside the last edge (50.5 bins of 20 samples)
    b = np.bincount((50 + np.floor(0.5 + d[keep] / 20)).astype(int), minlength=101)[::-1]
    # pairs exactly on the last edge are asymmetric in the engine; the interior must agree
    np.testing.assert_array_equal(a[1:-1], b[1:-1])


def _ctx(parent=True):
    rng = np.random.default_rng(2)
    full = {u: np.sort(rng.uniform(0, 60, 200 + 50 * u)) for u in (3, 5, 9)}
    piece = {u: t[t < 20] for u, t in full.items()}
    piece[9] = np.empty(0)
    return FeatureContext(unit_ids=np.array([3, 5, 9]), spike_times=piece, duration=20.0,
                          sampling_frequency=20000.0, parent_spike_times=full if parent else None,
                          parent_duration=60.0)


def test_family_via_compute_families():
    res = compute_families(_ctx(), ["acg"])["acg"]
    assert res.unit is None
    acg, par = res.arrays["acg"], res.arrays["parent_acg"]
    assert acg.values.shape == par.values.shape == (3, 401)
    assert acg.coords.shape == (401,) and acg.unit == "s"
    assert acg.coords[0] == pytest.approx(-0.1) and acg.coords[200] == 0 and acg.coords[-1] == pytest.approx(0.1)
    np.testing.assert_array_equal(acg.coords, par.coords)
    # peak-normalised; a unit without spikes in the piece is all zeros (not NaN)
    assert acg.values[:2].max(axis=1) == pytest.approx([1, 1])
    assert not acg.values[2].any()
    assert par.values.max(axis=1) == pytest.approx([1, 1, 1])


def test_parent_differs_from_piece_and_matches_direct():
    ctx = _ctx()
    res = compute_families(ctx, ["acg"])["acg"].arrays
    assert not np.allclose(res["acg"].values[0], res["parent_acg"].values[0])
    raw = compute_acg(ctx.parent_spike_times[3], 0.0005, 0.1, 20000.0)
    np.testing.assert_allclose(res["parent_acg"].values[0], raw / raw.max())


def test_params_and_missing_parent():
    res = compute_families(_ctx(), ["acg"], {"acg": {"bin_size_s": 0.001, "lag_s": 0.05, "parent": False}})["acg"]
    assert res.arrays["acg"].values.shape == (3, 101) and "parent_acg" not in res.arrays
    assert "parent_acg" not in compute_families(_ctx(parent=False), ["acg"])["acg"].arrays
    ctx = _ctx()
    del ctx.parent_spike_times[5]
    par = compute_families(ctx, ["acg"])["acg"].arrays["parent_acg"].values
    assert np.isnan(par[1]).all() and not np.isnan(par[0]).any()
