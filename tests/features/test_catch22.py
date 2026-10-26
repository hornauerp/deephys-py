import builtins

import numpy as np
import pytest

from deephys.features.catch22 import (CATCH22_NAMES, UNIT_COLUMNS, Catch22Params, binned_counts,
                                      catch22, catch22_features)
from deephys.features.registry import REGISTRY, FeatureContext, compute_families


def _ctx(seed=0, duration=60.0):
    rng = np.random.default_rng(seed)
    ids = np.array([3, 5, 8])
    trains = {3: np.sort(rng.uniform(0, duration, 400)), 5: np.sort(rng.uniform(0, duration, 90)),
              8: np.array([1.0, 2.0])}  # too few spikes
    return FeatureContext(unit_ids=ids, spike_times=trains, duration=duration,
                          sampling_frequency=20000.0)


def test_names_and_registration():
    assert len(CATCH22_NAMES) == 22 and "DN_Mean" not in CATCH22_NAMES
    assert UNIT_COLUMNS[0] == "SC_DN_HistogramMode_5"
    assert REGISTRY["catch22"].version == "1"


def test_binned_counts_like_histcounts():
    t = np.array([0.0, 0.05, 0.1, 0.1999, 0.25, 0.3])  # 0.3 = last edge, in the last bin
    b = binned_counts(t, 0.3, 0.1)
    np.testing.assert_array_equal(b, [2, 2, 2])
    assert binned_counts(np.array([0.5]), 0.3, 0.1).sum() == 0  # outside: dropped
    assert binned_counts(np.empty(0), 10.0, 0.1).shape == (100,)


def test_missing_package_raises_clear_error(monkeypatch):
    real = builtins.__import__

    def fake(name, *a, **k):
        if name == "pycatch22":
            raise ImportError("no module")
        return real(name, *a, **k)

    monkeypatch.setattr(builtins, "__import__", fake)
    with pytest.raises(ImportError, match="pycatch22"):
        catch22(_ctx(), Catch22Params())


def test_family_columns_and_values():
    pycatch22 = pytest.importorskip("pycatch22")
    ctx = _ctx()
    res = compute_families(ctx, ["catch22"])["catch22"]
    assert list(res.unit.columns) == list(UNIT_COLUMNS)
    assert list(res.network) == list(CATCH22_NAMES)
    assert res.unit.loc[8].isna().all()
    # unit 3 against pycatch22 on the binned counts
    x = binned_counts(ctx.spike_times[3], ctx.duration, 0.1)
    want = pycatch22.catch22_all(x.tolist(), catch24=False)
    assert want["names"] == list(CATCH22_NAMES)
    np.testing.assert_allclose(res.unit.loc[3].to_numpy(), want["values"], rtol=1e-12,
                               equal_nan=True)
    # network: pooled spikes
    pooled = np.sort(np.concatenate(list(ctx.spike_times.values())))
    xn = binned_counts(pooled, ctx.duration, 0.1)
    np.testing.assert_allclose(list(res.network.values()),
                               pycatch22.catch22_all(xn.tolist(), catch24=False)["values"],
                               rtol=1e-12, equal_nan=True)
    np.testing.assert_allclose(catch22_features(x), want["values"], rtol=1e-12)


def test_bin_size_changes_signal():
    pytest.importorskip("pycatch22")
    a = compute_families(_ctx(), ["catch22"])["catch22"].network
    b = compute_families(_ctx(), ["catch22"], {"catch22": {"bin_size_s": 0.5}})["catch22"].network
    assert a != b
