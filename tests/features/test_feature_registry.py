import numpy as np
import pandas as pd
import pytest

from deephys.features import registry as reg
from deephys.features.registry import (FamilyParams, FamilyResult, FeatureContext,
                                       compute_families, register)


class _P(FamilyParams):
    threshold: float = 1.0


@pytest.fixture
def toy_families(monkeypatch):
    monkeypatch.setattr(reg, "REGISTRY", {})
    monkeypatch.setattr(reg, "load_builtin_families", lambda: None)

    @register("toy_qc", "1", _P, ["unit"], filters_units=True)
    def toy_qc(ctx, p):
        n = pd.Series({int(u): len(ctx.spike_times[int(u)]) for u in ctx.unit_ids})
        return FamilyResult(unit=pd.DataFrame({"n": n}), mask=n >= p.threshold)

    @register("toy_rate", "1", _P, ["unit", "network"])
    def toy_rate(ctx, p):
        rate = pd.Series({int(u): len(ctx.spike_times[int(u)]) / ctx.duration for u in ctx.unit_ids})
        return FamilyResult(unit=pd.DataFrame({"rate": rate}), network={"mean_rate": rate.mean()})

    @register("toy_dep", "2", _P, ["network"], depends_on=["toy_rate"])
    def toy_dep(ctx, p):
        return FamilyResult(network={"max_rate": ctx.results["toy_rate"].unit["rate"].max()})


def _ctx():
    trains = {0: np.array([0.1]), 1: np.arange(5) * 0.1, 2: np.arange(10) * 0.1}
    return FeatureContext(unit_ids=np.array([0, 1, 2]), spike_times=trains, duration=1.0,
                          sampling_frequency=1e4)


def test_filters_apply_before_other_families(toy_families):
    res = compute_families(_ctx(), ["toy_dep", "toy_qc"], {"toy_qc": {"threshold": 2}})
    assert list(res) == ["toy_qc", "toy_rate", "toy_dep"]
    assert list(res["toy_rate"].unit.index) == [1, 2]
    assert res["toy_dep"].network["max_rate"] == 10
    assert res["toy_qc"].unit.shape[0] == 3


def test_params_validated_and_unknown_family(toy_families):
    with pytest.raises(ValueError):
        compute_families(_ctx(), ["toy_qc"], {"toy_qc": {"threshhold": 2}})
    with pytest.raises(KeyError):
        compute_families(_ctx(), ["nope"])
    with pytest.raises(KeyError):
        compute_families(_ctx(), ["toy_rate"], {"other": {}})
    assert reg.versions(["toy_dep"]) == {"toy_rate": "1", "toy_dep": "2"}


def test_subset_and_sorted_spikes():
    ctx = _ctx()
    ctx.templates_raw = np.arange(3 * 2 * 1).reshape(3, 2, 1)
    sub = ctx.subset([2, 0])
    assert list(sub.unit_ids) == [0, 2] and sub.templates_raw[:, 0, 0].tolist() == [0, 4]
    t, u = ctx.sorted_spikes()
    assert np.all(np.diff(t) >= 0) and t.size == 16 and set(u) == {0, 1, 2}


def test_families_after_a_filter_that_rejects_all_are_skipped(toy_families):
    res = compute_families(_ctx(), ["toy_dep", "toy_qc"], {"toy_qc": {"threshold": 100}})
    assert not res["toy_qc"].mask.any()
    assert res["toy_rate"].unit.empty and res["toy_rate"].extra["skipped"] == "no units"
    assert res["toy_dep"].network == {} and res["toy_dep"].unit is None
