"""Merging of accepted units (deephys.acquisition.merge) and its use in the curate stage."""

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from deephys.acquisition.merge import apply_merges, find_merges, load_curated_sorting, merge_columns
from deephys.config.schema import resolve_config


@pytest.fixture(scope="module")
def oversplit():
    """Ground-truth units with unit 0 split at random into 0 and 100, and unit 202 a copy of
    unit 2 shifted by one sample."""
    import spikeinterface.core as sc

    rec, gt = sc.generate_ground_truth_recording(durations=[300.0], num_units=6, seed=0)
    rng = np.random.default_rng(0)
    trains = {int(u): gt.get_unit_spike_train(u) for u in gt.unit_ids}
    s0 = trains.pop(0)
    half = rng.random(len(s0)) < 0.5
    trains[0], trains[100] = s0[half], s0[~half]
    trains[202] = trains[2] + 1
    sorting = sc.NumpySorting.from_unit_dict([trains], gt.get_sampling_frequency())
    return rec, sorting, len(s0)


def test_split_unit_is_merged_and_copy_removed(oversplit):
    rec, sorting, n0 = oversplit
    merges = find_merges(sorting, rec, sorting.unit_ids, seed=0)
    assert [sorted(g) for g in merges["groups"]] == [[0, 100]] and merges["removed"] == [202]
    assert (merges["censor_ms"], merges["duplicate_censor_ms"]) == (0.4, 0.3)
    out = apply_merges(sorting, merges)
    kept = merges["groups"][0][0]
    assert sorted(out.unit_ids.tolist()) == sorted({1, 2, 3, 4, 5, kept})
    assert out.count_num_spikes_per_unit()[kept] == n0


def test_kept_id_is_the_largest_member(oversplit):
    rec, sorting, _ = oversplit
    counts = sorting.count_num_spikes_per_unit()
    merges = find_merges(sorting, rec, sorting.unit_ids, seed=0, remove_redundant=False)
    assert merges["removed"] == []
    for g in merges["groups"]:
        assert counts[g[0]] == max(counts[u] for u in g)


def test_apply_merges_without_merges_is_identity(oversplit):
    _, sorting, _ = oversplit
    assert apply_merges(sorting, None) is sorting
    assert apply_merges(sorting, {"groups": [], "removed": []}) is sorting


def test_merged_duplicate_spikes_count_once(oversplit):
    """Merging a unit with its one-sample-shifted copy keeps each spike once."""
    _, sorting, _ = oversplit
    n2 = sorting.count_num_spikes_per_unit()[2]
    out = apply_merges(sorting, {"groups": [[2, 202]], "removed": [], "censor_ms": 0.4})
    assert out.count_num_spikes_per_unit()[2] == n2
    doubled = apply_merges(sorting, {"groups": [[2, 202]], "removed": [], "censor_ms": None})
    assert doubled.count_num_spikes_per_unit()[2] == 2 * n2


def test_double_detections_are_removed():
    import spikeinterface.core as sc

    fs = 10000.0
    train = np.arange(100, 100_000, 1000)
    doubled = np.sort(np.concatenate([train, train[::10] + 2]))  # 0.2 ms after every tenth spike
    sorting = sc.NumpySorting.from_unit_dict([{1: doubled, 2: train}], fs)
    out = apply_merges(sorting, {"groups": [], "removed": [], "duplicate_censor_ms": 0.3})
    assert out.count_num_spikes_per_unit() == {1: len(train), 2: len(train)}
    assert apply_merges(sorting, {"groups": [], "removed": [], "duplicate_censor_ms": None}) is sorting


def test_merge_columns():
    into, redundant = merge_columns([0, 1, 2, 3, 9], {"groups": [[3, 0, 9]], "removed": [2]})
    assert into == [3, None, None, None, 3]
    assert redundant == [False, False, True, False, False]


def test_load_curated_sorting(oversplit, tmp_path):
    _, sorting, _ = oversplit
    sorting.save(folder=tmp_path / "sort" / "sorting", format="numpy_folder")
    outputs = {"sort": {"sorting_folder": "sort/sorting"},
               "curate": {"merges": {"groups": [[0, 100]], "removed": [202]}}}
    out = load_curated_sorting(tmp_path, outputs)
    assert 100 not in out.unit_ids and 202 not in out.unit_ids and 0 in out.unit_ids
    assert load_curated_sorting(tmp_path, {"sort": outputs["sort"]}).get_num_units() == 8


def test_curate_stage_records_merges(tmp_path, monkeypatch):
    """The unit table marks merged and redundant units, and only the remaining units stay
    accepted; the stage outputs carry the merges for the later stages."""
    import deephys.acquisition.analyze as analyze
    import deephys.acquisition.merge as merge
    import deephys.acquisition.sort as sort
    from deephys.pipeline import workflow

    (tmp_path / "curate").mkdir()
    pd.DataFrame({"unit_id": [0, 1, 2, 3, 4], "bc_unit_type": [1, 1, 2, 0, 1], "bc_label": "x",
                  "ks_label": "good", "accepted": [True, True, True, False, True]}).to_csv(
        tmp_path / "curate" / "unit_types.tsv", sep="\t", index=False)
    seen = {}

    def fake_find(sorting, recording, unit_ids, **kw):
        seen["unit_ids"] = list(unit_ids)
        return {"groups": [[1, 0]], "removed": [4]}

    monkeypatch.setattr(merge, "find_merges", fake_find)
    monkeypatch.setattr(analyze, "filtered_concatenation", lambda pieces, hz: None)
    monkeypatch.setattr(sort, "load_sorting", lambda folder, out: None)
    ctx = SimpleNamespace(config={"run": resolve_config({})}, folder=tmp_path, well_id="w",
                          upstream_outputs={"sort": {}})
    out = workflow._merge_accepted(ctx, [], {"unit_types_file": "curate/unit_types.tsv"})
    assert seen["unit_ids"] == [0, 1, 2, 4]
    assert out["merges"] == {"groups": [[1, 0]], "removed": [4]}
    assert (out["n_accepted_before_merge"], out["n_accepted"]) == (4, 2)
    t = pd.read_csv(tmp_path / "curate" / "unit_types.tsv", sep="\t")
    assert t["accepted"].tolist() == [False, True, True, False, False]
    assert t["merged_into"].tolist()[0] == 1 and t["merged_into"].isna().tolist()[1:] == [True] * 4
    assert t["redundant"].tolist() == [False, False, False, False, True]


def test_merge_settings_change_only_curation_and_later():
    from deephys.pipeline.workflow import acquisition_stages

    by = {s.name: s for s in acquisition_stages()}

    def params(stage, **cfg):
        return by[stage].params({"run": resolve_config(cfg), "well": {}})

    off = {"curation": {"merge": {"enabled": False}}}
    assert params("curate") != params("curate", **off)
    assert "merge_seed" not in params("curate", **off)
    assert params("analyze") == params("analyze", **off)
    assert "curate" in by["split"].depends_on
