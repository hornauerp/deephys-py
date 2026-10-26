"""Importing existing Kilosort sortings without raw data (acquisition/existing.py)."""

import json
import shutil
import time

import numpy as np
import pandas as pd
import pytest

from deephys.acquisition import existing as ex
from deephys.acquisition.analyze import DEFAULT_SCALEPROC, KilosortTemplates, kilosort_templates_uv
from synthetic_sorting import listing, write_existing_sorting

FS = 10000.0


@pytest.fixture
def sorting(tmp_path):
    return write_existing_sorting(tmp_path / "root" / "251020" / "chip1" / "well000" / "sorter_output")


# ---- finding folders ---------------------------------------------------------------------
def test_find_sorter_folders_single_and_nested(tmp_path):
    a = write_existing_sorting(tmp_path / "root" / "c" / "well000" / "sorter_output")
    b = write_existing_sorting(tmp_path / "root" / "c" / "well001" / "sorter_output")
    # the sorter folder itself (segment_N subfolders are not sortings)
    assert ex.find_sorter_folders(a.folder) == [a.folder.resolve()]
    # a root with several wells, in sorted order
    assert ex.find_sorter_folders(tmp_path / "root") == [a.folder.resolve(), b.folder.resolve()]
    # QC / split subfolders of a sorter folder are never returned
    qc = a.folder / "qc_output"
    qc.mkdir()
    shutil.copy(a.folder / "spike_times.npy", qc)
    shutil.copy(a.folder / "templates.npy", qc)
    assert ex.find_sorter_folders(tmp_path / "root") == [a.folder.resolve(), b.folder.resolve()]


def test_find_sorter_folders_glob_and_missing(tmp_path):
    a = write_existing_sorting(tmp_path / "root" / "c" / "well000" / "sorter_output")
    write_existing_sorting(tmp_path / "root" / "c" / "well001" / "sorter_output")
    found = ex.find_sorter_folders(str(tmp_path / "root" / "c" / "well000" / "*"))
    assert found == [a.folder.resolve()]
    found = ex.find_sorter_folders(str(tmp_path / "root" / "c" / "well00*"))
    assert len(found) == 2
    assert ex.find_sorter_folders(tmp_path / "nothing") == []


# ---- params.py, gain ---------------------------------------------------------------------
def test_read_params_py(tmp_path):
    (tmp_path / "params.py").write_text(
        "dat_path = r'x.dat'\nn_channels_dat = 385\nsample_rate = 10000.\nhp_filtered = False\n"
        "x = 1e3\nname = \"abc\"\n# comment\nodd = [1, 2]\n")
    p = ex.read_params_py(tmp_path)
    assert p["n_channels_dat"] == 385 and isinstance(p["n_channels_dat"], int)
    assert p["sample_rate"] == 10000.0 and isinstance(p["sample_rate"], float)
    assert p["hp_filtered"] is False and p["x"] == 1000.0 and p["name"] == "abc"
    assert p["odd"] == "[1, 2]"
    assert "n_samples" not in p
    assert ex.read_params_py(tmp_path / "empty") == {}


def test_inspect_has_no_n_samples(sorting):
    info = ex.inspect_sorter_folder(sorting.folder)
    assert info.n_samples is None and info.sampling_frequency == FS
    assert info.n_channels == 6 and info.kilosort_version == 3
    assert [p.name for p in info.split_folders] == ["segment_0", "segment_1", "segment_2"]
    assert info.bombcell_table is not None and info.ks_label_table is not None
    assert info.gain_to_uv == 0.5  # median of positive finite values 0.5, 0.5, 0.52
    assert info.gain_source.endswith("spikeinterface_recording.json")
    assert isinstance(info.to_dict()["path"], str)


def test_inspect_ks4_and_errors(tmp_path):
    s = write_existing_sorting(tmp_path / "w" / "sorter_output", ks4=True)
    assert ex.inspect_sorter_folder(s.folder).kilosort_version == 4
    with pytest.raises(FileNotFoundError):
        ex.inspect_sorter_folder(tmp_path)
    (s.folder / "params.py").write_text("n_channels_dat = 4\n")
    with pytest.raises(ValueError, match="sample_rate"):
        ex.inspect_sorter_folder(s.folder)


def test_read_gain_first_match_and_median(tmp_path):
    f = tmp_path / "spikeinterface_recording.json"
    f.write_text('{"a": {"gain_to_uV": [0.0, -2.0, 1.0, 3.0, 5.0]}, "b": {"gain_to_uV": [9.0]}}')
    gain, src = ex.read_gain_to_uv(tmp_path)
    assert gain == 3.0 and src == str(f)  # median of 1, 3, 5; first entry only
    f.write_text('{"gain_to_uV": 0.195}')
    assert ex.read_gain_to_uv(tmp_path)[0] == pytest.approx(0.195)
    f.write_text('{"gain_to_uV": [0.0, -1.0]}')
    assert ex.read_gain_to_uv(tmp_path) == (None, None)
    f.unlink()
    assert ex.read_gain_to_uv(tmp_path) == (None, None)


def test_read_gain_folder_before_parent(tmp_path):
    child = tmp_path / "sorter_output"
    child.mkdir()
    (tmp_path / "spikeinterface_recording.json").write_text('{"gain_to_uV": [2.0]}')
    gain, src = ex.read_gain_to_uv(child)
    assert gain == 2.0 and src == str(tmp_path / "spikeinterface_recording.json")
    (child / "spikeinterface_recording.json").write_text('{"gain_to_uV": [4.0]}')
    gain, src = ex.read_gain_to_uv(child)
    assert gain == 4.0 and src == str(child / "spikeinterface_recording.json")
    # a folder file without a usable gain falls back to the parent
    (child / "spikeinterface_recording.json").write_text('{"gain_to_uV": [0.0]}')
    assert ex.read_gain_to_uv(child)[0] == 2.0


# ---- segments ----------------------------------------------------------------------------
def test_find_segments_explicit_windows(sorting):
    info = ex.inspect_sorter_folder(sorting.folder)
    table, how = ex.find_segments(info, windows_s=[(0, 2), (2.5, 4)])
    assert how == "explicit"
    assert [(s.start_frame, s.end_frame) for s in table.segments] == [(0, 20000), (25000, 40000)]
    assert table.segments[1].window_s == (2.5, 4.0)


def test_find_segments_split_window_markers(tmp_path):
    s = write_existing_sorting(tmp_path / "w" / "sorter_output", segment_folders=False)
    for name, (a, b) in {"split_b": (1.0, 2.0), "split_a": (0.0, 1.0)}.items():
        d = s.folder / name
        d.mkdir()
        shutil.copy(s.folder / "spike_times.npy", d)
        (d / "split_window.txt").write_text(f"start_min = {a / 60}\nend_min = {b / 60}\n")
    info = ex.inspect_sorter_folder(s.folder)
    table, how = ex.find_segments(info)
    assert how == "split_window.txt"
    # split folders sorted by name
    assert [(g.start_frame, g.end_frame) for g in table.segments] == [(0, 10000), (10000, 20000)]


def test_find_segments_aligned_exact_offsets(sorting):
    info = ex.inspect_sorter_folder(sorting.folder)
    table, how = ex.find_segments(info)
    assert how == "aligned segment folders"
    assert [(s.start_frame, s.end_frame) for s in table.segments] == [
        (5000, 25000), (25000, 55000), (55000, 80000)]  # frame-slice lengths from the JSON
    assert all(s.sampling_frequency == FS for s in table.segments)


def test_find_segments_clusters_unit_key_with_merge(tmp_path):
    s = write_existing_sorting(tmp_path / "w" / "sorter_output", merge_clusters=True)
    info = ex.inspect_sorter_folder(s.folder)
    for key in ("templates", "clusters"):
        table, _ = ex.find_segments(info, unit_key=key)
        assert [seg.start_frame for seg in table.segments] == s.offsets


def test_find_segments_length_from_segment_n_samples(tmp_path):
    s = write_existing_sorting(tmp_path / "w" / "sorter_output", recording_json=False)
    info = ex.inspect_sorter_folder(s.folder)
    # Nothing stored: segments end where the next begins, the last at the whole second after
    # its last spike.
    table, how = ex.find_segments(info)
    assert "consecutive offsets" in how
    starts = [g.start_frame for g in table.segments]
    assert starts == s.offsets
    assert [g.end_frame for g in table.segments[:-1]] == starts[1:]
    last = np.load(s.folder / f"segment_{len(s.offsets) - 1}" / "spike_times.npy").max()
    n_last = table.segments[-1].end_frame - table.segments[-1].start_frame
    assert n_last % int(info.sampling_frequency) == 0 and n_last > last
    for i, ln in enumerate(s.lengths):
        p = s.folder / f"segment_{i}" / "params.py"
        p.write_text(p.read_text() + f"n_samples = {ln}\n")
    table, _ = ex.find_segments(info)
    assert [(g.start_frame, g.end_frame) for g in table.segments] == [
        (o, o + ln) for o, ln in zip(s.offsets, s.lengths)]


def test_find_segments_mismatching_segment_raises(sorting):
    seg = sorting.folder / "segment_1"
    t = np.load(seg / "spike_times.npy")
    t[5] += 1  # no longer a copy of the parent's spikes
    np.save(seg / "spike_times.npy", t)
    with pytest.raises(ValueError, match="offsets"):
        ex.find_segments(ex.inspect_sorter_folder(sorting.folder))


def test_find_segments_empty_segment_after_nonempty_uses_previous_end(tmp_path):
    s = write_existing_sorting(tmp_path / "w" / "sorter_output", empty_segments=(1,))
    assert s.segment_counts(1) == 0
    table, _ = ex.find_segments(ex.inspect_sorter_folder(s.folder))
    segs = table.segments
    assert segs[0].start_frame == s.offsets[0]
    assert segs[1].start_frame == segs[0].end_frame == s.offsets[1]
    assert segs[1].end_frame == s.offsets[2]
    assert segs[2].start_frame == s.offsets[2]


def test_find_segments_first_empty_raises(tmp_path):
    s = write_existing_sorting(tmp_path / "w" / "sorter_output", empty_segments=(0,))
    with pytest.raises(ValueError, match="no spikes"):
        ex.find_segments(ex.inspect_sorter_folder(s.folder))


def test_find_segments_overlap_raises(tmp_path):
    # a JSON length longer than the real spacing makes segment 1 start before segment 0 ends
    s = write_existing_sorting(tmp_path / "w" / "sorter_output")
    j = s.folder.parent / "spikeinterface_recording.json"
    doc = json.loads(j.read_text())
    sliced = doc["kwargs"]["recording_list"][1]["kwargs"]["recording_list"]
    sliced[0]["kwargs"]["end_frame"] = sliced[0]["kwargs"]["start_frame"] + 40000
    j.write_text(json.dumps(doc))
    with pytest.raises(ValueError, match="overlaps"):
        ex.find_segments(ex.inspect_sorter_folder(s.folder))


def test_find_segments_spikes_beyond_length_raises(sorting):
    j = sorting.root / "spikeinterface_recording.json"
    doc = json.loads(j.read_text())
    s0 = doc["kwargs"]["recording_list"][1]["kwargs"]["recording_list"][0]["kwargs"]
    s0["end_frame"] = s0["start_frame"] + 100
    j.write_text(json.dumps(doc))
    with pytest.raises(ValueError, match="beyond"):
        ex.find_segments(ex.inspect_sorter_folder(sorting.folder))


def test_find_segments_no_splits(tmp_path):
    s = write_existing_sorting(tmp_path / "w" / "sorter_output", segment_folders=False)
    info = ex.inspect_sorter_folder(s.folder)
    table, how = ex.find_segments(info)
    assert len(table) == 1 and "last spike" in how
    assert (table.segments[0].start_frame, table.segments[0].end_frame) == (0, int(s.times.max()) + 1)
    s2 = write_existing_sorting(tmp_path / "w2" / "sorter_output", segment_folders=False,
                                n_samples_in_params=123456)
    table, how = ex.find_segments(ex.inspect_sorter_folder(s2.folder))
    assert how == "whole sorting" and table.segments[0].end_frame == 123456


# ---- alignment ---------------------------------------------------------------------------
def test_align_to_parent_periodic_unit_many_candidates(tmp_path):
    s = write_existing_sorting(tmp_path / "w" / "sorter_output", periodic_unit=True)
    parent = ex.load_spikes(s.folder)
    for i in range(3):
        child = ex.load_spikes(s.folder / f"segment_{i}")
        assert ex.align_to_parent(parent, child) == s.offsets[i]


def test_align_to_parent_ambiguity_raises():
    # two identical stretches of one unit: the child fits at two offsets
    pt = np.array([10, 20, 30, 1010, 1020, 1030])
    pl = np.zeros(6, dtype=int)
    ct = np.array([10, 20, 30])
    cl = np.zeros(3, dtype=int)
    with pytest.raises(ValueError, match="2 offsets"):
        ex.align_to_parent((pt, pl), (ct, cl))
    # times that fit nowhere
    pt2 = np.array([110, 115, 125, 130])
    with pytest.raises(ValueError, match="0 offsets"):
        ex.align_to_parent((pt2, np.zeros(4, int)), (ct, cl))
    # a subset of the parent spikes fits (extra parent spikes inside the window; labels ignored)
    pt3 = np.array([110, 115, 120, 130, 500])
    assert ex.align_to_parent((pt3, np.zeros(5, int)), (ct, np.array([7, 7, 3]))) == 100
    # an empty child has no position
    assert ex.align_to_parent((pt, pl), (ct[:0], cl[:0])) is None


def test_align_to_parent_performance():
    rng = np.random.default_rng(1)
    pt = np.sort(rng.integers(0, 10_000_000, 200_000))
    pl = rng.integers(0, 50, pt.size)
    lo, hi = 3_000_000, 4_000_000
    m = np.flatnonzero((pt >= lo) & (pt < hi))[:20_000]
    ct, cl = pt[m] - lo, pl[m]
    t0 = time.perf_counter()
    assert ex.align_to_parent((pt, pl), (ct, cl)) == lo
    assert time.perf_counter() - t0 < 5.0


# ---- cluster ids -------------------------------------------------------------------------
def test_cluster_ids_phy_ids(tmp_path):
    s = write_existing_sorting(tmp_path / "w" / "sorter_output")
    info = ex.inspect_sorter_folder(s.folder)
    assert ex.cluster_ids(info, 5).tolist() == [0, 1, 2, 3, 4]
    np.save(s.folder / "phy_ids.npy", np.array([10, 11, 12, 13, 14]))
    assert ex.cluster_ids(info, 5).tolist() == [10, 11, 12, 13, 14]
    # not matching the number of templates: ignored (with a warning)
    assert ex.cluster_ids(info, 4).tolist() == [0, 1, 2, 3]
    np.save(s.folder / "phy_ids.npy", np.array([10, 11]))
    assert ex.cluster_ids(info, 5).tolist() == [0, 1, 2, 3, 4]


# ---- unit types --------------------------------------------------------------------------
def _types(info, unit_ids, tmp_path, **kw):
    out = ex.existing_unit_types(info, np.asarray(unit_ids), tmp_path / "curate", **kw)
    table = pd.read_csv(tmp_path / out["unit_types_file"], sep="\t", keep_default_na=False)
    return out, table


def test_unit_types_codes_and_acceptance(sorting, tmp_path):
    info = ex.inspect_sorter_folder(sorting.folder)
    out, t = _types(info, [0, 1, 2, 3, 4], tmp_path)
    assert t["bc_unit_type"].tolist() == [1, 2, 0, 3, 1]  # GOOD MUA NOISE NON-SOMA GOOD
    assert t["bc_label"].tolist() == ["GOOD", "MUA", "NOISE", "NON-SOMA", "GOOD"]
    assert t["ks_label"].tolist() == ["good", "mua", "mua", "good", "mua"]
    assert t["accepted"].tolist() == [True, True, False, False, True]  # default (1, 2)
    assert out["n_accepted"] == 3 and out["n_missing_type"] == 0
    _, t = _types(info, [0, 1, 2, 3, 4], tmp_path, accepted_types=(1,))
    assert t["accepted"].tolist() == [True, False, False, False, True]
    _, t = _types(info, [0, 1, 2, 3, 4], tmp_path, accepted_types=("NON-SOMA", "noise"))
    assert t["accepted"].tolist() == [False, False, True, True, False]
    _, t = _types(info, [0, 1, 2, 3, 4], tmp_path, require_ks_good=True)
    assert t["accepted"].tolist() == [True, False, False, False, False]


def test_unit_types_missing_units_are_not_accepted(tmp_path):
    s = write_existing_sorting(tmp_path / "w" / "sorter_output",
                               bc_labels=["GOOD", None, "GOOD", "GOOD", "GOOD"])
    info = ex.inspect_sorter_folder(s.folder)
    out, t = _types(info, [0, 1, 2], tmp_path)
    assert t["bc_label"].tolist() == ["GOOD", "", "GOOD"]
    assert t["accepted"].tolist() == [True, False, True]
    assert out["n_missing_type"] == 1
    raw = pd.read_csv(tmp_path / out["unit_types_file"], sep="\t")
    assert pd.isna(raw["bc_unit_type"][1])


def test_unit_types_requires_bombcell_table(tmp_path):
    s = write_existing_sorting(tmp_path / "w" / "sorter_output")
    (s.folder / "cluster_bc_unitType.tsv").unlink()
    with pytest.raises(FileNotFoundError, match="Bombcell"):
        ex.existing_unit_types(ex.inspect_sorter_folder(s.folder), np.arange(3), tmp_path / "c")


def test_unit_types_without_ks_table(tmp_path):
    s = write_existing_sorting(tmp_path / "w" / "sorter_output")
    (s.folder / "cluster_KSLabel.tsv").unlink()
    info = ex.inspect_sorter_folder(s.folder)
    _, t = _types(info, [0, 1], tmp_path)
    assert t["ks_label"].tolist() == ["", ""]
    _, t = _types(info, [0, 1], tmp_path, require_ks_good=True)
    assert not t["accepted"].any()


def test_unit_types_key_templates_vs_clusters_with_phy_ids(tmp_path):
    ids = [10, 11, 12, 13, 14]
    s = write_existing_sorting(tmp_path / "w" / "sorter_output", phy_ids=ids)
    info = ex.inspect_sorter_folder(s.folder)
    # templates: template k is looked up as cluster phy_ids[k]
    _, t = _types(info, [0, 3], tmp_path, unit_key="templates")
    assert t["cluster_id"].tolist() == [10, 13]
    assert t["bc_label"].tolist() == ["GOOD", "NON-SOMA"]
    # clusters: the unit id is the cluster id itself
    _, t = _types(info, [10, 12, 99], tmp_path, unit_key="clusters")
    assert t["cluster_id"].tolist() == [10, 12, 99]
    assert t["bc_label"].tolist() == ["GOOD", "NOISE", ""]
    assert t["accepted"].tolist() == [True, False, False]


# ---- templates ---------------------------------------------------------------------------
def _expected(s, k, gain, ks4):
    f = gain * (1.0 if ks4 else np.median(s.amps[s.templates == k]) / DEFAULT_SCALEPROC)
    return (s.template_array[k].astype(np.float64) @ s.winv) * f


@pytest.mark.parametrize("ks4", [False, True])
def test_existing_templates_rule(tmp_path, ks4):
    s = write_existing_sorting(tmp_path / "w" / "sorter_output", ks4=ks4)
    info = ex.inspect_sorter_folder(s.folder)
    assert info.kilosort_version == (4 if ks4 else 3)
    out = ex.existing_templates(info, np.array([0, 2, 4]), tmp_path / "analyze")
    assert out["gain_to_uv"] == 0.5 and out["waveform_source"] == "kilosort"
    assert out["n_units"] == 3 and out["analyzer_folder"] is None
    t = KilosortTemplates.from_npz(tmp_path / out["templates_file"])
    assert t.unit_ids.tolist() == [0, 2, 4]
    for i, k in enumerate([0, 2, 4]):
        exp = _expected(s, k, 0.5, ks4)
        np.testing.assert_allclose(t.templates_uv[i], exp, rtol=1e-4, atol=1e-6)
        assert t.amplitude_uv[i] == pytest.approx(-exp.min(), rel=1e-4)


def test_existing_templates_unit_key_templates_ignores_merge(tmp_path):
    s = write_existing_sorting(tmp_path / "w" / "sorter_output", merge_clusters=True)
    assert (s.clusters != s.templates).any()
    info = ex.inspect_sorter_folder(s.folder)
    ex.existing_templates(info, np.array([0, 1]), tmp_path / "a", unit_key="templates")
    t = KilosortTemplates.from_npz(tmp_path / "a" / "templates_kilosort.npz")
    for i, k in enumerate([0, 1]):  # template 1 keeps its own template and amplitudes
        np.testing.assert_allclose(t.templates_uv[i], _expected(s, k, 0.5, False), rtol=1e-4, atol=1e-6)
    # unit_key="clusters": cluster 0 is a spike-count-weighted average of templates 0 and 1
    ex.existing_templates(info, np.array([0]), tmp_path / "b", unit_key="clusters")
    c = KilosortTemplates.from_npz(tmp_path / "b" / "templates_kilosort.npz")
    assert not np.allclose(c.templates_uv[0], t.templates_uv[0], rtol=1e-3)
    # clusters no longer has unit 1
    with pytest.raises(ValueError, match="without spikes"):
        ex.existing_templates(info, np.array([1]), tmp_path / "c", unit_key="clusters")


def test_kilosort_templates_uv_unit_key_argument(tmp_path):
    s = write_existing_sorting(tmp_path / "w" / "sorter_output", merge_clusters=True)
    by_t = kilosort_templates_uv(s.folder, 0.5, 3, unit_key="templates")
    by_c = kilosort_templates_uv(s.folder, 0.5, 3)  # default "clusters"
    assert by_t.unit_ids.tolist() == [0, 1, 2, 3, 4]
    assert by_c.unit_ids.tolist() == [0, 2, 3, 4]
    with pytest.raises(ValueError, match="unit_key"):
        kilosort_templates_uv(s.folder, 0.5, 3, unit_key="x")


def test_existing_templates_gain_override_and_missing(tmp_path):
    s = write_existing_sorting(tmp_path / "w" / "sorter_output", ks4=True)
    info = ex.inspect_sorter_folder(s.folder)
    out = ex.existing_templates(info, np.array([0]), tmp_path / "a", gain_to_uv=2.0)
    assert out["gain_to_uv"] == 2.0 and out["gain_source"] == "configuration"
    t = KilosortTemplates.from_npz(tmp_path / out["templates_file"])
    np.testing.assert_allclose(t.templates_uv[0], _expected(s, 0, 2.0, True), rtol=1e-4, atol=1e-6)
    (s.root / "spikeinterface_recording.json").unlink()
    info = ex.inspect_sorter_folder(s.folder)
    assert info.gain_to_uv is None
    with pytest.raises(ValueError, match="gain_to_uV"):
        ex.existing_templates(info, np.array([0]), tmp_path / "b")
    out = ex.existing_templates(info, np.array([0]), tmp_path / "b", gain_to_uv=1.0)
    assert out["gain_to_uv"] == 1.0


# ---- sorting import ----------------------------------------------------------------------
@pytest.mark.parametrize("merge", [False, True])
def test_import_sorting_round_trip(tmp_path, merge):
    from spikeinterface.core import load

    s = write_existing_sorting(tmp_path / "w" / "sorter_output", merge_clusters=merge)
    info = ex.inspect_sorter_folder(s.folder)
    out_folder = tmp_path / "out" / "sort"
    out = ex.import_sorting(info, out_folder, unit_key="templates")
    assert out["n_spikes"] == s.times.size and out["n_units"] == s.n_templates
    assert out["sorter_folder_external"] is True and out["binary"] is None
    sorting = load(tmp_path / "out" / out["sorting_folder"])
    assert sorting.get_sampling_frequency() == FS
    assert sorted(int(u) for u in sorting.unit_ids) == list(range(5))  # unit ids = templates
    for k in range(5):
        np.testing.assert_array_equal(sorting.get_unit_spike_train(k), np.sort(s.times[s.templates == k]))
    # re-import replaces the folder; the clusters key follows spike_clusters
    ex.import_sorting(info, out_folder, unit_key="templates")
    ex.import_sorting(info, out_folder, unit_key="clusters")
    sorting = load(tmp_path / "out" / "sort" / "sorting")
    assert sorted(int(u) for u in sorting.unit_ids) == sorted(set(int(c) for c in s.clusters))


# ---- read-only ---------------------------------------------------------------------------
def test_functions_do_not_touch_the_sorter_folder(sorting, tmp_path):
    before = listing(sorting.root)
    info = ex.inspect_sorter_folder(sorting.folder)
    ex.find_sorter_folders(sorting.root)
    ex.find_segments(info)
    out = tmp_path / "out"
    ex.import_sorting(info, out / "sort")
    ex.existing_unit_types(info, np.arange(5), out / "curate")
    ex.existing_templates(info, np.arange(5), out / "analyze")
    assert listing(sorting.root) == before


def test_find_segments_subset_of_units_relabelled(tmp_path):
    s = write_existing_sorting(tmp_path / "w" / "sorter_output", segment_units=[0, 2, 4])
    # segment_N folders hold units 0, 2, 4 only, as labels 0, 1, 2
    assert set(np.load(s.folder / "segment_1" / "spike_templates.npy").ravel()) <= {0, 1, 2}
    assert s.segment_counts(1) > np.load(s.folder / "segment_1" / "spike_times.npy").size
    for key in ("templates", "clusters"):
        table, how = ex.find_segments(ex.inspect_sorter_folder(s.folder), unit_key=key)
        assert how == "aligned segment folders"
        assert [g.start_frame for g in table.segments] == s.offsets

