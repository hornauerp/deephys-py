import json
from pathlib import Path

import numpy as np
import pytest
import spikeinterface.sorters as sorters
from spikeinterface.core import NumpySorting

import synthetic_sorting as syn
from deephys.acquisition import sort as sort_mod
from deephys.acquisition.presets import get_preset
from deephys.acquisition.sort import import_sorter_output, load_sorting, resolve_params, run_sort


@pytest.fixture
def rec_sorting():
    return syn.small_recording()


@pytest.fixture
def fake_sorter(monkeypatch, rec_sorting):
    """Replace run_sorter: write a sorter folder with a binary, return a sorting with excess spikes."""
    recording, sorting = rec_sorting
    calls = []

    def fake_run_sorter(sorter_name, rec, folder=None, **kwargs):
        calls.append(dict(sorter_name=sorter_name, folder=Path(folder), kwargs=kwargs))
        out = Path(folder) / "sorter_output"
        syn.write_fake_kilosort(out, sorting, rec.get_num_channels())
        (out / "recording.dat").write_bytes(b"\0" * 1000)
        (Path(folder) / "spikeinterface_log.json").write_text("{}")
        n = rec.get_num_samples()
        train = {int(u): sorting.get_unit_spike_train(u) for u in sorting.unit_ids}
        first = int(sorting.unit_ids[0])
        train[first] = np.append(train[first], [n, n + 5])
        return NumpySorting.from_unit_dict([train], rec.get_sampling_frequency())

    monkeypatch.setattr(sorters, "run_sorter", fake_run_sorter)
    monkeypatch.setattr(sort_mod, "_sorter_version", lambda: "4.1.7")
    return calls


# Parameter names of the SpikeInterface Kilosort 4 wrapper (Kilosort 4.1.x).
WRAPPER_PARAMS = {
    "batch_size", "nblocks", "Th_universal", "Th_learned", "nt", "shift", "scale",
    "batch_downsampling", "artifact_threshold", "nskip", "whitening_range", "highpass_cutoff",
    "binning_depth", "sig_interp", "drift_smoothing", "nt0min", "dmin", "dminx",
    "min_template_size", "template_sizes", "nearest_chans", "nearest_templates",
    "max_channel_distance", "max_peels", "templates_from_data", "n_templates", "n_pcs",
    "Th_single_ch", "acg_threshold", "ccg_threshold", "cluster_neighbors",
    "cluster_downsampling", "max_cluster_subset", "x_centers", "cluster_init_seed",
    "duplicate_spike_ms", "position_limit", "do_CAR", "invert_sign", "save_extra_vars",
    "save_preprocessed_copy", "torch_device", "bad_channels", "clear_cache", "do_correction",
    "skip_kilosort_preprocessing", "keep_good_only", "use_binary_file", "delete_recording_dat",
    "pool_engine", "n_jobs", "chunk_duration", "progress_bar", "mp_context",
    "max_threads_per_worker",
}


@pytest.fixture
def wrapper_params(monkeypatch):
    monkeypatch.setattr(sort_mod, "_accepted_params", lambda: WRAPPER_PARAMS)


def test_preset_params_are_accepted_by_wrapper(wrapper_params):
    for name in ("hdmea", "hdmea_th9_8", "hdmea_th6_5", "neuropixels_defaults"):
        assert set(resolve_params(20000.0, name)) <= WRAPPER_PARAMS


def test_wrapper_params_match_installed_kilosort():
    pytest.importorskip("kilosort")
    assert sort_mod._accepted_params() == WRAPPER_PARAMS


def test_resolve_params_precedence():
    p = resolve_params(10000.0, "hdmea", overrides={"Th_universal": 5, "n_jobs": 2},
                       use_binary_file=False, keep_binary=True)
    assert p["Th_universal"] == 5 and p["n_jobs"] == 2
    assert p["use_binary_file"] is False and p["delete_recording_dat"] is False
    assert p["nt"] == 21 and p["whitening_range"] == 16
    assert resolve_params(10000.0, get_preset("hdmea"))["delete_recording_dat"] is True


def test_even_template_length_is_made_odd():
    assert resolve_params(20000.0, "hdmea")["nt"] == 43
    assert resolve_params(10000.0, "hdmea")["nt"] == 21
    assert resolve_params(20000.0, "hdmea", overrides={"nt": 42})["nt"] == 42


def test_unknown_param_raises(wrapper_params):
    with pytest.raises(ValueError, match="not_a_param"):
        resolve_params(10000.0, "hdmea", overrides={"not_a_param": 1})


def test_run_sort_outputs(tmp_path, rec_sorting, fake_sorter):
    recording, sorting = rec_sorting
    folder = tmp_path / "well" / "sort"
    out = run_sort(recording, folder, overrides={"Th_universal": 8})
    json.dumps(out)
    assert out["sorter"] == "kilosort4" and out["sorter_version"] == "4.1.7"
    assert out["params"]["Th_universal"] == 8
    assert out["sorter_folder"] == "sort/sorter_output" and out["sorting_folder"] == "sort/sorting"
    assert out["n_units"] == sorting.get_num_units() and out["binary"] is None
    call = fake_sorter[0]
    assert call["sorter_name"] == "kilosort4" and call["kwargs"]["raise_error"] is True
    assert call["kwargs"]["Th_universal"] == 8
    assert (folder / "sorter_output" / "spike_times.npy").is_file()
    assert (folder / "spikeinterface_log.json").is_file()
    assert not (folder / "sorter_output" / "recording.dat").exists()
    assert not (folder / "sorter_work").exists()


def test_excess_spikes_removed_and_roundtrip(tmp_path, rec_sorting, fake_sorter):
    recording, sorting = rec_sorting
    folder = tmp_path / "well" / "sort"
    out = run_sort(recording, folder)
    loaded = load_sorting(folder.parent, out)
    n = recording.get_num_samples()
    for u in loaded.unit_ids:
        train = loaded.get_unit_spike_train(u)
        assert train.max() < n
        np.testing.assert_array_equal(train, sorting.get_unit_spike_train(u))
    assert loaded.get_sampling_frequency() == recording.get_sampling_frequency()


def test_keep_binary_same_disk(tmp_path, rec_sorting, fake_sorter):
    recording, _ = rec_sorting
    folder = tmp_path / "well" / "sort"
    out = run_sort(recording, folder, keep_binary=True)
    assert out["binary"] == "sort/sorter_output/recording.dat"
    assert (folder.parent / out["binary"]).is_file()
    assert fake_sorter[0]["kwargs"]["delete_recording_dat"] is False


def test_scratch_binary_removed(tmp_path, rec_sorting, fake_sorter):
    recording, _ = rec_sorting
    scratch = tmp_path / "scratch"
    folder = tmp_path / "well" / "sort"
    out = run_sort(recording, folder, scratch=scratch)
    assert scratch in fake_sorter[0]["folder"].parents
    assert out["binary"] is None
    assert not any(scratch.rglob("recording.dat"))
    assert (folder / "sorter_output" / "spike_times.npy").is_file()
    assert not (folder / "sorter_output" / "recording.dat").exists()


def test_scratch_keep_binary_stays_on_scratch(tmp_path, rec_sorting, fake_sorter):
    recording, _ = rec_sorting
    scratch = tmp_path / "scratch"
    folder = tmp_path / "well" / "sort"
    out = run_sort(recording, folder, scratch=scratch, keep_binary=True)
    binary = Path(out["binary"])
    assert out["binary_external"] is True and binary.is_file() and scratch in binary.parents
    assert not (folder / "sorter_output" / "recording.dat").exists()


def test_sorter_errors_propagate(tmp_path, rec_sorting, monkeypatch):
    def boom(*a, **k):
        raise RuntimeError("sorter failed")

    monkeypatch.setattr(sorters, "run_sorter", boom)
    with pytest.raises(RuntimeError, match="sorter failed"):
        run_sort(rec_sorting[0], tmp_path / "well" / "sort")


def test_import_sorter_output_is_read_only(tmp_path, rec_sorting):
    recording, sorting = rec_sorting
    ks = syn.write_fake_kilosort(tmp_path / "external" / "ks", sorting, recording.get_num_channels())
    before = syn.listing(ks)
    folder = tmp_path / "well" / "sort"
    out = import_sorter_output(ks, folder, recording)
    assert syn.listing(ks) == before
    assert out["sorter"] == "external" and out["sorter_folder"] == str(ks)
    assert out["sorter_folder_external"] is True and out["sorting_folder"] == "sort/sorting"
    json.dumps(out)
    loaded = load_sorting(folder.parent, out)
    assert out["n_units"] == loaded.get_num_units() == sorting.get_num_units()
    for u in loaded.unit_ids:
        np.testing.assert_array_equal(loaded.get_unit_spike_train(u), sorting.get_unit_spike_train(u))


def test_import_rejects_non_kilosort_and_nested_output(tmp_path, rec_sorting):
    with pytest.raises(FileNotFoundError):
        import_sorter_output(tmp_path, tmp_path / "out")
    ks = syn.write_fake_kilosort(tmp_path / "ks", rec_sorting[1], 16)
    with pytest.raises(ValueError, match="inside"):
        import_sorter_output(ks, ks / "out")


@pytest.mark.gpu
def test_real_kilosort4_on_ground_truth(tmp_path):
    from spikeinterface.comparison import compare_sorter_to_ground_truth

    recording, gt = syn.ground_truth(tmp_path / "cache", duration=90.0, fs=20000.0, num_units=10, seed=0)
    folder = tmp_path / "well" / "sort"
    out = run_sort(recording, folder, preset="hdmea", overrides={"n_jobs": 4})
    assert out["sorter_version"].startswith("4.")
    assert 5 <= out["n_units"] <= 40
    sorting = load_sorting(folder.parent, out)
    cmp = compare_sorter_to_ground_truth(gt, sorting, exhaustive_gt=True)
    assert (cmp.get_performance()["accuracy"] > 0.5).sum() >= 4
    assert not (folder / "sorter_output" / "recording.dat").exists()
    assert (folder / "sorter_output" / "spike_times.npy").is_file()
