import json
import sys
import types
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import synthetic_sorting as syn
from deephys.acquisition.curate import MEA_PARAMS, bombcell_type_code, load_unit_types, run_curation

CODES = {0: 0, 1: 1, 2: 1, 3: 0, 4: 2}  # unit -> Bombcell type written by the fake


@pytest.fixture
def ks_folder(tmp_path):
    recording, sorting = syn.small_recording(num_units=5)
    labels = {0: "good", 1: "good", 2: "mua", 3: "good", 4: "good"}
    folder = syn.write_fake_kilosort(tmp_path / "external" / "ks", sorting, 16, ks_labels=labels)
    return folder, recording


@pytest.fixture
def fake_bombcell(monkeypatch):
    """Replace the bombcell module: record the calls and write the type table like Bombcell."""
    calls = {}
    mod = types.ModuleType("bombcell")

    def get_default_parameters(kilosort_path, raw_file=None, kilosort_version=4, meta_file=None,
                               gain_to_uV=None):
        calls["defaults"] = dict(kilosort_path=kilosort_path, raw_file=raw_file,
                                 kilosort_version=kilosort_version, gain_to_uV=gain_to_uV)
        return {"minAmplitude": 40, "tauR_values": np.arange(3) / 1000, "gain_to_uV": gain_to_uV,
                "raw_data_file": raw_file, "splitGoodAndMua_NonSomatic": False, "plotGlobal": True,
                "verbose": True, "savePlots": True, "plotDetails": True, "saveAsTSV": False,
                "unit_type_for_phy": False, "extractRaw": True, "nChannels": 385,
                "nSyncChannels": 1, "ephys_sample_rate": 30000, "computeDistanceMetrics": False,
                "minNumSpikes": 300, "x": np.nan}

    def run_bombcell(ks_dir, save_path, param, save_figures=False):
        calls["run"] = dict(ks_dir=Path(ks_dir), save_path=Path(save_path), param=dict(param))
        raw = param["raw_data_file"]
        calls["raw_existed"] = raw is not None and Path(raw).is_file()
        if raw is not None:
            calls["raw_size"] = Path(raw).stat().st_size
        clusters = np.unique(np.load(Path(ks_dir) / "spike_clusters.npy"))
        pd.DataFrame({"cluster_id": clusters, "bc_unitType": [CODES[c] for c in clusters]}).to_csv(
            Path(ks_dir) / "cluster_bc_unitType.tsv", sep="\t", index=False)
        pd.DataFrame({"cluster_id": clusters, "snr": 1.0}).to_csv(
            Path(ks_dir) / "cluster_snr.tsv", sep="\t", index=False)
        param["raw_waveforms_id_match"] = np.zeros((len(clusters), 8, 20))  # as Bombcell does

    mod.get_default_parameters = get_default_parameters
    mod.run_bombcell = run_bombcell
    monkeypatch.setitem(sys.modules, "bombcell", mod)
    return calls


def test_label_to_code_mapping():
    names = ["NOISE", "GOOD", "MUA", "NON-SOMA", "NON-SOMA GOOD", "NON-SOMA MUA", " good ", "mua"]
    np.testing.assert_array_equal(bombcell_type_code(names), [0, 1, 2, 3, 3, 4, 1, 2])
    assert np.isnan(bombcell_type_code(["unknown"])[0])
    np.testing.assert_array_equal(bombcell_type_code([0, 1, 2, 3, 4]), [0, 1, 2, 3, 4])


def test_unit_types_table(tmp_path, ks_folder, fake_bombcell):
    ks, recording = ks_folder
    folder = tmp_path / "well" / "curate"
    out = run_curation(ks, folder, recording=recording, raw_metrics="none")
    json.dumps(out)
    assert out["unit_types_file"] == "curate/unit_types.tsv"
    assert out["n_units"] == 5 and out["n_accepted"] == 3  # types 1, 1, 2
    assert out["raw_metrics"] == "none"
    table = load_unit_types(folder.parent, out)
    assert list(table.columns) == ["unit_id", "bc_unit_type", "bc_label", "ks_label", "accepted"]
    assert table["unit_id"].tolist() == [0, 1, 2, 3, 4]
    assert table["bc_unit_type"].tolist() == [0, 1, 1, 0, 2]
    assert table["bc_label"].tolist() == ["NOISE", "GOOD", "GOOD", "NOISE", "MUA"]
    assert table["ks_label"].tolist() == ["good", "good", "mua", "good", "good"]
    assert table["accepted"].tolist() == [False, True, True, False, True]
    assert fake_bombcell["defaults"]["raw_file"] is None
    assert fake_bombcell["run"]["param"]["extractRaw"] is False


def test_require_ks_good_and_accepted_types(tmp_path, ks_folder, fake_bombcell):
    ks, _ = ks_folder
    out = run_curation(ks, tmp_path / "w" / "c1", raw_metrics="none", require_ks_good=True)
    assert load_unit_types(tmp_path / "w", out)["accepted"].tolist() == [False, True, False, False, True]
    out = run_curation(ks, tmp_path / "w" / "c2", raw_metrics="none", accepted_types=("good",))
    assert load_unit_types(tmp_path / "w", out)["accepted"].tolist() == [False, True, True, False, False]
    with pytest.raises(ValueError, match="accepted_types"):
        run_curation(ks, tmp_path / "w" / "c3", raw_metrics="none", accepted_types=("bogus",))


def test_missing_ks_labels_are_empty(tmp_path, ks_folder, fake_bombcell):
    ks, _ = ks_folder
    (ks / "cluster_KSLabel.tsv").unlink()
    out = run_curation(ks, tmp_path / "w" / "c", raw_metrics="none")
    assert load_unit_types(tmp_path / "w", out)["ks_label"].tolist() == [""] * 5
    strict = run_curation(ks, tmp_path / "w" / "c2", raw_metrics="none", require_ks_good=True)
    assert strict["n_accepted"] == 0


def test_sorter_folder_is_not_modified(tmp_path, ks_folder, fake_bombcell):
    ks, recording = ks_folder
    before = syn.listing(ks)
    folder = tmp_path / "well" / "curate"
    run_curation(ks, folder, recording=recording, raw_metrics="recording")
    assert syn.listing(ks) == before
    assert fake_bombcell["run"]["ks_dir"].parent == folder / "bombcell"
    assert not (folder / "bombcell" / "ks_input").exists()
    assert (folder / "bombcell" / "cluster_snr.tsv").is_file()
    assert (folder / "bombcell" / "params.json").is_file()


def test_recording_mode_writes_and_removes_temporary_binary(tmp_path, ks_folder, fake_bombcell):
    ks, recording = ks_folder
    folder = tmp_path / "well" / "curate"
    out = run_curation(ks, folder, recording=recording, raw_metrics="recording")
    assert fake_bombcell["raw_existed"]
    assert fake_bombcell["raw_size"] == recording.get_num_samples() * 16 * 2
    param = fake_bombcell["run"]["param"]
    assert param["nChannels"] == 16 and param["nSyncChannels"] == 0 and param["extractRaw"] is True
    assert param["gain_to_uV"] == 1.0 and param["ephys_sample_rate"] == recording.get_sampling_frequency()
    assert not list(folder.rglob("recording.dat"))
    assert out["raw_metrics"] == "recording"


def test_recording_mode_needs_recording(tmp_path, ks_folder, fake_bombcell):
    with pytest.raises(ValueError, match="needs a recording"):
        run_curation(ks_folder[0], tmp_path / "w" / "c", raw_metrics="recording")


def test_binary_mode(tmp_path, ks_folder, fake_bombcell):
    ks, recording = ks_folder
    with pytest.raises(FileNotFoundError, match="keep_binary"):
        run_curation(ks, tmp_path / "w" / "c1", raw_metrics="binary", gain_to_uv=0.5)
    binary = tmp_path / "kept" / "recording.dat"
    binary.parent.mkdir()
    binary.write_bytes(b"\0" * 64)
    run_curation(ks, tmp_path / "w" / "c2", raw_metrics="binary", binary_path=binary, gain_to_uv=0.5)
    param = fake_bombcell["run"]["param"]
    assert param["raw_data_file"] == str(binary) and param["nChannels"] == 16
    assert param["gain_to_uV"] == 0.5
    with pytest.raises(ValueError, match="gain_to_uv"):
        run_curation(ks, tmp_path / "w" / "c3", raw_metrics="binary", binary_path=binary)
    assert binary.is_file()  # a given binary is never deleted


def test_params_file(tmp_path, ks_folder, fake_bombcell):
    ks, _ = ks_folder
    path = tmp_path / "bc.json"
    path.write_text(json.dumps({"minAmplitude": 25, "tauR_values": [0.001, 0.002]}))
    out = run_curation(ks, tmp_path / "w" / "c", raw_metrics="none", params_file=path)
    param = fake_bombcell["run"]["param"]
    assert param["minAmplitude"] == 25 and isinstance(param["tauR_values"], np.ndarray)
    assert out["params"]["minAmplitude"] == 25 and out["params"]["tauR_values"] == [0.001, 0.002]
    assert out["params"]["x"] is None  # NaN is not valid JSON
    json.dumps(out)
    # Bombcell is not allowed to plot or write figures from the pipeline
    assert param["plotGlobal"] is False and param["savePlots"] is False and param["verbose"] is False
    path.write_text(json.dumps({"notAParam": 1}))
    with pytest.raises(ValueError, match="notAParam"):
        run_curation(ks, tmp_path / "w" / "c2", raw_metrics="none", params_file=path)


def test_min_spikes_per_second(tmp_path, ks_folder, fake_bombcell):
    ks, recording = ks_folder
    path = tmp_path / "bc.json"
    path.write_text(json.dumps({"minNumSpikes": {"per_second": 0.05}}))
    run_curation(ks, tmp_path / "w" / "c", recording=recording, raw_metrics="none", params_file=path)
    expected = 0.05 * recording.get_total_duration()
    assert fake_bombcell["run"]["param"]["minNumSpikes"] == pytest.approx(expected)
    # without a recording: up to the last spike at the sorter's sampling rate
    run_curation(ks, tmp_path / "w" / "c2", raw_metrics="none", params_file=path)
    last = (np.load(ks / "spike_times.npy").max() + 1) / recording.get_sampling_frequency()
    assert fake_bombcell["run"]["param"]["minNumSpikes"] == pytest.approx(0.05 * last)
    path.write_text(json.dumps({"minNumSpikes": {"per_minute": 3}}))
    with pytest.raises(ValueError, match="per_second"):
        run_curation(ks, tmp_path / "w" / "c3", raw_metrics="none", params_file=path)


def test_mea_params_are_bombcell_parameters(tmp_path):
    bc = pytest.importorskip("bombcell")
    params = json.loads(MEA_PARAMS.read_text())
    known = bc.get_default_parameters(str(tmp_path), kilosort_version=4)
    assert not sorted(set(params) - set(known))
    # Hill's estimate is undefined at tauR == tauC (Bombcell fails on it)
    assert min(params["tauR_values"]) > params["tauC"]


def test_invalid_arguments_and_inputs(tmp_path, ks_folder, fake_bombcell):
    ks, _ = ks_folder
    with pytest.raises(ValueError, match="raw_metrics"):
        run_curation(ks, tmp_path / "w" / "c", raw_metrics="bogus")
    with pytest.raises(ValueError, match="inside"):
        run_curation(ks, ks / "out", raw_metrics="none")
    (ks / "templates.npy").unlink()
    with pytest.raises(FileNotFoundError, match="templates.npy"):
        run_curation(ks, tmp_path / "w" / "c", raw_metrics="none")


@pytest.mark.gpu
@pytest.mark.parametrize("raw_metrics", ["recording", "none"])
def test_real_kilosort4_and_bombcell(tmp_path, raw_metrics, request):
    from deephys.acquisition.sort import run_sort

    recording, gt = syn.ground_truth(tmp_path / "cache", duration=90.0, fs=20000.0, num_units=10, seed=0)
    folder = tmp_path / "well" / "sort"
    sorted_out = run_sort(recording, folder, preset="hdmea", overrides={"n_jobs": 4})
    ks = folder.parent / sorted_out["sorter_folder"]
    before = syn.listing(ks)
    cur = tmp_path / "well" / "curate"
    out = run_curation(ks, cur, recording=recording, raw_metrics=raw_metrics)
    assert syn.listing(ks) == before
    table = load_unit_types(cur.parent, out)
    assert len(table) == out["n_units"] > 0
    assert out["n_accepted"] == int(table["accepted"].sum())
    assert set(table["bc_unit_type"]) <= {0, 1, 2, 3, 4}
    assert (table["bc_label"] == table["bc_unit_type"].map(
        {0: "NOISE", 1: "GOOD", 2: "MUA", 3: "NON-SOMA", 4: "NON-SOMA MUA"})).all()
    assert table["accepted"].equals(table["bc_unit_type"].isin([1, 2]))
    assert set(table["unit_id"]) <= set(range(sorted_out["n_units"] + 100))
    assert table["unit_id"].is_unique
    assert not list(cur.rglob("recording.dat"))


def test_recorded_params_exclude_bombcell_results(tmp_path, ks_folder, fake_bombcell):
    """Bombcell adds its intermediate results to the parameter dict; the stage outputs and
    params.json keep the parameters as passed in."""
    ks, _ = ks_folder
    out = run_curation(ks, tmp_path / "w" / "c", raw_metrics="none")
    assert "raw_waveforms_id_match" not in out["params"]
    assert out["params"]["minAmplitude"] == fake_bombcell["run"]["param"]["minAmplitude"]
    saved = json.loads((tmp_path / "w" / "c" / "bombcell" / "params.json").read_text())
    assert "raw_waveforms_id_match" not in saved


def test_template_windows_follow_kilosort_geometry(tmp_path, ks_folder, fake_bombcell):
    ks, _ = ks_folder
    # Kilosort 4 defaults at 30 kHz: the windows equal Bombcell's own defaults
    np.save(ks / "ops.npy", np.array({"nt": 61, "nt0min": 20, "fs": 30000.0}, dtype=object), allow_pickle=True)
    run_curation(ks, tmp_path / "w" / "c", raw_metrics="none")
    p = fake_bombcell["run"]["param"]
    assert (p["spike_width"], p["waveform_baseline_window_start"], p["waveform_baseline_window_stop"],
            p["waveformBaselineNoiseWindow"]) == (61, 0, 10, 10)
    assert (p["minWidthFirstPeak_nonSomatic"], p["minWidthMainTrough_nonSomatic"]) == (4, 5)
    # short templates (e.g. 10 kHz): the baseline window must end before the trough
    np.save(ks / "ops.npy", np.array({"nt": 21, "nt0min": 7, "fs": 10000.0}, dtype=object), allow_pickle=True)
    run_curation(ks, tmp_path / "w" / "c2", raw_metrics="none")
    p = fake_bombcell["run"]["param"]
    assert p["spike_width"] == 21 and p["waveform_baseline_window_stop"] == 3 < 7
    # the non-somatic width thresholds stay the same times (4 and 5 samples at 30 kHz)
    assert p["minWidthFirstPeak_nonSomatic"] == pytest.approx(4 / 3)
    assert p["minWidthMainTrough_nonSomatic"] == pytest.approx(5 / 3)
    # without fs in ops: the sorter's sampling rate (params.py, 10 kHz)
    np.save(ks / "ops.npy", np.array({"nt": 31, "nt0min": 10}, dtype=object), allow_pickle=True)
    run_curation(ks, tmp_path / "w" / "c3", raw_metrics="none")
    assert fake_bombcell["run"]["param"]["minWidthFirstPeak_nonSomatic"] == pytest.approx(4 / 3)


def _block_layout():
    """Two 4 x 4 blocks of 17.5 µm electrodes, 400 µm apart (a block-wise MaxWell selection)."""
    xy = [(x * 17.5 + b * 400.0, y * 17.5) for b in (0, 1) for x in range(4) for y in range(4)]
    return np.array(xy)


def _decay_templates(xy, peaks, k, nt=31, trough=10):
    """One template per peak channel: a spike whose amplitude falls as exp(-k d) with the distance."""
    t = np.arange(nt)
    shape = -np.exp(-0.5 * ((t - trough) / 1.5) ** 2)
    out = np.zeros((len(peaks), nt, len(xy)))
    for i, p in enumerate(peaks):
        d = np.hypot(*(xy - xy[p]).T)
        out[i] = shape[:, None] * np.exp(-k * d)[None]
    return out


def test_spatial_decay_2d_recovers_the_decay():
    from deephys.acquisition.curate import spatial_decay_2d

    xy = _block_layout()
    T = _decay_templates(xy, [0, 5, 21], k=0.04)
    np.testing.assert_allclose(spatial_decay_2d(T, xy, 50.0), 0.04, rtol=1e-3)
    # the channels of the other block, 400 µm away, do not take part
    assert np.isnan(spatial_decay_2d(T, xy, 10.0)).all()  # too few channels within 10 µm
    lin = spatial_decay_2d(T, xy, 50.0, linear=True)
    assert (lin > 0).all()
    flat = np.zeros((1, 31, len(xy)))
    assert np.isnan(spatial_decay_2d(flat, xy)).all()


def test_spatial_decay_replaces_bombcell_fit_and_reclassifies(tmp_path, ks_folder, fake_bombcell):
    ks, _ = ks_folder
    xy = _block_layout()
    np.save(ks / "channel_positions.npy", xy)
    np.save(ks / "whitening_mat_inv.npy", np.eye(len(xy)))
    np.save(ks / "channel_map.npy", np.arange(len(xy), dtype=np.int32))
    np.save(ks / "templates.npy", _decay_templates(xy, [0, 5, 10, 17, 30], k=0.04).astype(np.float32))
    bc = sys.modules["bombcell"]
    run = bc.run_bombcell

    def run_bombcell(ks_dir, save_path, param, save_figures=False):
        run(ks_dir, save_path, param, save_figures)
        ids = np.arange(5)
        # Bombcell's column fit failed for every unit (its start value)
        qm = {"phy_clusterID": ids, "spatialDecaySlope": np.full(5, -0.1)}
        pd.DataFrame({"phy_clusterID": ids, "spatialDecaySlope": qm["spatialDecaySlope"]}).to_parquet(
            Path(save_path) / "templates._bc_qMetrics.parquet")
        return qm, {**param, "computeSpatialDecay": True, "spDecayLinFit": False}

    def get_quality_unit_type(param, qm):
        noise = (qm["spatialDecaySlope"] < 0.01) | (qm["spatialDecaySlope"] > 0.1)
        return noise.astype(float), np.where(noise, "NOISE", "GOOD")

    bc.run_bombcell, bc.get_quality_unit_type = run_bombcell, get_quality_unit_type
    out = run_curation(ks, tmp_path / "w" / "c", raw_metrics="none")
    table = load_unit_types(tmp_path / "w", out)
    assert table["bc_label"].tolist() == ["GOOD"] * 5 and table["accepted"].all()
    assert out["spatial_decay"] == "2d_50um" and out["spatial_decay_type_changes"] == 3  # units 0, 3 (NOISE) and 4 (MUA)
    work = tmp_path / "w" / "c" / "bombcell"
    q = pd.read_parquet(work / "templates._bc_qMetrics.parquet")
    np.testing.assert_allclose(q["spatialDecaySlope"], 0.04, rtol=1e-3)
    assert (q["spatialDecaySlope_bombcell"] == -0.1).all()
    assert (work / "cluster_spatialDecaySlope_bombcell.tsv").is_file()
    # Bombcell's own fit on request: its types stay
    out = run_curation(ks, tmp_path / "w" / "c2", raw_metrics="none", spatial_decay_radius_um=None)
    assert "spatial_decay" not in out
    assert load_unit_types(tmp_path / "w", out)["bc_label"].tolist() == ["NOISE", "GOOD", "GOOD", "NOISE", "MUA"]
    # Bombcell switched the metric off (coarse layout): nothing is replaced

    def run_off(ks_dir, save_path, param, save_figures=False):
        qm, p = run_bombcell(ks_dir, save_path, param, save_figures)
        return qm, {**p, "computeSpatialDecay": False}

    bc.run_bombcell = run_off
    out = run_curation(ks, tmp_path / "w" / "c3", raw_metrics="none")
    assert out["spatial_decay"] == "off"
    assert load_unit_types(tmp_path / "w", out)["bc_label"].tolist() == ["NOISE", "GOOD", "GOOD", "NOISE", "MUA"]


def test_duplicate_removal_copies_pc_features(tmp_path, ks_folder, fake_bombcell):
    ks, _ = ks_folder
    path = tmp_path / "bc.json"
    path.write_text(json.dumps({"removeDuplicateSpikes": True}))
    fake_bombcell_defaults = sys.modules["bombcell"].get_default_parameters

    def defaults(*args, **kwargs):
        return {**fake_bombcell_defaults(*args, **kwargs), "removeDuplicateSpikes": False}

    sys.modules["bombcell"].get_default_parameters = defaults
    with pytest.raises(FileNotFoundError, match="removeDuplicateSpikes"):
        run_curation(ks, tmp_path / "w" / "c", raw_metrics="none", params_file=path)
    n = len(np.load(ks / "spike_times.npy"))
    np.save(ks / "pc_features.npy", np.zeros((n, 3, 4), np.float32))
    np.save(ks / "pc_feature_ind.npy", np.zeros((5, 4), np.uint32))
    run_curation(ks, tmp_path / "w" / "c2", raw_metrics="none", params_file=path)
    assert fake_bombcell["run"]["param"]["removeDuplicateSpikes"] is True
