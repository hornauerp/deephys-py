import hashlib
import json

import numpy as np
import pytest
import spikeinterface.core as sc
import spikeinterface.preprocessing as spre

import synthetic_maxwell as syn
from deephys.acquisition import analyze as an
from deephys.acquisition import maxwell as mx
from deephys.acquisition import recording as rc

FS = 20000.0


def _ground_truth(gain=1.0, n_pieces=2, duration=6.0):
    rec, sorting = sc.generate_ground_truth_recording(
        durations=[duration], sampling_frequency=FS, num_channels=8, num_units=4, seed=0
    )
    rec.set_channel_gains(gain)
    rec.set_channel_offsets(0.0)
    n = rec.get_num_samples()
    edges = np.linspace(0, n, n_pieces + 1).astype(int)
    pieces = [rec.frame_slice(a, b) for a, b in zip(edges[:-1], edges[1:])]
    return rec, pieces, sorting


# ------------------------------------------------------------------ filtering


def test_filtered_concatenation_layout_matches_plain_concatenation():
    rec, pieces, _ = _ground_truth(n_pieces=3)
    plain = sc.concatenate_recordings(pieces)
    filt = an.filtered_concatenation(pieces, 150.0)
    assert filt.get_num_samples() == plain.get_num_samples() == rec.get_num_samples()
    assert filt.get_num_segments() == 1
    assert filt.get_dtype() == np.float32
    np.testing.assert_array_equal(filt.get_channel_gains(), plain.get_channel_gains())
    np.testing.assert_array_equal(filt.get_channel_ids(), plain.get_channel_ids())
    with pytest.raises(ValueError):
        an.filtered_concatenation([])


def test_filter_does_not_cross_junction():
    rng = np.random.default_rng(0)
    n = 20000
    a = rng.normal(0, 5, (n, 2)).astype(np.float32)
    b = (rng.normal(0, 5, (n, 2)) + 3000).astype(np.float32)  # large DC offset
    ra, rb = (sc.NumpyRecording([x], FS) for x in (a, b))
    filt = an.filtered_concatenation([ra, rb], 150.0)
    alone = an.filtered_concatenation([ra], 150.0)
    tail = filt.get_traces(start_frame=n - 200, end_frame=n)
    np.testing.assert_allclose(tail, alone.get_traces(start_frame=n - 200, end_frame=n), atol=1e-4)

    # filtering after concatenation does leak the offset into the end of the first piece
    leaky = spre.highpass_filter(
        sc.concatenate_recordings([ra, rb]), freq_min=150.0, margin_ms=5.0, dtype="float32"
    )
    assert np.abs(leaky.get_traces(start_frame=n - 20, end_frame=n)).max() > 50
    assert np.abs(tail).max() < 50


# ------------------------------------------------------------------ Kilosort templates


def _fake_ks(folder, version, n_templates=3, n_ch=4, n_samples=12, seed=0, clusters=None):
    rng = np.random.default_rng(seed)
    folder.mkdir(parents=True)
    templates = rng.normal(0, 1, (n_templates, n_samples, n_ch)).astype(np.float32)
    winv = (np.eye(n_ch) * 3 + rng.normal(0, 0.3, (n_ch, n_ch))).astype(np.float32)
    spike_templates = np.repeat(np.arange(n_templates), [5, 7, 9]).astype(np.uint32)
    spike_clusters = spike_templates if clusters is None else np.asarray(clusters, np.uint32)
    amplitudes = rng.uniform(5, 15, spike_templates.size)
    np.save(folder / "templates.npy", templates)
    np.save(folder / "whitening_mat_inv.npy", winv)
    np.save(folder / "spike_templates.npy", spike_templates)
    np.save(folder / "spike_clusters.npy", spike_clusters)
    np.save(folder / "amplitudes.npy", amplitudes)
    np.save(folder / "channel_map.npy", np.arange(n_ch, dtype=np.int32) + 10)
    (folder / "params.py").write_text("sample_rate = 20000.\n")
    if version == 4:
        np.save(folder / "ops.npy", np.array({"a": 1}, dtype=object), allow_pickle=True)
        np.save(folder / "kept_spikes.npy", np.ones(spike_templates.size, bool))
    else:
        (folder / "rez.mat").write_bytes(b"not a real mat file")
    return templates.astype(np.float64), winv.astype(np.float64), spike_templates, amplitudes


def _trough(t):
    return -t.min()


def test_kilosort4_amplitude_rule(tmp_path):
    ks = tmp_path / "ks4"
    templates, winv, _, _ = _fake_ks(ks, 4)
    assert an.detect_kilosort_version(ks) == 4
    out = an.kilosort_templates_uv(ks, gain_to_uv=6.25)
    assert out.unit_ids.tolist() == [0, 1, 2]
    for u in range(3):
        expected = templates[u] @ winv * 6.25
        np.testing.assert_allclose(out.templates_uv[u], expected, rtol=1e-5)
        assert out.amplitude_uv[u] == pytest.approx(_trough(expected), rel=1e-5)
        assert out.peak_channel[u] == np.unravel_index(expected.argmin(), expected.shape)[1]
    assert out.templates_uv.dtype == np.float32
    np.testing.assert_array_equal(out.channel_ids, np.arange(4) + 10)
    sub = an.kilosort_templates_uv(ks, 6.25, unit_ids=[2, 0])
    assert sub.unit_ids.tolist() == [2, 0]
    np.testing.assert_allclose(sub.amplitude_uv, out.amplitude_uv[[2, 0]])


def test_older_kilosort_scales_by_median_amplitude_and_scaleproc(tmp_path):
    ks = tmp_path / "ks25"
    templates, winv, st, amps = _fake_ks(ks, 3)
    assert an.detect_kilosort_version(ks) == 3
    out = an.kilosort_templates_uv(ks, 6.25)  # unreadable rez.mat -> default scaleproc 200
    for u in range(3):
        expected = templates[u] @ winv * 6.25 * np.median(amps[st == u]) / 200.0
        assert out.amplitude_uv[u] == pytest.approx(_trough(expected), rel=1e-5)

    (tmp_path / "spikeinterface_params.json").write_text(
        '{"sorter_name": "kilosort2_5", "sorter_params": {"scaleproc": 100, "x": Infinity}}'
    )
    out = an.kilosort_templates_uv(ks, 6.25)
    expected = templates[1] @ winv * 6.25 * np.median(amps[st == 1]) / 100.0
    assert out.amplitude_uv[1] == pytest.approx(_trough(expected), rel=1e-5)


def test_version_detection_and_override(tmp_path):
    ks = tmp_path / "ks"
    _fake_ks(ks, 3)
    (tmp_path / "spikeinterface_params.json").write_text('{"sorter_name": "kilosort4"}')
    assert an.detect_kilosort_version(ks) == 4
    # explicit version wins; KS4 rule needs no amplitudes.npy
    (ks / "amplitudes.npy").unlink()
    an.kilosort_templates_uv(ks, 1.0, kilosort_version=4)
    with pytest.raises(FileNotFoundError):
        an.kilosort_templates_uv(ks, 1.0, kilosort_version=3)


def test_merged_clusters_use_count_weighted_template_average(tmp_path):
    ks = tmp_path / "ks4"
    # templates 0 (5 spikes) and 1 (7 spikes) merged into cluster 0; template 2 -> cluster 2
    clusters = np.repeat([0, 0, 2], [5, 7, 9])
    templates, winv, _, _ = _fake_ks(ks, 4, clusters=clusters)
    out = an.kilosort_templates_uv(ks, 2.0)
    assert out.unit_ids.tolist() == [0, 2]
    mean = (5 * templates[0] + 7 * templates[1]) / 12
    np.testing.assert_allclose(out.templates_uv[0], mean @ winv * 2.0, rtol=1e-5)
    np.testing.assert_allclose(out.templates_uv[1], templates[2] @ winv * 2.0, rtol=1e-5)
    with pytest.raises(ValueError):
        an.kilosort_templates_uv(ks, 2.0, unit_ids=[1])


def test_sorter_folder_is_not_modified(tmp_path):
    ks = tmp_path / "ks"
    _fake_ks(ks, 3)

    def snapshot():
        return {
            p.name: (hashlib.md5(p.read_bytes()).hexdigest(), p.stat().st_mtime_ns)
            for p in ks.iterdir()
        }

    before = snapshot()
    an.kilosort_templates_uv(ks, 1.0)
    assert snapshot() == before


def test_invalid_gain(tmp_path):
    ks = tmp_path / "ks"
    _fake_ks(ks, 4)
    with pytest.raises(ValueError):
        an.kilosort_templates_uv(ks, 0.0)


# ------------------------------------------------------------------ run_analyze


def _ks_from_sorting(folder, sorting, n_ch=8, n_samples=20):
    folder.mkdir(parents=True)
    vec = sorting.to_spike_vector()
    n_units = sorting.get_num_units()
    rng = np.random.default_rng(1)
    templates = rng.normal(0, 1, (n_units, n_samples, n_ch)).astype(np.float32)
    np.save(folder / "templates.npy", templates)
    np.save(folder / "whitening_mat_inv.npy", np.eye(n_ch, dtype=np.float32))
    np.save(folder / "spike_templates.npy", vec["unit_index"].astype(np.uint32))
    np.save(folder / "spike_clusters.npy", vec["unit_index"].astype(np.uint32))
    np.save(folder / "kept_spikes.npy", np.ones(vec.size, bool))
    return templates


@pytest.mark.parametrize("source", ["kilosort", "analyzer"])
def test_run_analyze(tmp_path, source):
    _, pieces, sorting = _ground_truth(gain=2.0)
    ks = tmp_path / "sorter"
    templates = _ks_from_sorting(ks, sorting)
    well = tmp_path / "well"
    out = an.run_analyze(
        pieces, sorting, well / "analyze", waveform_source=source, sorter_folder=ks,
        max_spikes_per_unit=50,
    )
    json.dumps(out)
    assert out["waveform_source"] == source and out["n_units"] == 4
    assert out["analyzer_folder"] == "analyze/analyzer"
    assert out["templates_file"] == f"analyze/templates_{'kilosort' if source == 'kilosort' else 'analyzer'}.npz"
    for ext in an.EXTENSIONS:
        assert ext in out["extensions"]

    loaded = sc.load_sorting_analyzer(well / out["analyzer_folder"])
    assert loaded.get_extension("templates") is not None

    t = an.load_templates(well, out)
    assert t.templates_uv.shape[0] == 4 and t.templates_uv.shape[2] == 8
    if source == "kilosort":
        np.testing.assert_allclose(t.templates_uv, templates * 2.0, rtol=1e-5)
        np.testing.assert_allclose(t.amplitude_uv, -templates.min(axis=(1, 2)) * 2.0, rtol=1e-5)
    else:
        assert np.all(t.amplitude_uv > 0)


def test_analyzer_templates_scale_with_gain(tmp_path):
    amps = []
    for gain in (1.0, 3.0):
        _, pieces, sorting = _ground_truth(gain=gain)
        out = an.run_analyze(
            pieces, sorting, tmp_path / f"g{gain}" / "analyze", waveform_source="analyzer",
            max_spikes_per_unit=50,
        )
        amps.append(an.load_templates(tmp_path / f"g{gain}", out).amplitude_uv)
    np.testing.assert_allclose(amps[1] / amps[0], 3.0, rtol=1e-3)


def test_run_analyze_unit_selection_and_errors(tmp_path):
    _, pieces, sorting = _ground_truth()
    ks = tmp_path / "sorter"
    _ks_from_sorting(ks, sorting)
    out = an.run_analyze(
        pieces, sorting, tmp_path / "w" / "analyze", sorter_folder=ks, unit_ids=["1", "3"],
        max_spikes_per_unit=20,
    )
    assert out["n_units"] == 2
    assert an.load_templates(tmp_path / "w", out).unit_ids.tolist() == [1, 3]
    with pytest.raises(ValueError):
        an.run_analyze(pieces, sorting, tmp_path / "x" / "analyze", waveform_source="kilosort")
    with pytest.raises(ValueError):
        an.run_analyze(pieces, sorting, tmp_path / "x" / "analyze", waveform_source="nope")


# ------------------------------------------------------------------ recording.py hook


def test_prepare_experiment_return_pieces(tmp_path, electrodes):
    for name, els, t in (("a", electrodes["first"], "09"), ("b", electrodes["second"], "08")):
        path = tmp_path / "240610" / f"{name}.raw.h5"
        path.parent.mkdir(parents=True, exist_ok=True)
        syn.write_maxwell_file(
            path, wells={"well000": [els]}, n_samples=2000, chip_id="c",
            start_times={("well000", 0): f"2024-06-10 {t}:00:00"},
        )
    (exp,) = mx.group_sessions(mx.discover(tmp_path))
    rec, table, _, pieces = rc.prepare_experiment(exp, windows=[(0.0, 0.1), None], return_pieces=True)
    assert len(pieces) == 2
    assert sum(p.get_num_samples() for p in pieces) == rec.get_num_samples()
    assert all(p.get_num_channels() == rec.get_num_channels() for p in pieces)
    filt = an.filtered_concatenation(pieces)
    assert filt.get_num_samples() == rec.get_num_samples()
    assert len(rc.prepare_experiment(exp, return_pieces=False)) == 3


def test_auto_source_prefers_analyzer_and_falls_back(tmp_path, monkeypatch):
    _, pieces, sorting = _ground_truth(gain=2.0)
    ks = tmp_path / "sorter"
    templates = _ks_from_sorting(ks, sorting)
    out = an.run_analyze(pieces, sorting, tmp_path / "a" / "analyze", sorter_folder=ks,
                         max_spikes_per_unit=50)
    assert out["waveform_source"] == "analyzer"
    assert out["templates_file"] == "analyze/templates_analyzer.npz"

    def broken(analyzer):
        raise RuntimeError("no templates")

    monkeypatch.setattr(an, "_analyzer_templates", broken)
    out = an.run_analyze(pieces, sorting, tmp_path / "b" / "analyze", sorter_folder=ks,
                         max_spikes_per_unit=50)
    assert out["waveform_source"] == "kilosort"
    np.testing.assert_allclose(an.load_templates(tmp_path / "b", out).templates_uv, templates * 2.0,
                               rtol=1e-5)
    with pytest.raises(RuntimeError, match="no templates"):  # nothing to fall back to
        an.run_analyze(pieces, sorting, tmp_path / "c" / "analyze", max_spikes_per_unit=50)


# ------------------------------------------------------------------ half-recording templates


def test_half_templates_split_at_midpoint(tmp_path):
    rec, pieces, sorting = _ground_truth(gain=2.0)
    filt = an.filtered_concatenation(pieces)
    out = an.run_analyze(pieces, sorting, tmp_path / "w" / "analyze", waveform_source="analyzer",
                         max_spikes_per_unit=10_000, split_half_templates=True)
    assert out["halves_file"] == "analyze/templates_halves.npz"
    json.dumps(out)
    with np.load(tmp_path / "w" / out["halves_file"]) as z:
        t, n_spikes, ids, nbefore = z["templates"], z["n_spikes"], z["unit_ids"], int(z["nbefore"])
        assert z["xy_um"].shape == (8, 2) and z["electrode_ids"].shape == (8,)
        assert float(z["fs"]) == FS
    assert t.shape == (4, 80, 8, 2) and t.dtype == np.float32 and nbefore == 40
    mid = rec.get_num_samples() // 2
    for k, u in enumerate(sorting.unit_ids):
        st = sorting.get_unit_spike_train(u)
        assert n_spikes[k].tolist() == [int((st < mid).sum()), int((st >= mid).sum())]
    # all spikes used: the spike-count-weighted halves give the full template
    full = an.load_templates(tmp_path / "w", out).templates_uv
    weighted = (t * n_spikes[:, None, None, :]).sum(axis=3) / n_spikes.sum(axis=1)[:, None, None]
    assert full.shape[1] == 60  # analyzer window: 1 ms before, 2 ms after
    np.testing.assert_allclose(weighted[:, 20:80], full, rtol=0, atol=1e-3)
    assert ids.tolist() == list(sorting.unit_ids)
    assert out["halves"]["min_spikes_per_half"] == n_spikes.min() > 0

    # a unit without spikes in the second half gets NaN there
    first = sc.NumpySorting.from_unit_dict(
        [{0: np.array([1000, 5000, 20000]), 1: np.array([2000, mid + 100])}], FS)
    info = an.half_templates(filt, first, tmp_path / "h.npz", max_spikes_per_unit=10)
    assert info["min_spikes_per_half"] == 0
    with np.load(tmp_path / "h.npz") as z:
        assert np.isnan(z["templates"][0, :, :, 1]).all() and np.isfinite(z["templates"][0, :, :, 0]).all()
        assert np.isfinite(z["templates"][1]).all()
