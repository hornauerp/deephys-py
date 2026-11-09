"""``EIAnalyzer`` workflow on synthetic bursting recordings."""

import json
import logging
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from synthetic_ei import bursting_recording

from deephys.ei import (ActivityParams, BurstEIParams, EIAnalyzer, EIParams, RecordingData,
                        movmean, unit_population_correlations)
from deephys.ei.metrics import BURST_EI_METRICS

PARAMS = EIParams(burst_ei=BurstEIParams(n_null=60), seed=3)


@pytest.fixture(scope="module")
def data():
    ra, labels, on_a = bursting_recording("A", seed=0, culture="c0", metadata={"DIV": 14, "Dose": 0})
    rb, _, on_b = bursting_recording("B", seed=1, culture="c1", metadata={"DIV": 21, "Dose": 1})
    return [ra, rb], labels, {"A": on_a, "B": on_b}


@pytest.fixture(scope="module")
def analyzer(data):
    recs, labels, _ = data
    a = EIAnalyzer(labels, recs, PARAMS)
    a.run_burst_analysis()
    return a


def test_network_bursts_found_independent_of_labels(analyzer, data):
    _, _, truth = data
    for rid, on in truth.items():
        nb = analyzer.network_bursts[rid]
        found = nb.bursts["Onset"]
        assert abs(found.size - on.size) <= 3
        # nearly every true burst is found, with its onset within 0.3 s
        assert (np.abs(found[:, None] - on[None, :]).min(axis=0) < 0.3).mean() > 0.95
        assert nb.unit_keys == list(analyzer.recordings[rid].spike_trains)


def test_summary_table(analyzer):
    t = analyzer.summarize_burst_ei()
    assert list(t["recording_id"]) == ["A", "B"] and list(t["culture"]) == ["c0", "c1"]
    assert t["valid"].all() and (t["n_i"] == 8).all() and (t["n_e"] == 24).all()
    for m in BURST_EI_METRICS:
        for suffix in ("", "_Null", "_PLower", "_PUpper"):
            assert m + suffix in t.columns
    for c in ("LatencyI", "LatencyE", "LatencyP", "LatencyDiffStrata", "LockedFreqAll",
              "SharedCoh5_15", "SharedLagEI", "SharedPeakP"):
        assert c in t.columns
    # I units fire before the burst peak and the excitatory in-burst rise exceeds the inhibitory
    assert (t["LatencyI"] < t["LatencyE"]).all()
    assert (t["IEContrastIn"] < 1).all() and (t["IEContrastIn_PLower"] < 0.05).all()
    assert np.isfinite(t["LockedReliabilityAll"]).all()
    g = analyzer.summarize_burst_ei(group_by=["DIV", "Dose", "missing"])
    assert list(g["DIV"]) == [14, 21] and g["missing"].isna().all()


def test_group_summary(analyzer):
    t = analyzer.summarize_burst_ei(group_by=["Dose"])
    g = EIAnalyzer.summarize_groups(t, ["Dose"])
    assert list(g["Dose"]) == [0, 1] and list(g["GroupCount"]) == [1, 1]
    np.testing.assert_allclose(g["median_IEContrastIn"], t["IEContrastIn"])
    assert (g["mean_SigIEContrastIn"] == 1).all()


def test_unit_timing_table(analyzer, data):
    ut = analyzer.unit_timing
    assert len(ut) == 64 and set(ut["recording_id"]) == {"A", "B"}
    assert list(ut.columns[:5]) == ["recording_id", "culture", "unit_key", "label", "Unit"]
    a = ut[ut["recording_id"] == "A"]
    assert (a["Unit"] == np.arange(32)).all()
    assert a.loc[a["label"] == 2, "Latency"].median() < a.loc[a["label"] == 1, "Latency"].median()


def test_swapped_labels_swap_the_populations(data):
    recs, labels, _ = data
    swapped = {k: 3.0 - v for k, v in labels.items()}
    a = EIAnalyzer(labels, recs[:1], PARAMS)
    b = EIAnalyzer(swapped, recs[:1], PARAMS)
    for x in (a, b):
        x.compute_network_bursts()
        x.compute_burst_ei()
    # bursts do not depend on the labels
    np.testing.assert_array_equal(a.network_bursts["A"].bursts["Onset"],
                                  b.network_bursts["A"].bursts["Onset"])
    va = a.burst_ei["A"].metrics.set_index("Metric")["Value"]
    vb = b.burst_ei["A"].metrics.set_index("Metric")["Value"]
    for x in ("FoldIn", "FoldPre", "FoldPost"):
        np.testing.assert_allclose(va["I" + x], vb["E" + x], rtol=1e-12)
        np.testing.assert_allclose(va["E" + x], vb["I" + x], rtol=1e-12)
    for x in ("In", "Pre", "Post"):
        np.testing.assert_allclose(va["IEContrast" + x] * vb["IEContrast" + x], 1.0, rtol=1e-12)
    assert (a.burst_ei["A"].n_i, a.burst_ei["A"].n_e) == (b.burst_ei["A"].n_e, b.burst_ei["A"].n_i)


def test_unlabelled_units_take_part_in_bursts_only(data):
    recs, labels, _ = data
    partial = {k: v for k, v in labels.items() if int(k.split(":")[1]) % 4}  # a quarter missing
    full = EIAnalyzer(labels, recs[:1], PARAMS)
    part = EIAnalyzer(pd.Series(partial), recs[:1], PARAMS)
    for x in (full, part):
        x.compute_network_bursts()
        x.compute_burst_ei()
    np.testing.assert_array_equal(full.network_bursts["A"].bursts["Onset"],
                                  part.network_bursts["A"].bursts["Onset"])
    lab = part.labels_of("A")
    assert np.isnan(lab).sum() == 8
    r = part.burst_ei["A"]
    assert r.n_e + r.n_i == 24 and r.units["Label"].isna().sum() == 8


def test_any_other_label_value_is_unlabelled(data):
    recs, labels, _ = data
    weird = {k: (v if int(k.split(":")[1]) < 20 else 5.0) for k, v in labels.items()}
    a = EIAnalyzer(weird, recs[:1], PARAMS)
    assert np.isnan(a.labels_of("A")[20:]).all() and not np.isnan(a.labels_of("A")[:20]).any()


def test_results_reproducible_and_seeded(data):
    recs, labels, _ = data
    out, bursts = [], None
    for seed in (3, 3, 4):
        a = EIAnalyzer(labels, recs[:1], EIParams(burst_ei=BurstEIParams(n_null=40), seed=seed))
        a.compute_network_bursts()
        if len(out) == 1:
            np.testing.assert_array_equal(a.network_bursts["A"].bursts["T_start"],
                                          bursts["A"].bursts["T_start"])
        # the same bursts for every seed: detection has random steps of its own, and on this
        # recording one burst is split under some seeds
        bursts = bursts or a.network_bursts
        a.network_bursts = bursts
        out.append(a.compute_burst_ei()["A"].metrics)
    pd.testing.assert_frame_equal(out[0], out[1])
    np.testing.assert_array_equal(out[0]["Value"].to_numpy(), out[2]["Value"].to_numpy())
    assert not np.array_equal(out[0]["NullMedian"].to_numpy(), out[2]["NullMedian"].to_numpy())


def test_steps_need_bursts(data):
    recs, labels, _ = data
    a = EIAnalyzer(labels, recs[:1], PARAMS)
    for step in (a.compute_burst_ei, a.compute_unit_timing, a.compute_burst_rhythm,
                 a.summarize_burst_ei, a.compute_correlations):
        with pytest.raises(RuntimeError):
            step()
    with pytest.raises(ValueError, match="Duplicate"):
        EIAnalyzer(labels, [recs[0], recs[0]])


def test_recording_without_units_or_bursts():
    quiet = RecordingData("Q", {}, 100.0, "cq")
    rec, labels, _ = bursting_recording("A", seed=2, duration=60.0, n_e=6, n_i=4)
    sparse = RecordingData("S", {k: v[:3] for k, v in rec.spike_trains.items()}, 60.0, "cs")
    a = EIAnalyzer(labels, [quiet, sparse], EIParams(burst_ei=BurstEIParams(n_null=5)))
    a.compute_network_bursts()
    assert a.network_bursts["Q"].bursts is None
    a.compute_burst_ei()
    a.compute_unit_timing()
    a.compute_burst_rhythm()
    assert list(a.burst_ei) == ["S"] and not a.burst_ei["S"].valid
    t = a.summarize_burst_ei()
    assert list(t["recording_id"]) == ["S"] and not t.loc[0, "valid"]
    assert t["IFoldIn"].isna().all()


def test_activity_traces(analyzer, caplog):
    with caplog.at_level(logging.WARNING):
        act = analyzer.compute_activity()
    assert "sec_cutout ends at 1200" in caplog.text  # window clipped to the 240 s recording
    a = act["A"]
    n_bins = 24000
    assert a.binned.shape == (32, n_bins) and a.x.shape == (n_bins,)
    assert a.x[0] == 0 and a.x[1] == pytest.approx(0.01)
    rec = analyzer.recordings["A"]
    lab = analyzer.labels_of("A")
    counts = np.array([np.histogram(rec.spike_trains[k], np.arange(n_bins + 1) * 0.01)[0]
                       for k in rec.spike_trains])
    np.testing.assert_array_equal(a.binned, counts)
    np.testing.assert_allclose(a.E_raw, counts[lab == 1].mean(axis=0))
    np.testing.assert_allclose(a.I_raw, counts[lab == 2].mean(axis=0))
    np.testing.assert_allclose(a.I, movmean(a.I_raw, 5))
    np.testing.assert_allclose(a.total, movmean(counts.mean(axis=0), 5))
    ok = a.E > 0
    np.testing.assert_allclose(a.ratio[ok], a.I[ok] / a.E[ok])
    assert np.isnan(a.ratio[~ok]).all()


def test_activity_options_and_unlabelled(data):
    recs, labels, _ = data
    partial = pd.Series(labels)
    partial[partial.index[:4]] = np.nan  # four E units unlabelled
    p = EIParams(activity=ActivityParams(sec_cutout=(10.0, 40.0), bin_size=0.05, rate_type="sum",
                                         ratio_method="perbin", smooth_window=4))
    a = EIAnalyzer(partial, recs[:1], p)
    act = a.compute_activity()["A"]
    assert act.binned.shape == (32, 600) and act.x[0] == 10.0
    lab = a.labels_of("A")
    np.testing.assert_allclose(act.E_raw, act.binned[lab == 1].sum(axis=0))
    # the total counts the labelled units only
    np.testing.assert_allclose(act.total, movmean(act.binned[~np.isnan(lab)].sum(axis=0), 4))
    ok = act.E_raw > 0
    per_bin = np.where(ok, act.I_raw / np.where(ok, act.E_raw, 1), np.nan)
    np.testing.assert_allclose(act.ratio, movmean(per_bin, 4, omitnan=True), equal_nan=True)
    # an infinite cutout takes the whole recording; without a duration it cannot
    whole = EIAnalyzer(partial, recs[:1], EIParams(activity=ActivityParams(sec_cutout=(0.0, np.inf))))
    assert whole.compute_activity()["A"].binned.shape == (32, 24000)
    nodur = RecordingData("N", recs[0].spike_trains, float("nan"))
    with pytest.raises(ValueError, match="finite"):
        EIAnalyzer(partial, [nodur], EIParams(activity=ActivityParams(sec_cutout=(0.0, np.inf)))
                   ).compute_activity()


def test_correlations(analyzer):
    analyzer.compute_activity()
    corr = analyzer.compute_correlations()["A"]
    act, lab = analyzer.activity["A"], analyzer.labels_of("A")
    assert set(corr.pop_corr) == {"I", "E"} and corr.pop_corr["E"].shape == (32,)
    np.testing.assert_array_equal(corr.cell_id, np.where(lab == 2, 2, 1))
    # leave-one-out for a unit of the E population, plain correlation for an I unit
    e_mean = act.binned[lab == 1].mean(axis=0)
    u = 3
    loo = (24 * e_mean - act.binned[u]) / 23
    assert corr.pop_corr["E"][u] == pytest.approx(np.corrcoef(act.binned[u], loo)[0, 1])
    i_mean = act.binned[lab == 2].mean(axis=0)
    assert corr.pop_corr["E"][30] == pytest.approx(np.corrcoef(act.binned[30], e_mean)[0, 1])
    assert corr.pop_corr["I"][30] == pytest.approx(
        np.corrcoef(act.binned[30], (8 * i_mean - act.binned[30]) / 7)[0, 1])
    # burst-locked populations: most units follow the excitatory trace
    assert np.median(corr.pop_corr["E"][lab == 1]) > 0.2


def test_unit_population_correlations_formula():
    rng = np.random.default_rng(1)
    x = rng.poisson(1.0, (4, 50)).astype(float)
    pops = [x[:2].mean(axis=0), x[2:].mean(axis=0)]
    out = unit_population_correlations(pops, x, [2, 2], np.array([0, 0, 1, -1]))
    loo = 2 * pops[0] - x[0]
    assert out[0][0] == pytest.approx(np.corrcoef(x[0], loo)[0, 1])
    assert out[1][3] == pytest.approx(np.corrcoef(x[3], pops[1])[0, 1])
    # a constant unit has no correlation
    x[1] = 3.0
    assert np.isnan(unit_population_correlations(pops, x, [2, 2], np.array([0, 0, 1, -1]))[0][1])


# ---- construction from a project ---------------------------------------------------------------
@pytest.fixture
def fake_project(tmp_path, monkeypatch):
    from deephys.acquisition import sort, split
    from deephys.ml.experiment import Experiment

    fs = 20000.0
    rng = np.random.default_rng(0)
    trains = {u: np.sort(rng.uniform(0, 30, 50 + 10 * u)) for u in range(5)}

    class Sorting:
        def __init__(self, shift):
            self.shift = shift

        def get_unit_spike_train(self, uid):
            return np.round((trains[int(uid)] + self.shift) * fs).astype(np.int64)

        def get_sampling_frequency(self):
            return fs

    folder = tmp_path / "wells" / "W1"
    folder.mkdir(parents=True)
    (folder / "manifest.json").write_text(json.dumps(
        {"stages": {"split": {"outputs": {}}, "sort": {"outputs": {}}}}), encoding="utf-8")
    pieces = [SimpleNamespace(segment_index=0, window_index=0, sorting=Sorting(0.0)),
              SimpleNamespace(segment_index=1, window_index=0, sorting=Sorting(1.0))]
    monkeypatch.setattr(split, "load_pieces", lambda f, o: pieces)
    monkeypatch.setattr(sort, "load_sorting", lambda f, o: Sorting(0.0))
    recs = pd.DataFrame({"recording_id": ["W1/s00w00", "W1/s01w00"], "well_id": "W1",
                         "segment_index": [0, 1], "window_index": 0, "duration_s": 30.0,
                         "chip_id": "chip1", "plating_date": "d1", "DIV": [14, 21]})
    # unit 4 has features in the first recording only
    units = pd.DataFrame({"recording_id": ["W1/s00w00"] * 5 + ["W1/s01w00"] * 4,
                          "unit_id": [0, 1, 2, 3, 4, 0, 1, 2, 3]})
    exp = Experiment(units, recs, ["DIV", "chip_id", "plating_date"])
    monkeypatch.setattr(Experiment, "from_project", classmethod(lambda cls, root, wells=None: exp))
    table = pd.DataFrame({"label": [1.0, 2.0, 1.0, np.nan], "label_composition": [2, 2, 1, 1]},
                         index=["W1:0", "W1:1", "W1:2", "W1:3"])
    return tmp_path, table, trains, fs


def test_from_project(fake_project):
    root, table, trains, fs = fake_project
    a = EIAnalyzer.from_project(root, table)
    assert list(a.recordings) == ["W1/s00w00", "W1/s01w00"]
    r0, r1 = (a.recordings[k] for k in a.recordings)
    assert list(r0.spike_trains) == ["W1:0", "W1:1", "W1:2", "W1:3", "W1:4"]  # all units
    assert list(r1.spike_trains) == ["W1:0", "W1:1", "W1:2", "W1:3"]
    np.testing.assert_allclose(r0.spike_trains["W1:2"], trains[2], atol=1 / fs)
    np.testing.assert_allclose(r1.spike_trains["W1:2"], trains[2] + 1.0, atol=1 / fs)
    assert r0.duration == 30.0 and r0.culture == "chip1|d1" and r1.metadata["DIV"] == 21
    np.testing.assert_array_equal(a.labels_of("W1/s00w00"), [1, 2, 1, np.nan, np.nan])
    assert isinstance(a.params, EIParams)


def test_from_project_options(fake_project):
    root, table, *_ = fake_project

    class Result:  # a CellTypeResult-like object
        units = table

    a = EIAnalyzer.from_project(root, Result(), label_column="label_composition",
                                units="classified", recordings=["W1/s01w00"])
    assert list(a.recordings) == ["W1/s01w00"]
    assert list(a.recordings["W1/s01w00"].spike_trains) == ["W1:0", "W1:1", "W1:2", "W1:3"]
    np.testing.assert_array_equal(a.labels_of("W1/s01w00"), [2, 2, 1, 1])
    q = EIAnalyzer.from_project(root, table, units="classified", query="DIV < 20")
    assert list(q.recordings) == ["W1/s00w00"]
    assert list(q.recordings["W1/s00w00"].spike_trains) == ["W1:0", "W1:1", "W1:2", "W1:3"]


def test_labels_per_recording(data):
    recs, labels, _ = data
    keys = list(labels)
    # recording B relabels every unit (e.g. classified separately); A keeps the unit labels
    swapped_b = pd.Series({("B", k): 3.0 - labels[k] for k in keys})
    per = pd.concat([pd.Series({("A", k): labels[k] for k in keys}), swapped_b])
    a = EIAnalyzer(per, recs, PARAMS)
    np.testing.assert_array_equal(a.labels_of("A"), [labels[k] for k in recs[0].spike_trains])
    np.testing.assert_array_equal(a.labels_of("B"), [3.0 - labels[k] for k in recs[1].spike_trains])
    table = per.rename("label").rename_axis(["recording_id", "unit_key"]).reset_index()
    b = EIAnalyzer(table, recs, PARAMS)
    np.testing.assert_array_equal(b.labels_of("B"), a.labels_of("B"))
    # labels of a recording take precedence; units missing there fall back to the unit labels
    mixed = pd.Series({("B", keys[0]): 3.0 - labels[keys[0]]})
    c = EIAnalyzer(labels, recs, PARAMS)
    c.recording_labels = {"B": mixed.droplevel(0)}
    lab_b = dict(zip(recs[1].spike_trains, c.labels_of("B")))
    assert lab_b[keys[0]] == 3.0 - labels[keys[0]] and lab_b[keys[1]] == labels[keys[1]]
    with pytest.raises(ValueError, match="recording_id"):
        EIAnalyzer(pd.DataFrame({"unit_key": keys, "label": 1.0}), recs, PARAMS)


def test_from_project_labels_per_recording(fake_project):
    root, table, *_ = fake_project
    per = pd.DataFrame({"recording_id": ["W1/s00w00", "W1/s01w00"], "unit_key": ["W1:0", "W1:0"],
                        "label": [1.0, 2.0]})
    a = EIAnalyzer.from_project(root, per, units="classified")
    np.testing.assert_array_equal(a.labels_of("W1/s00w00"), [1.0])
    np.testing.assert_array_equal(a.labels_of("W1/s01w00"), [2.0])
