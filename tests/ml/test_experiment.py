import json

import numpy as np
import pandas as pd
import pytest

from deephys.ml.experiment import Experiment


def _well(root, well_id, chip, plating, conditions, n_units=4, seed=0):
    rng = np.random.default_rng(seed)
    folder = root / "wells" / well_id
    (folder / "features").mkdir(parents=True)
    units, nets = [], []
    for seg in range(len(conditions)):
        for u in range(n_units):
            units.append({"segment_index": seg, "window_index": 0, "unit_id": u,
                          "FiringRate": rng.random() + seg, "HalfWidth": rng.random()})
        nets.append({"segment_index": seg, "window_index": 0, "duration_s": 600.0,
                     "PeakFR": rng.random() * 10})
    pd.DataFrame(units).to_parquet(folder / "features" / "units.parquet")
    pd.DataFrame(nets).to_parquet(folder / "features" / "network.parquet")
    manifest = {
        "schema": 1, "well_id": well_id, "inputs": [], "segments": [],
        "config": {"run": {}, "well": {
            "session": "251020", "chip_id": chip, "stream_id": "well000",
            "metadata": [{"condition": c, "plating_date": plating, "div": 14,
                          "extra": {"dose": float(i)}} for i, c in enumerate(conditions)]}},
        "stages": {"features": {"status": "done", "outputs": {
            "units_file": "features/units.parquet", "network_file": "features/network.parquet"}}},
    }
    (folder / "manifest.json").write_text(json.dumps(manifest))


@pytest.fixture
def project(tmp_path):
    _well(tmp_path, "w1", "A", "2025-10-01", ["ctrl", "drug"], seed=1)
    _well(tmp_path, "w2", "B", "2025-10-01", ["ctrl", "drug"], seed=2)
    _well(tmp_path, "w3", "A", "2025-10-01", ["ctrl"], seed=3)  # same culture as w1
    bad = tmp_path / "wells" / "w4"
    bad.mkdir(parents=True)
    (bad / "manifest.json").write_text(json.dumps({"schema": 1, "well_id": "w4", "stages": {}}))
    return tmp_path


def test_tables_and_metadata(project):
    exp = Experiment.from_project(project)
    assert set(exp.recordings["well_id"]) == {"w1", "w2", "w3"}  # w4 has no features
    assert len(exp.recordings) == 5 and len(exp.units) == 20
    r = exp.recordings.set_index("recording_id")
    assert r.loc["w1/s01w00", "condition"] == "drug" and r.loc["w1/s01w00", "dose"] == 1.0
    assert "PeakFR" in exp.feature_columns("recording")
    assert "condition" not in exp.feature_columns("recording")


def test_unit_summaries(project):
    exp = Experiment.from_project(project)
    t = exp.recording_table(unit_summary=["median"]).set_index("recording_id")
    u = exp.units[exp.units.recording_id == "w2/s00w00"]
    assert t.loc["w2/s00w00", "FiringRate_median"] == pytest.approx(u["FiringRate"].median())
    assert t.loc["w2/s00w00", "n_units"] == 4


def test_matrix_groups_cultures(project):
    exp = Experiment.from_project(project)
    X, y, groups = exp.matrix("recording", label="condition")
    assert list(X.columns) == ["PeakFR"] and len(X) == len(y) == len(groups) == 5
    g = pd.Series(groups.values, index=exp.recordings["well_id"].values)
    assert g["w1"].iloc[0] == g["w3"]  # same chip and plating date: one culture
    assert g["w1"].iloc[0] != g["w2"].iloc[0]
    _, _, g_rec = exp.matrix("unit", label="condition", cv_level="recording")
    assert g_rec.nunique() == 5
    Xq, _, _ = exp.matrix("recording", query="segment_index == 0")
    assert len(Xq) == 3
    with pytest.raises(KeyError):
        exp.matrix("recording", label="genotype")


def _signal_project(root, n_cultures=8, seed=0):
    """Cultures with ctrl/drug segments; drug raises FiringRate, plate shifts everything."""
    rng = np.random.default_rng(seed)
    for c in range(n_cultures):
        folder = root / "wells" / f"w{c}"
        (folder / "features").mkdir(parents=True)
        plate_shift = 3.0 * (c % 2)
        units, nets = [], []
        for seg, cond in enumerate(["ctrl", "drug"]):
            for u in range(12):
                units.append({"segment_index": seg, "window_index": 0, "unit_id": u,
                              "FiringRate": plate_shift + (1.5 if cond == "drug" else 0) + rng.normal(0, 0.5),
                              "Noise": rng.normal()})
            nets.append({"segment_index": seg, "window_index": 0, "duration_s": 600.0,
                         "PeakFR": plate_shift + rng.normal()})
        pd.DataFrame(units).to_parquet(folder / "features" / "units.parquet")
        pd.DataFrame(nets).to_parquet(folder / "features" / "network.parquet")
        well = {"session": "251020", "chip_id": f"C{c}", "stream_id": "well000",
                "metadata": [{"condition": cond, "plating_date": "2025-10-01",
                              "extra": {"plate": f"P{c % 2}"}} for cond in ["ctrl", "drug"]]}
        (folder / "manifest.json").write_text(json.dumps({
            "schema": 1, "well_id": f"w{c}", "config": {"well": well},
            "stages": {"features": {"status": "done", "outputs": {
                "units_file": "features/units.parquet", "network_file": "features/network.parquet"}}}}))
    return root


def test_classify_end_to_end_with_normalisation(tmp_path):
    exp = Experiment.from_project(_signal_project(tmp_path))
    res = exp.classify("condition", level="unit", normalization="combat_then_global",
                       norm_var="plate", cv=4, seed=1)
    assert res.summary()["balanced_accuracy"] > 0.8
    # Cultures are never split across folds
    _, _, groups = exp.matrix("unit", label="condition")
    pred = res.predictions()
    pred["culture"] = groups.to_numpy()[pred["Row"].to_numpy()]
    assert pred.groupby("culture")["Fold"].nunique().max() == 1


def test_classify_random_labels_stays_at_chance(tmp_path):
    exp = Experiment.from_project(_signal_project(tmp_path, seed=3))
    rng = np.random.default_rng(0)
    exp.units["random"] = rng.choice(["a", "b"], size=len(exp.units))
    exp.metadata_columns.append("random")
    res = exp.classify("random", level="unit", normalization="group_then_global", cv=4, seed=2)
    assert abs(res.summary()["balanced_accuracy"] - 0.5) < 0.12


def test_regress_runs(tmp_path):
    exp = Experiment.from_project(_signal_project(tmp_path))
    exp.units["drug_dose"] = (exp.units["condition"] == "drug").astype(float)
    exp.metadata_columns.append("drug_dose")
    res = exp.regress("drug_dose", level="unit", cv=4, seed=0)
    assert res.summary()["R2_pooled"] > 0.3


def test_culture_ids_with_missing_keys(project):
    exp = Experiment.from_project(project)
    t = exp.recordings.copy()
    t.loc[t.index[0], "chip_id"] = None
    ids = exp.culture_ids(t)
    assert ids.iloc[0] == t["well_id"].iloc[0] and ids.notna().all()


def _timecourse_project(root, n_cultures=10, seed=0):
    """Cultures recorded at DIV 7, 14 and 21; condition B grows faster."""
    rng = np.random.default_rng(seed)
    for c in range(n_cultures):
        folder = root / "wells" / f"w{c}"
        (folder / "features").mkdir(parents=True)
        cond = "A" if c % 2 == 0 else "B"
        units, nets = [], []
        for seg, div in enumerate([7, 14, 21]):
            growth = (1.0 if cond == "A" else 2.0) * seg
            for u in range(5):
                units.append({"segment_index": seg, "window_index": 0, "unit_id": u,
                              "FiringRate": 1 + growth + rng.normal(0, 0.2)})
            nets.append({"segment_index": seg, "window_index": 0, "duration_s": 600.0,
                         "BurstRate": 1 + growth + rng.normal(0, 0.2), "Other": rng.normal()})
        pd.DataFrame(units).to_parquet(folder / "features" / "units.parquet")
        pd.DataFrame(nets).to_parquet(folder / "features" / "network.parquet")
        well = {"session": "251020", "chip_id": f"C{c}", "stream_id": "well000",
                "metadata": [{"condition": cond, "plating_date": "2025-10-01", "div": str(div + (c == 3)),
                              "extra": {"run": "000053"}} for div in [7, 14, 21]]}
        cols = {"activity": {"unit": ["FiringRate"], "network": []},
                "bursts": {"unit": [], "network": ["BurstRate"]}}
        (folder / "manifest.json").write_text(json.dumps({
            "schema": 1, "well_id": f"w{c}", "config": {"well": well},
            "stages": {"features": {"status": "done", "outputs": {
                "units_file": "features/units.parquet", "network_file": "features/network.parquet",
                "columns": cols}}}}))
    return root


def test_numeric_metadata_and_identifiers(tmp_path):
    exp = Experiment.from_project(_timecourse_project(tmp_path))
    assert pd.api.types.is_numeric_dtype(exp.recordings["div"])  # "7" -> 7
    assert exp.recordings["run"].iloc[0] == "000053"                # leading zero: stays text
    assert len(exp.recordings.query("div == 14")) == 9


def test_feature_groups(tmp_path):
    exp = Experiment.from_project(_timecourse_project(tmp_path))
    assert exp.feature_groups["bursts"]["network"] == ["BurstRate"]
    X, _, _ = exp.matrix("recording", features=["bursts"])
    assert list(X.columns) == ["BurstRate"]
    X, _, _ = exp.matrix("recording", features=["activity", "Other"], unit_summary=["median"])
    assert list(X.columns) == ["FiringRate_median", "Other"]
    X, _, _ = exp.matrix("unit", features="activity")
    assert list(X.columns) == ["FiringRate"]
    with pytest.raises(KeyError, match="neither a column nor a feature family"):
        exp.matrix("recording", features=["nonsense"])


def test_empty_selection_is_a_clear_error(tmp_path):
    exp = Experiment.from_project(_timecourse_project(tmp_path))
    with pytest.raises(ValueError, match="No recording rows left"):
        exp.matrix("recording", query="div == 99")


def test_culture_level_matrix_and_classification(tmp_path):
    exp = Experiment.from_project(_timecourse_project(tmp_path))
    X, y, g = exp.matrix("culture", label="condition", features=["bursts"], grouping=("div", [7, 14, 21]))
    assert list(X.columns) == ["BurstRate_7", "BurstRate_14", "BurstRate_21"]
    assert len(X) == 10 and g.is_unique  # culture 3 (DIV 8/15/22) matches within tolerance 1
    Xs, _, _ = exp.matrix("culture", features=["bursts"], grouping=("div", [7, 14, 21]),
                          grouping_tolerance=0)
    assert len(Xs) == 9  # without tolerance culture 3 misses every value and is dropped
    Xb, _, _ = exp.matrix("culture", features=["bursts"], grouping=("div", [7, 21]),
                          culture_normalization="baseline")
    np.testing.assert_allclose(Xb["BurstRate_7"], 1.0)
    Xc, _, _ = exp.matrix("culture", features=["bursts"], grouping=("div", [7, 14, 21]),
                          culture_normalization="scaled")
    assert Xc.min().min() >= 0 and Xc.max().max() <= 1
    # enough cultures that the forest's minimum leaf size allows splits
    big = Experiment.from_project(_timecourse_project(tmp_path / "big", n_cultures=40))
    res = big.classify("condition", level="culture", features=["bursts"], grouping=("div", [7, 14, 21]),
                       cv=5, seed=0)
    assert res.summary()["balanced_accuracy"] > 0.8
    with pytest.raises(ValueError, match="grouping"):
        exp.matrix("culture", label="condition")


def test_small_data_forest_warning_and_subset_clustering(tmp_path, caplog):
    exp = Experiment.from_project(_timecourse_project(tmp_path))
    with caplog.at_level("WARNING", logger="deephys.ml.experiment"):
        exp.classify("condition", level="culture", features=["bursts"], grouping=("div", [7, 14, 21]),
                     cv=5, seed=0)
    assert "can hardly split" in caplog.text
    labels = exp.cluster_units("kmeans", input="raw", n_clusters=2, query="div == 7", seed=0)
    assert labels.notna().sum() == (exp.units["div"] == 7).sum() and labels.isna().any()


def _axon_features(root, well_id, n_units, classes, snr=20.0):
    """axon_features stage output of a well: one row per network unit, features where matched."""
    from deephys.axon.footprint import FOOTPRINT_COLUMNS, QC_COLUMNS, SCAN_SOMA_COLUMNS

    folder = root / "wells" / well_id
    (folder / "axon_features").mkdir()
    rows = []
    for u, cls in zip(range(n_units), classes):
        row = {"network_unit": u, "match_class": cls, "scan_unit": 100 + u if cls == "template" else None,
               "score": 0.9 if cls == "template" else np.nan}
        for c in FOOTPRINT_COLUMNS + SCAN_SOMA_COLUMNS + QC_COLUMNS:
            row[c] = (float(u + 1) if c != "ScanSomaSNR" else snr) if cls == "template" else np.nan
        row["ScanBelowBudgetShare"] = 0.0 if cls == "template" else np.nan
        rows.append(row)
    pd.DataFrame(rows).to_parquet(folder / "axon_features" / "unit_features.parquet", index=False)
    m = json.loads((folder / "manifest.json").read_text())
    m["stages"]["axon_features"] = {"status": "done", "outputs": {
        "unit_features": "axon_features/unit_features.parquet"}}
    (folder / "manifest.json").write_text(json.dumps(m))


def test_axon_features_and_selection(tmp_path, caplog):
    _well(tmp_path, "w1", "A", "2025-10-01", ["ctrl", "drug"], n_units=12, seed=1)
    _well(tmp_path, "w2", "B", "2025-10-01", ["ctrl"], n_units=12, seed=2)
    _well(tmp_path, "w3", "C", "2025-10-01", ["ctrl"], n_units=12, seed=3)  # no axon scan
    _axon_features(tmp_path, "w1", 12, ["template"] * 10 + ["off_fixed", "unmatched"])
    _axon_features(tmp_path, "w2", 12, ["template"] * 4 + ["off_fixed"] * 8)

    exp = Experiment.from_project(tmp_path)
    assert len(exp.units) == 12 * 4
    assert "axon_footprint" in exp.feature_groups
    u = exp.units.set_index(["recording_id", "unit_id"])
    assert u.loc[("w1/s01w00", 3), "AxonReach"] == 4.0  # same features in every segment
    assert u.loc[("w1/s00w00", 3), "axon_match_class"] == "template"
    assert u.loc[("w3/s00w00", 3), ["AxonReach", "axon_match_class"]].isna().all()
    # without a selection the axon columns are no default features (mostly NaN)
    assert not {"AxonReach", "ScanSomaSNR", "axon_match_score"} & set(exp.feature_columns("unit"))
    assert exp.resolve_features(["axon_footprint"], "unit", exp.units)[0] == "AxonSignalElectrodes"

    with caplog.at_level("WARNING"):
        sel = Experiment.from_project(tmp_path, axon="with_axon")
    assert "fewer than 10 units" in caplog.text
    assert set(sel.recordings["well_id"]) == {"w1"}  # w2: 4 units, w3: none
    assert len(sel.units) == 20 and (sel.units["axon_match_class"] == "template").all()
    assert "AxonReach" in sel.feature_columns("unit") and "ScanSomaSNR" not in sel.feature_columns("unit")
    counts = sel.axon_counts.set_index("recording_id")
    assert counts.loc["w1/s00w00", "n_selected"] == 10 and counts.loc["w3/s00w00", "n_selected"] == 0
    t = sel.recording_table(unit_summary=["median"])
    assert "FiringRate_median@axon" in t.columns and "AxonReach_median@axon" in t.columns
    assert "PeakFR" in t.columns  # network features of all units
    X, _, _ = sel.matrix("recording", features=["axon_footprint"], unit_summary=["median"])
    assert "AxonReach_median@axon" in X.columns

    low = Experiment.from_project(tmp_path, axon="with_axon", min_soma_snr=50.0, min_units=1)
    assert low.units.empty
    by_class = exp.select_axon(["off_fixed"], min_units=1)
    assert set(by_class.units["axon_match_class"]) == {"off_fixed"}
    with pytest.raises(ValueError, match="spike-level"):
        exp.select_axon("confirmed")
    with pytest.raises(ValueError, match="already selected"):
        sel.select_axon("with_axon")


def test_tracks_add_track_id(project):
    folder = project / "tracks" / "A_well000"
    folder.mkdir(parents=True)
    pd.DataFrame({"well_id": ["w1", "w1", "w3"], "unit_id": [0, 1, 0],
                  "track_id": ["A_well000:0", "A_well000:1", "A_well000:0"],
                  "n_sessions": [2, 1, 2]}).to_parquet(folder / "tracks.parquet")
    (folder / "track.json").write_text(json.dumps({"status": "done",
                                                   "outputs": {"tracks": "tracks.parquet"}}))
    exp = Experiment.from_project(project, tracks=True)
    u = exp.units
    w1 = u[(u.well_id == "w1") & (u.unit_id == 0)]
    assert (w1.track_id == "A_well000:0").all() and (w1.track_n_sessions == 2).all()
    assert u.loc[u.well_id == "w2", "track_id"].isna().all()
    assert "track_n_sessions" not in exp.feature_columns("unit")
    assert "track_id" not in Experiment.from_project(project).units


def test_tracks_without_results(project, caplog):
    exp = Experiment.from_project(project, tracks=True)
    assert exp.units.track_id.isna().all() and "No track results" in caplog.text
