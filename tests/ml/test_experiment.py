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
