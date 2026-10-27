"""E / I stratified features: MATLAB reference (``data/make_stratified_reference.m``) and a project."""

import json
import logging
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from scipy.io import loadmat

from deephys.celltype.stratified import (CELLTYPE_GROUPS, celltype_activity, celltype_balance,
                                         celltype_column_names, celltype_correlation,
                                         celltype_graph_features, celltype_recording_features,
                                         is_celltype_column)
from deephys.ei.metrics import BurstEIParams
from deephys.ml.experiment import Experiment

sys.path.insert(0, str(Path(__file__).parents[1] / "ei"))
from synthetic_ei import bursting_recording  # noqa: E402

REF = loadmat(Path(__file__).parent / "data" / "stratified_reference.mat", simplify_cells=True)
CASES = list(REF["names"])
LABELS = {"mixed": [1, 1, 2, 1, 1, 2, 1, np.nan, 2, 1, 1, 2, 1, 2, 1, np.nan],
          "few_inh": [1, 1, 2, 1, 1, 1, 1, np.nan, 2, 1, 1, 1, 1, 1, 1, np.nan],
          "no_inh": [1, 1, 1, 1, 1, 1, 1, np.nan, 1, 1, 1, 1, 1, 1, 1, np.nan]}
RT = dict(rtol=1e-9, atol=1e-12)
STOCHASTIC = ("Modularity", "SmallWorldness")


def _names(a):
    return [str(x) for x in np.atleast_1d(a)]


@pytest.mark.parametrize("case", CASES)
def test_graph_matches_matlab(case):
    ref = REF[case]
    conn = {"CCG": {"bd": REF["bd"]}, "STTC": {"bu": REF["bu"]}}
    net, unit = celltype_graph_features(conn, LABELS[case], small_worldness_iterations=10, seed=0)
    names = _names(ref["graph_names"])
    assert list(net.columns) == names
    exact = [i for i, n in enumerate(names) if not n.startswith(STOCHASTIC)]
    np.testing.assert_allclose(net.iloc[0].to_numpy()[exact], np.atleast_1d(ref["graph_values"])[exact],
                               **RT)
    # modularity: best of 20 Louvain runs, random; equal up to the spread between runs
    mod = [i for i, n in enumerate(names) if n.startswith("Modularity")]
    np.testing.assert_allclose(net.iloc[0].to_numpy()[mod], np.atleast_1d(ref["graph_values"])[mod],
                               atol=0.02)
    # small-worldness is random; it is missing exactly where MATLAB leaves it out
    sw = [i for i, n in enumerate(names) if n.startswith("SmallWorldness")]
    np.testing.assert_array_equal(np.isnan(net.iloc[0].to_numpy()[sw]),
                                  np.isnan(np.atleast_1d(ref["graph_values"])[sw]))
    assert list(unit.columns) == _names(ref["graph_unit_names"])
    np.testing.assert_allclose(unit.to_numpy(), ref["graph_unit"], **RT)


@pytest.mark.parametrize("case", CASES)
def test_correlation_matches_matlab(case):
    ref = REF[case]
    net, unit = celltype_correlation(REF["wu"], LABELS[case])
    assert list(net) == _names(ref["corr_names"])
    np.testing.assert_allclose(list(net.values()), np.atleast_1d(ref["corr_values"]), **RT)
    np.testing.assert_allclose(unit.to_numpy(), ref["corr_unit"], **RT)


@pytest.mark.parametrize("case", CASES)
def test_balance_and_activity_match_matlab(case):
    ref = REF[case]
    bal = celltype_balance(REF["fr"], LABELS[case])
    expected = np.atleast_1d(ref["balance"])
    if case == "no_inh":
        # MATLAB divides by eps when no I unit exists (max(NaN, eps)); here the ratio is missing
        assert np.isnan(bal["FiringRateRatio_EI"]) and expected[3] > 1e12
        expected = expected[:3]
        got = list(bal.values())[:3]
    else:
        got = list(bal.values())
    np.testing.assert_allclose(got, expected, **RT)
    table = pd.DataFrame({"CV2InterSpikeInterval": REF["cv2"], "FanoFactor": REF["fano"],
                          "RevisedLocalVariation": REF["lvr"]})
    act = celltype_activity(table, LABELS[case])
    assert list(act) == ["MeanCV2_E", "MeanCV2_I", "MeanFanoFactor_E", "MeanFanoFactor_I",
                         "MeanLvR_E", "MeanLvR_I", "MeanISIBimodality_E", "MeanISIBimodality_I"]
    np.testing.assert_allclose(list(act.values()), np.atleast_1d(ref["activity"]), **RT)


def test_degenerate_inputs():
    lab = np.full(6, np.nan)
    net, unit = celltype_graph_features({"CCG": {"bd": np.zeros((6, 6))}}, lab)
    assert net.isna().all(axis=None) and unit.isna().all(axis=None)
    assert "CrossTypeDensity_CCG_EI" in net and "CrossTypeDensity_CCG_IE" in net
    with pytest.raises(ValueError):
        celltype_correlation(np.zeros((5, 5)), lab)
    assert celltype_balance(None, [1, 2, 2])["ExcitatoryFraction"] == pytest.approx(1 / 3)
    assert celltype_balance(None, lab)["ExcitatoryFraction"] == 0.0
    # labels other than 1 / 2 are unclassified
    assert celltype_balance([1, 2, 3], [1, 2, 7])["ExcitatoryFraction"] == 0.5


def test_column_helpers():
    for g in CELLTYPE_GROUPS:
        net, unit = celltype_column_names(g)
        assert net or unit
        assert all(is_celltype_column(c) for c in net + unit)
    assert not is_celltype_column("Density_CCG")
    assert not is_celltype_column("FiringRate")
    with pytest.raises(ValueError):
        celltype_column_names("nope")


# ---- a project --------------------------------------------------------------------------------
FS = 20000.0


@pytest.fixture(scope="module")
def project(tmp_path_factory):
    root = tmp_path_factory.mktemp("proj")
    recs, labels = [], {}
    for i, (rid, seed) in enumerate((("w/s00w00", 0), ("w/s01w00", 1))):
        rec, labels, _ = bursting_recording(rid, seed=seed, duration=120.0, n_e=18, n_i=6)
        recs.append(rec)
    n = 24
    rng = np.random.default_rng(5)
    folder = root / "wells" / "w"
    (folder / "features").mkdir(parents=True)
    (folder / "manifest.json").write_text(json.dumps(
        {"stages": {"split": {"outputs": {}}, "sort": {"outputs": {}}}}), encoding="utf-8")
    unit_rows, rec_rows = [], []
    for k, rec in enumerate(recs):
        ids = np.arange(n) if k == 0 else rng.permutation(n)  # other order in the arrays file
        bd = (rng.random((n, n)) < 0.2).astype(float)
        np.fill_diagonal(bd, 0)
        bu = np.triu(rng.random((n, n)) < 0.3, 1)
        bu = (bu | bu.T).astype(float)
        wu = rng.random((n, n))
        wu = (wu + wu.T) / 2
        np.fill_diagonal(wu, 0)
        np.savez(folder / "features" / f"arrays_{k:02d}_00.npz", unit_ids=ids, ccg_bd=bd,
                 sttc_bu=bu, sttc_wu=wu)
        for u in range(n):
            t = rec.spike_trains[f"w:{u}"]
            unit_rows.append({"recording_id": rec.recording_id, "well_id": "w", "segment_index": k,
                              "window_index": 0, "unit_id": u,
                              "FiringRate": len(t) / 120.0, "FanoFactor": 1.0 + u / 10,
                              "CV2InterSpikeInterval": 0.5 + u / 100})
        rec_rows.append({"recording_id": rec.recording_id, "well_id": "w", "segment_index": k,
                         "window_index": 0, "duration_s": 120.0, "DIV": 14 + 7 * k,
                         "Density_CCG": 0.1})
    exp = Experiment(pd.DataFrame(unit_rows), pd.DataFrame(rec_rows), ["DIV"],
                     {"graph": {"unit": [], "network": ["Density_CCG"]}}, root)

    class Sorting:
        def __init__(self, shift):
            self.shift = shift

        def get_unit_spike_train(self, uid):
            return np.round(recs[self.shift].spike_trains[f"w:{int(uid)}"] * FS).astype(np.int64)

        def get_sampling_frequency(self):
            return FS

    pieces = [SimpleNamespace(segment_index=k, window_index=0, sorting=Sorting(k)) for k in (0, 1)]
    return root, exp, pieces, labels


@pytest.fixture
def patched(project, monkeypatch):
    from deephys.acquisition import sort, split

    root, exp, pieces, labels = project
    monkeypatch.setattr(split, "load_pieces", lambda f, o: pieces)
    monkeypatch.setattr(sort, "load_sorting", lambda f, o: pieces[0].sorting)
    celltype = pd.DataFrame({"label": pd.Series(labels), "other": 1.0})
    return root, exp, celltype


KW = dict(burst_ei=BurstEIParams(n_null=30), small_worldness_iterations=5)


def test_recording_features(patched):
    root, exp, celltype = patched
    net, unit = celltype_recording_features(root, celltype, experiment=exp, seed=2, **KW)
    assert list(net["recording_id"]) == ["w/s00w00", "w/s01w00"]
    assert list(unit.groupby("recording_id").size()) == [24, 24]
    lab = celltype["label"].to_numpy()
    assert net["ExcitatoryFraction"].tolist() == pytest.approx([18 / 24, 18 / 24])
    fr = exp.units.query("recording_id == 'w/s00w00'")["FiringRate"].to_numpy()
    assert net.loc[0, "MeanFiringRate_I"] == pytest.approx(fr[lab == 2].mean())
    assert net.loc[0, "MeanFanoFactor_E"] == pytest.approx((1 + np.arange(18) / 10).mean())
    assert np.isnan(net.loc[0, "MeanLvR_E"])  # column absent
    # correlation / graph follow the stored matrices, aligned to the unit order of the table
    with np.load(root / "wells" / "w" / "features" / "arrays_01_00.npz") as z:
        order = np.argsort(z["unit_ids"])
        wu = z["sttc_wu"][np.ix_(order, order)]
    expected, _ = celltype_correlation(wu, lab)
    assert net.loc[1, "MeanSTTC_EI"] == pytest.approx(expected["MeanSTTC_EI"])
    assert net["Density_CCG_EE"].notna().all() and net["Modularity_STTC_II"].notna().all()
    assert "BurstEI_IEContrastIn_Excess" in net and "BurstUnitLatency_IminusE_Excess" in net
    assert net["BurstEI_IEContrastIn"].notna().all()
    assert {"WithinTypeConnections_CCG", "BurstUnitLatency", "MeanSTTC_WithinType"} <= set(unit)
    # unit columns of the I units' cross-type connections add up to the E-I links in both directions
    u0 = unit[unit["recording_id"] == "w/s00w00"]
    assert u0.loc[lab == 2, "CrossTypeConnections_CCG"].sum() \
        == u0.loc[lab == 1, "CrossTypeConnections_CCG"].sum()
    # reproducible, and recording-wise seeds do not depend on which other recordings run
    again, _ = celltype_recording_features(root, celltype, experiment=exp, seed=2,
                                           recordings=["w/s01w00"], **KW)
    pd.testing.assert_series_equal(net.iloc[1].drop("recording_id"),
                                   again.iloc[0].drop("recording_id"), check_names=False)


def test_missing_connectivity_degrades(patched, caplog):
    root, exp, celltype = patched
    for p in (root / "wells" / "w" / "features").glob("arrays_00_00.npz"):
        p.rename(p.with_suffix(".bak"))
    try:
        with caplog.at_level(logging.WARNING):
            net, unit = celltype_recording_features(
                root, celltype, experiment=exp, groups=("graph", "balance", "correlation"),
                recordings=["w/s00w00"])
    finally:
        for p in (root / "wells" / "w" / "features").glob("*.bak"):
            p.rename(p.with_suffix(".npz"))
    assert sum("no connectivity arrays" in r.message for r in caplog.records) == 1
    assert net.loc[0, "ExcitatoryFraction"] == pytest.approx(0.75)
    for c in ("Density_CCG_EE", "CrossTypeDensity_STTC", "MeanSTTC_EE", "STTCSynchronyIndex"):
        assert np.isnan(net.loc[0, c])
    assert unit["WithinTypeConnections_CCG"].isna().all() and unit["MeanSTTC_WithinType"].isna().all()
    assert "BurstEI_IEContrastIn" not in net  # burst group not requested


def test_unknown_group(patched):
    root, exp, celltype = patched
    with pytest.raises(ValueError):
        celltype_recording_features(root, celltype, experiment=exp, groups=("nonsense",))


def test_experiment_add_celltype_features(patched):
    root, exp, celltype = patched
    out = exp.add_celltype_features(celltype, seed=2, **KW)
    assert out is not exp and "ExcitatoryFraction" not in exp.recordings
    for g in CELLTYPE_GROUPS:
        assert f"celltype_{g}" in out.feature_groups
    assert out.feature_groups["graph"] == exp.feature_groups["graph"]
    assert "ExcitatoryFraction" in out.feature_groups["celltype_balance"]["network"]
    assert "MeanSTTC_WithinType" in out.feature_groups["celltype_correlation"]["unit"]
    assert "BurstUnitLatency" in out.feature_groups["celltype_burst"]["unit"]
    assert len(out.units) == len(exp.units) and len(out.recordings) == 2
    X, _, _ = out.matrix(features=["celltype_balance"])
    assert list(X.columns) == out.feature_groups["celltype_balance"]["network"]
    Xu, _, _ = out.matrix(level="unit", features=["celltype_correlation"])
    assert list(Xu.columns) == ["MeanSTTC_WithinType", "MeanSTTC_CrossType"]
    # a second labelling replaces the first
    swapped = pd.DataFrame({"label": celltype["label"].map({1.0: 2.0, 2.0: 1.0})})
    out2 = out.add_celltype_features(swapped, groups=("balance",))
    assert out2.recordings["ExcitatoryFraction"].tolist() == pytest.approx([0.25, 0.25])
    assert "MeanSTTC_EE" not in out2.recordings and "celltype_graph" not in out2.feature_groups
    assert [c for c in out2.recordings if is_celltype_column(c)] == out2.feature_groups[
        "celltype_balance"]["network"]
    with pytest.raises(ValueError):
        Experiment(exp.units, exp.recordings).add_celltype_features(celltype)


def test_burst_detection_uses_the_wells_burst_parameters(tmp_path):
    import json

    import pandas as pd

    from deephys.celltype.stratified import _well_detect_options

    folder = tmp_path / "wells" / "w1"
    folder.mkdir(parents=True)
    run = {"features": {"families": ["bursts"], "params": {"bursts": {"min_z": 9.0, "tonic_method": "legacy"}}}}
    (folder / "manifest.json").write_text(json.dumps({"well_id": "w1", "config": {"run": run}}))
    ut = pd.DataFrame({"FiringRate": [1.0, 2.0], "CVInterSpikeInterval": [0.5, 1.5]})
    opts = _well_detect_options(tmp_path, "w1", ut, {})
    assert opts.min_z == 9.0 and opts.tonic_method == "legacy"
    assert list(opts.firing_rates) == [1.0, 2.0] and list(opts.cv_isi) == [0.5, 1.5]
    (tmp_path / "wells" / "w2").mkdir()
    (tmp_path / "wells" / "w2" / "manifest.json").write_text(json.dumps({"well_id": "w2", "config": {}}))
    default = _well_detect_options(tmp_path, "w2", ut, {})
    assert default.min_z == 3.0 and default.tonic_method == "gini"


def test_spatial_group_uses_unit_positions(patched, caplog):
    root, exp, celltype = patched
    with caplog.at_level("WARNING", logger="deephys.celltype.stratified"):
        none = exp.add_celltype_features(celltype, groups=("spatial",))
    assert "no unit positions" in caplog.text and none.recordings["SpatialMixingIndex"].isna().all()
    rng = np.random.default_rng(3)
    units = exp.units.copy()
    pos = pd.DataFrame({"unit_id": range(24), "x_um": rng.uniform(0, 2000, 24),
                        "y_um": rng.uniform(0, 1000, 24)})
    units = units.merge(pos, on="unit_id")
    placed = Experiment(units, exp.recordings, exp.metadata_columns, exp.feature_groups, root)
    assert "x_um" not in placed.feature_columns("unit")  # positions are not features
    out = placed.add_celltype_features(celltype, groups=("spatial",))
    net, unit = celltype_column_names("spatial")
    assert out.feature_groups["celltype_spatial"]["network"] == net
    r = out.recordings.iloc[0]
    assert 0 <= r["SpatialMixingIndex"] and np.isfinite(r["SpatialEIVariability"])
    assert np.isfinite(out.units["FractionExcNN"]).all()
