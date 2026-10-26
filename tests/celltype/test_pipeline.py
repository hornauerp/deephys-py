"""End to end: synthetic cultures with two cell types and a dose series."""

import numpy as np
import pandas as pd
import pytest

from deephys.celltype.features import FeatureParams
from deephys.celltype.pipeline import CellTypeInputs, CellTypeParams, run_celltype

DOSES = [0.0, 0.25, 0.5, 1.0, 2.0]
DURATION = 600.0


def _make_inputs(seed=0, n_cultures=4, n_per=120, frac_inh=0.25):
    rng = np.random.default_rng(seed)
    fs = 10000.0
    t_wf = np.arange(-20, 40) / fs
    lags = np.arange(-200, 201) * 0.0005
    rows, rates, wfs, acgs, trains, rec_trains = [], [], [], [], [], {}
    for c in range(n_cultures):
        for u in range(n_per):
            inh = u < int(frac_inh * n_per)
            key = f"w{c}:{u}"
            width = 0.00015 if inh else 0.0004
            wf = -np.exp(-0.5 * (t_wf / width) ** 2) + 0.3 * np.exp(-0.5 * ((t_wf - 3 * width) / (2 * width)) ** 2)
            wfs.append(wf + rng.normal(0, 0.02, wf.size))
            tau = 0.004 if inh else 0.02
            acg = 1 - np.exp(-np.abs(lags) / tau) * 0.9
            acg[np.abs(lags) < 0.001] = 0
            acgs.append(acg + rng.normal(0, 0.02, acg.size))
            base = rng.uniform(1, 4) if inh else rng.uniform(0.5, 2)
            rows.append({"unit_key": key, "culture": f"C{c}", "norm_group": f"C{c}", "well_id": f"w{c}",
                         "unit_id": u, "n_spikes": int(base * DURATION), "truth": 2 if inh else 1})
            for d_i, d in enumerate(DOSES):
                gain = (1 + 0.8 * d) if inh else 1.0
                n = rng.poisson(base * gain * DURATION)
                t = np.sort(rng.uniform(0, DURATION, n))
                rec = f"w{c}/s{d_i:02d}w00"
                rec_trains[(key, rec)] = t
                if d_i == 0:
                    trains.append(t)
                rates.append({"unit_key": key, "culture": f"C{c}", "recording_id": rec, "dose": d,
                              "firing_rate": n / DURATION, "duration_s": DURATION})
    units = pd.DataFrame(rows).set_index("unit_key")

    def counts(unit_key, recording_id, bin_size_s):
        t = rec_trains[(unit_key, recording_id)]
        edges = np.arange(int(DURATION / bin_size_s) + 1) * bin_size_s
        return np.histogram(t, edges)[0].astype(float)

    return CellTypeInputs(units=units.drop(columns="truth"), rates=pd.DataFrame(rates),
                          waveforms=np.array(wfs), waveform_sr=np.full(len(wfs), fs),
                          acgs=np.array(acgs), acg_bin_size=0.0005, acg_lag=0.1,
                          spike_trains=trains, counts=counts), units["truth"]


@pytest.fixture(scope="module")
def result():
    inputs, truth = _make_inputs()
    params = CellTypeParams(features=FeatureParams(acg_smoothing=0.0, normalization_var="culture"),
                            n_neighbors=15, restarts=5)
    return run_celltype(inputs, params), truth


def test_recovers_inhibitory_units(result):
    res, truth = result
    u = res.units
    labelled = u["label"].notna()
    assert labelled.mean() > 0.95
    acc = (u.loc[labelled, "label"] == truth[labelled]).mean()
    assert acc > 0.9
    # responders are mostly true inhibitory units
    assert truth[u["responsive"]].eq(2).mean() > 0.8
    assert (u["seed"] == "inhibitory_seed").sum() > 0 and (u["seed"] == "excitatory_seed").sum() > 0


def test_responders_outside_candidate_cultures_never_seed():
    # In cultures C2/C3 every unit increases with the dose (as excitatory neurons do when the
    # drug silences interneurons); they must not become inhibitory seeds.
    inputs, truth = _make_inputs(seed=1)
    r = inputs.rates.copy()
    late = r["culture"].isin(["C2", "C3"])
    r.loc[late, "firing_rate"] = r.loc[late, "firing_rate"] * (1 + r.loc[late, "dose"])
    inputs.rates = r
    params = CellTypeParams(features=FeatureParams(acg_smoothing=0.0), n_neighbors=15, restarts=5)
    res = run_celltype(inputs, params, candidate_cultures=["C0", "C1"])
    seeds = res.units[res.units["seed"] == "inhibitory_seed"]
    assert len(seeds) > 0 and seeds["culture"].isin(["C0", "C1"]).all()
    assert not res.units.loc[res.units["culture"].isin(["C2", "C3"]), "candidate"].any()


def test_composition_close_to_truth(result):
    res, truth = result
    est = res.units.groupby("culture")["label_composition"].apply(lambda s: (s == 2).mean())
    true = truth.groupby(res.units["culture"]).apply(lambda s: (s == 2).mean())
    assert np.abs(est - true).max() < 0.1


def test_unit_selection_bombcell_good_and_kilosort_good(tmp_path, caplog):
    from deephys.celltype.pipeline import _unit_types

    pd.DataFrame({"unit_id": [0, 1, 2, 3], "bc_unit_type": [1, 2, 1, ""],
                  "ks_label": ["good", "good", "mua", "good"], "accepted": [True] * 4}).to_csv(
        tmp_path / "unit_types.tsv", sep="\t", index=False)
    stages = {"curate": {"outputs": {"unit_types_file": "unit_types.tsv"}}}
    sel = _unit_types(tmp_path, stages, "w", (1,), True)
    assert [u for u, v in sel.items() if v[0]] == [0]
    assert sel[1][1:] == (2, "good") and sel[3][1] is None
    assert _unit_types(tmp_path, stages, "w", None, False) is None
    loose = _unit_types(tmp_path, stages, "w", (1, 2), False)
    assert [u for u, v in loose.items() if v[0]] == [0, 1, 2]
    # Without Kilosort labels only the Bombcell criterion applies
    pd.DataFrame({"unit_id": [0, 1], "bc_unit_type": [1, 2], "ks_label": ["", ""],
                  "accepted": [True, True]}).to_csv(tmp_path / "unit_types.tsv", sep="\t", index=False)
    assert [u for u, v in _unit_types(tmp_path, stages, "w", (1,), True).items() if v[0]] == [0]
