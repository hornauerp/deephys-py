"""Cell types from metadata labels: pure cultures train, mixed cultures are labelled."""

import numpy as np
import pandas as pd
import pytest

from deephys.celltype.features import FeatureParams
from deephys.celltype.pipeline import (CellTypeInputs, CellTypeParams, label_confounds, map_labels,
                                       run_celltype)

DOSES = [0.0, 0.5, 1.0, 2.0]
DURATION = 600.0
# culture -> share of inhibitory units: four mixed cultures, two pure E and two pure I
FRACS = {"C0": 0.25, "C1": 0.25, "C2": 0.25, "C3": 0.25, "PE0": 0.0, "PE1": 0.0, "PI0": 1.0, "PI1": 1.0}
PARAMS = CellTypeParams(features=FeatureParams(acg_smoothing=0.0), n_neighbors=15, restarts=5)


def _make_inputs(seed=0, n_per=80, fracs=FRACS, doses=True, norm="none"):
    rng = np.random.default_rng(seed)
    fs = 10000.0
    t_wf = np.arange(-20, 40) / fs
    lags = np.arange(-200, 201) * 0.0005
    rows, rates, wfs, acgs, trains, rec_trains = [], [], [], [], [], {}
    for c, frac in fracs.items():
        for u in range(n_per):
            inh = u < int(round(frac * n_per))
            key = f"{c}:{u}"
            width = 0.00015 if inh else 0.0004
            wf = -np.exp(-0.5 * (t_wf / width) ** 2) + 0.3 * np.exp(-0.5 * ((t_wf - 3 * width) / (2 * width)) ** 2)
            wfs.append(wf + rng.normal(0, 0.02, wf.size))
            tau = 0.004 if inh else 0.02
            acg = 1 - np.exp(-np.abs(lags) / tau) * 0.9
            acg[np.abs(lags) < 0.001] = 0
            acgs.append(acg + rng.normal(0, 0.02, acg.size))
            base = rng.uniform(1, 4) if inh else rng.uniform(0.5, 2)
            rows.append({"unit_key": key, "culture": c, "norm_group": c if norm == "culture" else None,
                         "well_id": c, "unit_id": u, "n_spikes": int(base * DURATION),
                         "truth": 2 if inh else 1, "pure": c.startswith("P")})
            for d_i, d in enumerate(DOSES if doses else [0.0]):
                gain = (1 + 0.8 * d) if inh else 1.0
                n = rng.poisson(base * gain * DURATION)
                t = np.sort(rng.uniform(0, DURATION, n))
                rec = f"{c}/s{d_i:02d}w00"
                rec_trains[(key, rec)] = t
                if d_i == 0:
                    trains.append(t)
                if doses:
                    rates.append({"unit_key": key, "culture": c, "recording_id": rec, "dose": d,
                                  "firing_rate": n / DURATION, "duration_s": DURATION})
    units = pd.DataFrame(rows).set_index("unit_key")
    labels = units["truth"].where(units["pure"]).astype(float)

    def counts(unit_key, recording_id, bin_size_s):
        t = rec_trains[(unit_key, recording_id)]
        edges = np.arange(int(DURATION / bin_size_s) + 1) * bin_size_s
        return np.histogram(t, edges)[0].astype(float)

    inputs = CellTypeInputs(units=units.drop(columns=["truth", "pure"]),
                            rates=pd.DataFrame(rates, columns=["unit_key", "culture", "recording_id", "dose",
                                                               "firing_rate", "duration_s"]),
                            waveforms=np.array(wfs), waveform_sr=np.full(len(wfs), fs), acgs=np.array(acgs),
                            acg_bin_size=0.0005, acg_lag=0.1, spike_trains=trains, counts=counts, labels=labels)
    return inputs, units["truth"], units["pure"]


@pytest.fixture(scope="module")
def metadata_result():
    inputs, truth, pure = _make_inputs(doses=False)
    return run_celltype(inputs, PARAMS), truth, pure


def test_metadata_labels_label_the_mixed_cultures(metadata_result):
    res, truth, pure = metadata_result
    u = res.units
    assert res.source == "metadata" and res.seeds is None
    assert not u["responsive"].any()
    mixed = ~pure
    labelled = u["label"].notna() & mixed
    assert labelled[mixed].mean() > 0.95
    assert (u.loc[labelled, "label"] == truth[labelled]).mean() > 0.9
    # labelled units are the training units and keep their label
    assert set(u.loc[pure, "seed"]) == {"excitatory_label", "inhibitory_label"}
    assert (u.loc[pure, "label"] == truth[pure]).all()
    np.testing.assert_array_equal(u.loc[pure, "known_label"], truth[pure])
    assert u.loc[mixed, "known_label"].isna().all()


def test_leave_one_culture_out_check(metadata_result):
    res, *_ = metadata_result
    check = res.label_check.set_index("culture")
    assert list(check.index) == ["PE0", "PE1", "PI0", "PI1"]
    assert list(check["label"]) == ["excitatory", "excitatory", "inhibitory", "inhibitory"]
    assert (check["n_units"] == 80).all() and (check["n_reached"] > 70).all()
    assert (check["agreement"] > 0.9).all()


def test_composition_from_labelled_units(metadata_result):
    res, truth, pure = metadata_result
    u = res.units[~pure]
    est = u.groupby("culture")["label_composition"].apply(lambda s: (s == 2).mean())
    true = truth[~pure].groupby(u["culture"]).apply(lambda s: (s == 2).mean())
    assert np.abs(est - true).max() < 0.12
    assert res.composition.training == "labelled"


def test_both_sources_combine_seeds_and_labels():
    inputs, truth, pure = _make_inputs(seed=2, doses=True)
    res = run_celltype(inputs, PARAMS)
    assert res.source == "both" and res.seeds is not None
    roles = set(res.units["seed"])
    assert {"excitatory_label", "inhibitory_label"} <= roles
    assert roles & {"excitatory_seed", "inhibitory_seed"}
    # a labelled unit never carries a response-seed role
    assert not res.units.loc[pure, "seed"].isin(["excitatory_seed", "inhibitory_seed"]).any()
    labelled = res.units["label"].notna() & ~pure
    assert (res.units.loc[labelled, "label"] == truth[labelled]).mean() > 0.9
    # the response path alone still runs on the same inputs
    only = run_celltype(inputs, PARAMS, source="response")
    assert only.source == "response" and only.label_check is None
    assert not only.units["seed"].isin(["excitatory_label", "inhibitory_label"]).any()


def test_source_and_label_checks():
    inputs, truth, pure = _make_inputs(seed=3, doses=False, n_per=30)
    with pytest.raises(ValueError, match="No doses"):
        run_celltype(inputs, PARAMS, source="response")
    with pytest.raises(ValueError, match="source must be"):
        run_celltype(inputs, PARAMS, source="labels")
    only_e = inputs.labels.where(inputs.labels == 1)
    with pytest.raises(ValueError, match="inhibitory units"):
        run_celltype(inputs, PARAMS, labels=only_e)
    one_i = inputs.labels.where(~inputs.units["culture"].eq("PI1"))
    with pytest.raises(ValueError, match="1 culture"):
        run_celltype(inputs, PARAMS, labels=one_i)
    with pytest.raises(ValueError, match="at least 100"):  # 60 labelled units per class
        run_celltype(inputs, PARAMS.model_copy(update={"min_label_units": 100}))
    bad = inputs.labels.replace(2.0, 3.0)
    with pytest.raises(ValueError, match="must be 1"):
        run_celltype(inputs, PARAMS, labels=bad)
    no_labels = CellTypeInputs(**{**inputs.__dict__, "labels": None})
    with pytest.raises(ValueError, match="No doses"):
        run_celltype(no_labels, PARAMS)
    with pytest.raises(ValueError, match="No labelled units"):
        run_celltype(no_labels, PARAMS, source="metadata")


def test_per_culture_normalisation_of_pure_cultures_is_refused():
    inputs, *_ = _make_inputs(seed=4, doses=False, n_per=30, norm="culture")
    with pytest.raises(ValueError, match="norm_column=None"):
        run_celltype(inputs, PARAMS)


def test_labels_as_array_in_row_order(metadata_result):
    inputs, truth, pure = _make_inputs(doses=False)
    res = run_celltype(CellTypeInputs(**{**inputs.__dict__, "labels": None}), PARAMS,
                       labels=inputs.labels.to_numpy())
    pd.testing.assert_series_equal(res.units["label"], metadata_result[0].units["label"])


def test_map_labels():
    out = map_labels(["E", " inhibitory ", "I", "x", None, 2, 1.0])
    np.testing.assert_array_equal(out, [1, 2, 2, np.nan, np.nan, 2, 1])
    out = map_labels(["pure E", "pure I", "mixed", None], {"pure E": "E", "pure I": "inhibitory"})
    np.testing.assert_array_equal(out, [1, 2, np.nan, np.nan])
    with pytest.raises(ValueError, match="must map to E or I"):
        map_labels(["a"], {"a": "glia"})


def test_label_confounds():
    cultures = pd.DataFrame({"DIV": [28, 28, 14, 14], "plate": ["p1", "p2", "p1", "p2"]},
                            index=["PE0", "PI0", "C0", "C1"])
    labelled = pd.Series({"PE0": True, "PI0": True, "C0": False, "C1": False})
    notes = label_confounds(cultures, labelled)
    assert len(notes) == 1 and "'DIV'" in notes[0]
    assert label_confounds(cultures, pd.Series({"PE0": True, "PI0": True, "C0": True, "C1": True})) == []


def test_label_confounds_between_the_labelled_classes():
    """Pure E on one plate, pure I on another, mixed cultures on both: the plate separates the
    labels although the labelled cultures share both plates with the others."""
    idx = ["E0", "E1", "I0", "I1", "M0", "M1"]
    cultures = pd.DataFrame({"plate": ["A", "A", "B", "B", "A", "B"],
                             "frac_e": [1.0, 1.0, 0.0, 0.0, 0.5, 0.5],
                             "session": ["s0", "s1", "s2", "s3", "s4", "s5"],
                             "div": [69] * 6}, index=idx)
    classes = pd.Series(["excitatory"] * 2 + ["inhibitory"] * 2 + [np.nan] * 2, index=idx, dtype=object)
    value = pd.Series(["100:0"] * 2 + ["0:100"] * 2 + ["50:50"] * 2, index=idx)
    notes = label_confounds(cultures, classes, value)
    assert len(notes) == 1 and "'plate'" in notes[0] and "excitatory- and inhibitory" in notes[0]
    # without the label column, frac_e is reported as well (it separates E from I too)
    assert {n.split("'")[1] for n in label_confounds(cultures, classes)} == {"plate", "frac_e"}


def test_external_propagation_uses_labelled_units(metadata_result):
    from deephys.celltype.external import classify_external_units

    res, truth, pure = metadata_result
    X = res.features.X[:40]
    out = classify_external_units(res, X, method="propagation")
    reached = ~np.isnan(out["labels"])
    assert reached.mean() > 0.9
    assert (out["labels"][reached] == truth.to_numpy()[:40][reached]).mean() > 0.9


def test_assemble_inputs_with_a_label_column(tmp_path):
    from synthetic_sorting import write_existing_sorting

    from deephys.celltype.pipeline import assemble_inputs
    from deephys.config.schema import resolve_config
    from deephys.pipeline.runner import LocalRunner
    from deephys.pipeline.workflow import plan_existing

    root = tmp_path / "input"
    for i in range(2):
        write_existing_sorting(root / "251020" / "chip1" / f"well00{i}" / "sorter_output", seed=i)
    meta = tmp_path / "meta.csv"
    meta.write_text("file,well,cell_type,DIV\nsorter_output,0,pure E,21\nsorter_output,1,mixed,21\n")
    config = resolve_config({"runner": {"mode": "inline", "gpus": [], "cpu_workers": 2},
                             "features": {"families": ["activity", "waveform", "acg"]}})
    out = tmp_path / "out"
    LocalRunner(config, out).run(plan_existing(root, config, meta))
    with pytest.raises(ValueError, match="Give a dose column"):
        assemble_inputs(out)
    with pytest.raises(KeyError, match="Label column"):
        assemble_inputs(out, label_column="genotype")
    inputs = assemble_inputs(out, label_column="cell_type", label_values={"pure E": "E", "pure I": "I"},
                             accepted_types=None, require_ks_good=False, norm_column=None)
    u = inputs.units
    assert len(u) > 0 and inputs.rates["dose"].isna().all()
    by_well = inputs.labels.groupby(u["well_id"]).agg(lambda s: tuple(sorted(set(s.fillna(0)))))
    assert by_well.to_dict() == {"251020_chip1_well000": (1.0,), "251020_chip1_well001": (0.0,)}
    # the baseline is each well's first piece
    assert (u["baseline_recording"].str.endswith("/s00w00")).all()
    # a per-unit table takes precedence over the column
    first = u.index[0]
    well, uid = first.rsplit(":", 1)
    table = pd.DataFrame({"well_id": [well], "unit_id": [int(uid)], "label": ["I"]})
    again = assemble_inputs(out, label_column="cell_type", label_values={"pure E": "E"}, unit_labels=table,
                            accepted_types=None, require_ks_good=False, norm_column=None)
    assert again.labels[first] == 2.0
    query = assemble_inputs(out, label_column="cell_type", label_values={"pure E": "E"},
                            baseline_query="segment_index == 1", accepted_types=None,
                            require_ks_good=False, norm_column=None)
    assert (query.units["baseline_recording"].str.endswith("/s01w00")).all()
