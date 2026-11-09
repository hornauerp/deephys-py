"""The comparison and benchmark helpers in validation/ (they run on real data only by hand)."""

import sys
import zlib
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "validation"))

from _common import check_out, compare_values, rel_diff, tier  # noqa: E402


def test_rel_diff_is_symmetric_and_zero_for_zeros():
    a, b = np.array([0.0, 1.0, -2.0]), np.array([0.0, 1.1, -2.0])
    assert np.allclose(rel_diff(a, b), rel_diff(b, a))
    assert rel_diff(a, b)[0] == 0 and rel_diff(a, b)[2] == 0
    assert rel_diff(a, b)[1] == pytest.approx(0.1 / 1.1)


def test_round_off_around_zero_is_not_a_difference():
    assert rel_diff(np.array([1e-17, 1e-3]), np.array([0.0, 0.0])).tolist() == [0.0, 1.0]


@pytest.mark.parametrize("max_rel, nan_mm, expected", [
    (0.0, 0, "exact"), (1e-8, 0, "close"), (1e-4, 0, "numeric"), (0.1, 0, "differs"),
    (0.0, 2, "nan_mismatch"), (np.nan, 0, "all_nan")])
def test_tiers(max_rel, nan_mm, expected):
    assert tier(max_rel, nan_mm) == expected


def test_compare_values_counts_nan_mismatches():
    r = compare_values([1.0, np.nan, 3.0], [1.0, 2.0, 3.0 + 3e-7])
    assert r["nan_mismatch"] == 1 and r["n_compared"] == 2 and r["tier"] == "nan_mismatch"
    r = compare_values([1.0, np.nan, 3.0], [1.0, np.nan, 3.0 + 3e-7])
    assert r["tier"] == "close" and r["n_rel_gt_1e-6"] == 0


def test_outputs_never_inside_inputs(tmp_path):
    check_out(tmp_path / "out", [tmp_path / "in"])
    with pytest.raises(ValueError, match="inside"):
        check_out(tmp_path / "in" / "out", [tmp_path / "in"])


def _dose_response_inputs(seed=0):
    """Two control and two validation cultures, 600 s per dose, Poisson counts."""
    rng = np.random.default_rng(seed)
    doses, dur = [0.0, 1.0, 10.0], 600.0
    rates, rate_of = [], {}
    for cult, grp in (("c0", "0"), ("c1", "0"), ("v0", "2"), ("v1", "2")):
        for u in range(40):
            uk = f"{cult}:{u}"
            base = rng.uniform(1.0, 4.0)
            kind = "stable"
            if grp == "2" and u < 6:
                kind = "dec"
            elif grp == "2" and u < 12:
                kind = "inc"
            for d in doses:
                change = {"stable": 1.0, "dec": 0.1, "inc": 4.0}[kind] if d > 0 else 1.0
                f = base * change
                rid = f"{cult}_d{d:g}"
                rate_of[(uk, rid)] = f
                rates.append({"unit_key": uk, "culture": cult, "recording_id": rid, "dose": d,
                              "firing_rate": f, "duration_s": dur, "construct": grp, "kind": kind})
    rates = pd.DataFrame(rates)

    def counts(uk, rid, bin_s):
        r = np.random.default_rng(zlib.crc32(f"{uk}|{rid}".encode()))
        return r.poisson(rate_of[(uk, rid)] * bin_s, int(dur / bin_s)).astype(float)
    return SimpleNamespace(rates=rates, counts=counts)


def test_validation_set_finds_the_planted_responders():
    from celltype_benchmark import _group, score, validation_set

    inp = _dose_response_inputs()
    group = _group(inp, "construct")
    val = validation_set(inp, group, control="0", validation="2")
    kind = inp.rates.drop_duplicates("unit_key").set_index("unit_key")["kind"]
    truth = val["truth"]
    assert set(truth[truth == 2].index) == set(kind[kind == "dec"].index)
    assert set(truth[truth == 1].index) == set(kind[kind == "inc"].index)
    assert (truth[val["group"] == "0"] == 0).all()

    units = pd.DataFrame({"label": np.where(kind == "dec", 2, 1),
                          "p_inhibitory": np.where(kind == "dec", 0.9, 0.2)}, index=kind.index)
    s = score(units, val)
    assert s["auc"] == 1.0 and s["balanced_accuracy"] == 1.0
    assert s["n_inhibitory_truth"] == 12 and s["n_excitatory_truth"] == 12


def test_validation_set_leaves_out_units_below_the_rate_floor():
    from celltype_benchmark import _group, validation_set

    inp = _dose_response_inputs()
    val = validation_set(inp, _group(inp, "construct"), control="0", validation="2", min_rate=0.5)
    kind = inp.rates.drop_duplicates("unit_key").set_index("unit_key")["kind"]
    # decreasers fall to 0.1-0.4 Hz under the drug
    assert not set(kind[kind == "dec"].index) & set(val.index)


def test_external_matrix_skips_a_header_row(tmp_path):
    from transfer_benchmark import _matrix

    (tmp_path / "h.csv").write_text("Var1,Var2\n1,2\n3,4\n")
    (tmp_path / "n.csv").write_text("1,2\n3,4\n")
    assert _matrix(tmp_path / "h.csv").tolist() == [[1.0, 2.0], [3.0, 4.0]]
    assert _matrix(tmp_path / "n.csv").tolist() == [[1.0, 2.0], [3.0, 4.0]]


def test_external_acgs_from_spikes_use_the_training_grid(tmp_path):
    from transfer_benchmark import load_external

    (tmp_path / "wf.csv").write_text("0,-1,0.5,0\n0,-1,0.3,0\n")
    (tmp_path / "sp.csv").write_text("0,0.010\n0,0.012\n1,0.5\n")
    args = SimpleNamespace(waveforms=tmp_path / "wf.csv", spikes=tmp_path / "sp.csv", acgs=None,
                           acg_bin=None, acg_lag=None, units=None, group=None, label_column=None,
                           inhibitory=[], excitatory=[], sampling_rate=20000.0)
    ext = load_external(args, 0.0005, 0.01)
    assert ext["acgs"].shape == (2, 41)
    assert ext["acgs"][0].sum() == 2 and ext["acgs"][1].sum() == 0  # one pair at +-2 ms
    assert (ext["truth"] == 0).all()
