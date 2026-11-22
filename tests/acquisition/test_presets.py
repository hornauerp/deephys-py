import pytest

from deephys.acquisition.presets import PRESETS, get_preset

# Values of the reference sorting script for the 16-channel-block network setting at 10 kHz,
# except the template window: 1 ms before and 2 ms after the trough (the script: 0.7 / 1.4 ms).
HDMEA_10KHZ = dict(
    nblocks=0,
    do_correction=False,
    dmin=17.5,
    dminx=17.5,
    x_centers=16,
    whitening_range=16,
    nearest_chans=16,
    nt=31,
    nt0min=10,
    Th_universal=7,
    Th_learned=6,
    batch_size=20000,
)
EXPORT = dict(use_binary_file=True, delete_recording_dat=True, n_jobs=8, pool_engine="thread",
              chunk_duration="1s")


def test_hdmea_reproduces_script_at_10khz():
    assert get_preset("hdmea").to_kilosort_params(10000) == {**HDMEA_10KHZ, **EXPORT}


def test_hdmea_at_20khz_doubles_sample_counts():
    p = get_preset("hdmea").to_kilosort_params(20000)
    # 3.1 ms is 62 samples at 20 kHz; Kilosort needs an odd template length.
    assert (p["nt"], p["nt0min"], p["batch_size"]) == (63, 20, 40000)
    assert p["Th_universal"] == 7 and p["whitening_range"] == 16 and p["dmin"] == 17.5


def test_default_preset_is_hdmea():
    assert get_preset() is PRESETS["hdmea"]


def test_variants():
    base = get_preset("hdmea").to_kilosort_params(10000)
    for name, th in (("hdmea_th9_8", (9, 8)), ("hdmea_th6_5", (6, 5))):
        p = get_preset(name).to_kilosort_params(10000)
        assert (p["Th_universal"], p["Th_learned"]) == th
        assert {k: v for k, v in p.items() if not k.startswith("Th_")} == {
            k: v for k, v in base.items() if not k.startswith("Th_")
        }
    assert get_preset("neuropixels_defaults").to_kilosort_params(10000) == EXPORT


def test_values_are_integers_and_overrides():
    p = get_preset("hdmea").to_kilosort_params(30000, nblocks=1)
    assert all(isinstance(p[k], int) for k in ("nt", "nt0min", "batch_size"))
    assert (p["nt"], p["nt0min"], p["batch_size"]) == (93, 30, 60000)
    assert p["nblocks"] == 1
    # rounding, not truncation
    assert get_preset("hdmea").to_kilosort_params(10001)["nt"] == 31


def test_export_options_are_not_shared():
    a = get_preset("hdmea").to_kilosort_params(10000)
    a["n_jobs"] = 1
    assert get_preset("hdmea").to_kilosort_params(10000)["n_jobs"] == 8


def test_unknown_preset():
    with pytest.raises(KeyError, match="available"):
        get_preset("nope")
    assert set(PRESETS) == {"hdmea", "hdmea_th9_8", "hdmea_th6_5", "neuropixels_defaults"}


def test_template_spacing_follows_a_sparse_electrode_pitch():
    import numpy as np

    from deephys.acquisition.presets import HDMEA, PRESETS, electrode_pitch

    dense = np.array([(x, y) for x in np.arange(0, 175, 17.5) for y in np.arange(0, 175, 17.5)])
    sparse = dense * 5  # every fifth electrode: 87.5 um
    assert electrode_pitch(dense) == pytest.approx(17.5) and electrode_pitch(sparse) == pytest.approx(87.5)
    assert np.isnan(electrode_pitch(dense[:1]))
    p_dense = HDMEA.to_kilosort_params(10000.0, electrode_pitch(dense))
    assert p_dense["dmin"] == p_dense["dminx"] == 17.5            # dense blocks: unchanged
    p_sparse = HDMEA.to_kilosort_params(10000.0, electrode_pitch(sparse))
    assert p_sparse["dmin"] == p_sparse["dminx"] == pytest.approx(87.5)
    assert HDMEA.to_kilosort_params(10000.0, 25.0)["dmin"] == 17.5  # within 1.5x: unchanged
    # overrides win, and presets without the option ignore the pitch
    assert HDMEA.to_kilosort_params(10000.0, 87.5, dmin=40.0)["dmin"] == 40.0
    assert "dmin" not in PRESETS["neuropixels_defaults"].to_kilosort_params(30000.0, 87.5)
