import pytest

from deephys.acquisition.presets import PRESETS, get_preset

# Values of the reference sorting script for the 16-channel-block network setting at 10 kHz.
HDMEA_10KHZ = dict(
    nblocks=0,
    do_correction=False,
    dmin=17.5,
    dminx=17.5,
    x_centers=16,
    whitening_range=16,
    nearest_chans=16,
    nt=21,
    nt0min=7,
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
    # 2.1 ms is 42 samples at 20 kHz; Kilosort needs an odd template length.
    assert (p["nt"], p["nt0min"], p["batch_size"]) == (43, 14, 40000)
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
    assert (p["nt"], p["nt0min"], p["batch_size"]) == (63, 21, 60000)
    assert p["nblocks"] == 1
    # rounding, not truncation
    assert get_preset("hdmea").to_kilosort_params(10001)["nt"] == 21


def test_export_options_are_not_shared():
    a = get_preset("hdmea").to_kilosort_params(10000)
    a["n_jobs"] = 1
    assert get_preset("hdmea").to_kilosort_params(10000)["n_jobs"] == 8


def test_unknown_preset():
    with pytest.raises(KeyError, match="available"):
        get_preset("nope")
    assert set(PRESETS) == {"hdmea", "hdmea_th9_8", "hdmea_th6_5", "neuropixels_defaults"}
