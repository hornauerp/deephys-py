import warnings

import numpy as np
import pytest

import synthetic_maxwell as syn


@pytest.fixture(autouse=True)
def quiet_warnings():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", FutureWarning)
        yield


@pytest.fixture(autouse=True)
def no_plugin_install(monkeypatch):
    """Synthetic files are uncompressed: installing the plugin (a download) is always a bug."""
    def fail():
        raise AssertionError("install_maxwell_plugin called for an uncompressed file")

    monkeypatch.setattr("deephys.acquisition.recording.install_maxwell_plugin", fail)


@pytest.fixture
def electrodes():
    """Two overlapping electrode sets with a different channel order in the second."""
    common = syn.block(range(20, 24), range(10, 12))
    a = syn.block(range(10, 13), range(10, 12))
    b = syn.block(range(30, 33), range(10, 12))
    return {
        "a": a,
        "b": b,
        "common": common,
        "first": np.concatenate([a, common]),
        "second": np.concatenate([common[::-1], b]),
    }
