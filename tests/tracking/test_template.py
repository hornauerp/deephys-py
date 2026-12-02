"""Template matching between sessions (deephys.tracking.template)."""

import numpy as np
import pytest

import synthetic_tracking as st
from deephys.tracking.halves import load_halves
from deephys.tracking.template import assign_ids, match_pair, template_params


@pytest.fixture
def pair(tmp_path):
    a, b, truth, _ = st.two_sessions(tmp_path)
    return load_halves(a, "A"), load_halves(b, "B"), truth


def test_recovers_known_identities(pair):
    a, b, truth = pair
    res = match_pair(a, b)
    assert res["status"] == "done"
    info = res["info"]
    assert info["units_on_common"] == [30, 30] and info["n_common_electrodes"] == 480
    assert info["threshold"] >= template_params().min_score and info["n_null_pairs"] > 0
    hits = res["candidates"][res["candidates"].template_match]
    assert set(zip(hits.unit_id_1, hits.unit_id_2)) == set(truth.items())
    assert hits.unit_id_1.is_unique and hits.unit_id_2.is_unique  # one-to-one
    assert set(res["compared"][0]) == set(truth) and set(res["compared"][1]) == set(truth.values())
    assert info["matches"] == 30 and info["median_shared_electrodes"] >= 15


def test_threshold_follows_the_null(pair):
    a, b, _ = pair
    strict = match_pair(a, b, template_params({"null_quantile": 0.999, "min_score": 0.999}))
    assert strict["info"]["threshold"] >= 0.999
    assert strict["info"]["matches"] < 30


def test_skips(pair):
    a, b, _ = pair
    assert match_pair(a, {**b, "fs": 20000.0})["reason"] == "different sampling rates"
    assert match_pair(a, {**b, "electrode_ids": b["electrode_ids"] + 10**6})["reason"] == \
        "no common electrodes"
    res = match_pair(a, b, min_shared_electrodes=1000)
    assert res["status"] == "skipped" and "shared electrodes" in res["reason"]
    flagged = match_pair(a, b, min_shared_electrodes=1000, density_action="flag")
    assert flagged["status"] == "done" and flagged["info"]["low_density"]


def test_assign_ids_never_puts_two_units_of_a_session_in_one_track():
    keys = [("s1", 1), ("s2", 1), ("s3", 1), ("s3", 2), ("s1", 9)]
    matches = [("s1", 1, "s2", 1, 0.99), ("s2", 1, "s3", 1, 0.98), ("s1", 1, "s3", 2, 0.97)]
    ids = assign_ids(keys, matches)
    assert ids[("s1", 1)] == ids[("s2", 1)] == ids[("s3", 1)]
    assert ids[("s3", 2)] != ids[("s3", 1)]  # the weaker conflicting match is dropped
    assert len(set(ids.values())) == 3
