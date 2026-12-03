"""The project-level track step: groups, pairs, cache keys, outputs."""

import json

import pandas as pd
import pytest

import synthetic_tracking as st
from deephys.config.schema import resolve_config
from deephys.tracking import project as P


@pytest.fixture
def config():
    return resolve_config({"tracking": {"enabled": True}})


@pytest.fixture
def project(tmp_path):
    a, b, truth, shared = st.two_sessions(tmp_path / "src")
    root = tmp_path / "project"
    st.write_well(root, "d1_chip1_well000", a, start_time="2026-01-01T10:00:00", div=7)
    st.write_well(root, "d2_chip1_well000", b, start_time="2026-01-03T10:00:00", div=9)
    return root, truth, shared, tmp_path / "src"


def test_groups_order_and_left_out_wells(tmp_path, project):
    root, *_ = project
    st.write_well(root, "d0_chip1_well001", None, stream="well001")
    st.write_well(root, "imported", None, workflow="existing")
    st.write_well(root, "nochip", None, chip=None)
    st.write_well(root, "x_chip9_well000", None, chip="chip9", track_group="mine")
    st.write_well(root, "y_chip8_well000", None, chip="chip8", track_group="mine",
                  analyze_status="failed")
    sessions, left_out = P.collect_sessions(root)
    groups = P.groups_of(sessions)
    assert list(groups) == ["chip1_well000", "chip1_well001", "mine"]
    assert [s.well_id for s in groups["chip1_well000"]] == ["d1_chip1_well000", "d2_chip1_well000"]
    assert all(s.problem is None for s in groups["chip1_well000"])
    assert "no half-recording templates" in groups["chip1_well001"][0].problem
    assert {s.problem for s in groups["mine"]} == {
        "no half-recording templates (rerun analyze with tracking.enabled)", "analyze not done"}
    assert sorted(w.split(" ")[0] for w in left_out) == ["imported", "nochip"]


def test_track_group_must_agree_across_segments():
    info = {"well_id": "w", "chip_id": "c", "stream_id": "well000",
            "metadata": [{"track_group": "a"}, {"track_group": "b"}]}
    with pytest.raises(ValueError, match="different track groups"):
        P.group_of(info)
    assert P.group_of({**info, "metadata": [{"track_group": "a b"}, {}]}) == "a-b"
    assert P.group_of({**info, "metadata": []}) == "c_well000"


def test_pair_selection():
    members = [P.TrackSession(f"w{k}", "g", start_time=f"2026-01-{1 + 3 * k:02d}T10:00:00")
               for k in range(4)]
    cfg = resolve_config({})
    assert P.select_pairs(members, cfg) == [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)]
    adj = resolve_config({"tracking": {"pairs": "adjacent"}})
    assert P.select_pairs(members, adj) == [(0, 1), (1, 2), (2, 3)]
    gap = resolve_config({"tracking": {"max_gap_days": 6.5}})
    assert P.select_pairs(members, gap) == [(0, 1), (0, 2), (1, 2), (1, 3), (2, 3)]


def test_describe_groups_reports_overlap_and_density(project, config):
    root, *_ = project
    sessions, _ = P.collect_sessions(root)
    text = "\n".join(P.describe_groups(sessions, config))
    assert "track group chip1_well000: 2 session(s)" in text
    assert "DIV 7" in text and "gap 2.00 d" in text
    assert "480 shared electrodes (67 %)" in text and "too sparse" not in text
    sparse = {"tracking": {"enabled": True, "min_shared_electrodes": 1000}}
    assert "too sparse, refused" in "\n".join(P.describe_groups(sessions, resolve_config(sparse)))


def test_track_outputs(project, config):
    root, truth, *_ = project
    res = P.run_tracking(root, config)
    assert res["chip1_well000"].status == "done"
    folder = root / "tracks" / "chip1_well000"
    manifest = json.loads((folder / "track.json").read_text())
    assert manifest["status"] == "done" and len(manifest["members"]) == 2
    tracks = pd.read_parquet(folder / "tracks.parquet")
    assert len(tracks) == 76  # every unit of both sessions
    a = tracks[tracks.well_id == "d1_chip1_well000"].set_index("unit_id")
    b = tracks[tracks.well_id == "d2_chip1_well000"].set_index("unit_id")
    for ua, ub in truth.items():
        assert a.loc[ua, "track_id"] == b.loc[ub, "track_id"]
        assert a.loc[ua, "n_sessions"] == 2
    off = a[~a.index.isin(list(truth))]
    assert (~off.on_common_set).all() and (off.n_sessions == 1).all()
    assert tracks.track_id.str.startswith("chip1_well000:").all()
    assert set(tracks["div"].dropna()) == {7, 9}
    matches = pd.read_parquet(folder / "matches.parquet")
    hits = matches[matches.template_match]
    assert set(zip(hits.unit_id_1, hits.unit_id_2)) == set(truth.items()) and hits.same_track.all()
    summary = json.loads((folder / "summary.json").read_text())
    (pair,) = summary["pairs"]
    assert pair["status"] == "done" and pair["matches"] == 30
    assert pair["units_on_common"] == [30, 30] and pair["n_common_electrodes"] == 480
    assert pair["gap_days"] == pytest.approx(2.0) and pair["electrode_overlap"] == pytest.approx(2 / 3)
    assert summary["tracks"]["by_n_sessions"] == {"1": 16, "2": 30}
    assert summary["sessions"][0]["units_tracked"] == 30


def test_rerun_is_cached_and_changes_rerun(project, config, monkeypatch):
    root, truth, shared, src = project
    calls = []
    real = P.run_template_pairs
    monkeypatch.setattr(P, "run_template_pairs",
                        lambda m, pairs, c: calls.append(len(pairs)) or real(m, pairs, c))
    P.run_tracking(root, config)
    assert P.run_tracking(root, config)["chip1_well000"].status == "current"
    assert calls == [1]
    # a third session of the shared units, recorded later
    c = st.write_session(src / "c.npz", shared, range(700, 730), st.block(range(10, 30), range(0, 24)),
                         seed=9)
    st.write_well(root, "d3_chip1_well000", c, start_time="2026-01-05T10:00:00")
    assert P.run_tracking(root, config)["chip1_well000"].status == "done"
    assert calls == [1, 3]
    tracks = pd.read_parquet(root / "tracks" / "chip1_well000" / "tracks.parquet")
    assert (tracks[tracks.well_id == "d3_chip1_well000"].n_sessions == 3).all()
    # a changed analyze stage or tracking parameter reruns the group
    st.write_well(root, "d3_chip1_well000", c, start_time="2026-01-05T10:00:00", analyze_key="k2")
    P.run_tracking(root, config)
    P.run_tracking(root, resolve_config({"tracking": {"enabled": True, "pairs": "adjacent"}}))
    assert calls == [1, 3, 3, 2]


def test_incomplete_group_waits(project, config):
    root, *_ = project
    st.write_well(root, "d3_chip1_well000", None, start_time="2026-01-05T10:00:00")
    res = P.run_tracking(root, config)["chip1_well000"]
    assert res.status == "incomplete" and "d3_chip1_well000" in res.detail
    assert not (root / "tracks" / "chip1_well000").exists()
    with pytest.raises(ValueError, match="Unknown track groups"):
        P.run_tracking(root, config, groups=["nope"])


def test_refused_pair_is_reported(project):
    root, *_ = project
    cfg = resolve_config({"tracking": {"enabled": True, "min_shared_electrodes": 1000}})
    assert P.run_tracking(root, cfg)["chip1_well000"].status == "done"
    folder = root / "tracks" / "chip1_well000"
    (pair,) = json.loads((folder / "summary.json").read_text())["pairs"]
    assert pair["status"] == "skipped" and "shared electrodes" in pair["reason"]
    tracks = pd.read_parquet(folder / "tracks.parquet")
    assert (tracks.n_sessions == 1).all() and tracks.track_id.is_unique
    assert not pd.read_parquet(folder / "matches.parquet").template_match.any()


def test_failure_is_recorded(project, config, monkeypatch):
    root, *_ = project

    def broken(*args):
        raise RuntimeError("matching died")

    monkeypatch.setattr(P, "run_template_pairs", broken)
    res = P.run_tracking(root, config)["chip1_well000"]
    assert res.status == "failed" and "matching died" in res.detail
    manifest = json.loads((root / "tracks" / "chip1_well000" / "track.json").read_text())
    assert manifest["status"] == "failed"


def test_template_overrides_are_checked():
    with pytest.raises(ValueError, match="tracking.template"):
        resolve_config({"tracking": {"template": {"no_such_setting": 1}}})


def test_analyze_params_turn_halves_on_with_tracking():
    from deephys.pipeline.workflow import _analyze_params

    off = _analyze_params({"run": resolve_config({})})
    assert off["split_half_templates"] is False
    on = _analyze_params({"run": resolve_config({"tracking": {"enabled": True}})})
    assert on["split_half_templates"] is True
    assert {k: v for k, v in on.items() if k != "split_half_templates"} == \
        {k: v for k, v in off.items() if k != "split_half_templates"}


def test_cli_track(project, capsys):
    from deephys.cli import main

    root, *_ = project
    assert main(["track", str(root), "--plan"]) == 0
    out = capsys.readouterr().out
    assert "track group chip1_well000: 2 session(s)" in out and "480 shared electrodes" in out
    assert main(["track", str(root)]) == 0
    assert json.loads(capsys.readouterr().out)["chip1_well000"]["status"] == "done"
    assert main(["track", str(root), "--groups", "chip1_well000"]) == 0
    assert json.loads(capsys.readouterr().out)["chip1_well000"]["status"] == "current"
