"""Importing existing Kilosort sortings: planning, the five stages, rerun logic and the CLI."""

import json

import numpy as np
import pandas as pd
import pytest

from deephys.acquisition.analyze import DEFAULT_SCALEPROC, KilosortTemplates
from deephys.cli import main
from deephys.config.schema import resolve_config
from deephys.pipeline.manifest import StageStatus
from deephys.pipeline.runner import LocalRunner
from deephys.pipeline.workflow import STAGE_ORDER, plan_existing
from synthetic_sorting import listing, write_existing_sorting

WELL = "251020_chip1_well000"


def _config(mode="inline", **extra):
    return resolve_config({"runner": {"mode": mode, "gpus": [], "cpu_workers": 2}, **extra})


@pytest.fixture
def data(tmp_path):
    root = tmp_path / "input"
    s = write_existing_sorting(root / "251020" / "chip1" / "well000" / "sorter_output")
    return root, s


def _check_done(m):
    for stage in STAGE_ORDER:
        assert m.stages[stage].status is StageStatus.DONE, (stage, m.stages[stage].error)


def _check_outputs(m, well_folder, s, expected_pieces=None):
    prep = m.stages["prepare"].outputs
    assert prep["segment_source"] == "aligned segment folders"
    pieces = m.stages["split"].outputs["pieces"]
    assert sorted(p["segment_index"] for p in pieces) == [0, 1, 2]
    for p in pieces:
        i = p["segment_index"]
        assert (p["start_frame"], p["end_frame"]) == (s.offsets[i], s.offsets[i] + s.lengths[i])
        # same spikes as the segment folder holds
        n_folder = np.load(s.folder / f"segment_{i}" / "spike_times.npy").size
        assert p["n_spikes"] == n_folder == s.segment_counts(i)
    # analyze: templates of the accepted units follow the hand-computed rule
    analyze = m.stages["analyze"].outputs
    t = KilosortTemplates.from_npz(well_folder / analyze["templates_file"])
    assert t.unit_ids.tolist() == [0, 1, 4]  # GOOD, MUA, GOOD (default accepted types)
    for i, k in enumerate(t.unit_ids):
        f = 0.5 * np.median(s.amps[s.templates == k]) / DEFAULT_SCALEPROC
        exp = (s.template_array[k].astype(np.float64) @ s.winv) * f
        np.testing.assert_allclose(t.templates_uv[i], exp, rtol=1e-4, atol=1e-6)
        assert t.amplitude_uv[i] == pytest.approx(-exp.min(), rel=1e-4)


# ---- planning ----------------------------------------------------------------------------
def test_plan_existing_well_ids_and_inputs(tmp_path):
    root = tmp_path / "input"
    write_existing_sorting(root / "251020" / "chip1" / "well000" / "sorter_output")
    write_existing_sorting(root / "251020" / "chip1" / "well001" / "sorter_output")
    plans = plan_existing(root, _config())
    assert [p.well_id for p in plans] == [WELL, "251020_chip1_well001"]
    p = plans[0]
    assert p.workflow == "existing" and p.stream_id == "well000" and p.segments_s is None
    assert p.inputs[0]["sorter_folder"].endswith("sorter_output")
    assert {"spike_times.npy", "templates.npy", "params.py"} <= set(p.inputs[0]["identity"])
    # without metadata: one entry per segment folder
    assert p.metadata == [{"folder": f"segment_{i}"} for i in range(3)]


def test_plan_existing_metadata_rows(data, tmp_path):
    root, s = data
    meta = tmp_path / "meta.csv"
    meta.write_text(
        "file,well,condition,analysis_windows\n"
        "sorter_output,0,base,\n"
        "segment_1,0,drug,\n"
        "segment_2,0,wash,0-1;1-2\n")
    plan = plan_existing(root, _config(), meta)[0]
    assert [m["folder"] for m in plan.metadata] == ["segment_0", "segment_1", "segment_2"]
    assert [m["condition"] for m in plan.metadata] == ["base", "drug", "wash"]
    assert plan.analysis_windows == {2: [(0.0, 1.0), (1.0, 2.0)]}


def test_plan_existing_keeps_extra_columns_on_segment_folders(data, tmp_path):
    # Extra columns of the sorting's row reach every segment; a segment row adds its own
    root, s = data
    meta = tmp_path / "meta.csv"
    meta.write_text("file,well,cell_type,dose\nsorter_output,0,pure E,\nsegment_1,0,,1\n")
    plan = plan_existing(root, _config(), meta)[0]
    assert [m["extra"]["cell_type"] for m in plan.metadata] == ["pure E"] * 3
    assert [m["extra"].get("dose") for m in plan.metadata] == [None, "1", None]


def test_plan_existing_segments_column(data, tmp_path):
    root, s = data
    meta = tmp_path / "meta.csv"
    meta.write_text("file,well,condition,segments\nsorter_output,0,base,0.5-2.5;2.5-5.5\n")
    plan = plan_existing(root, _config(), meta)[0]
    assert plan.segments_s == [(0.5, 2.5), (2.5, 5.5)]
    assert plan.metadata[0]["condition"] == "base"
    assert plan.info()["segments_s"] == [[0.5, 2.5], [2.5, 5.5]]


# ---- running -----------------------------------------------------------------------------
def test_inline_run_rerun_and_curation_change(data, tmp_path):
    root, s = data
    out = tmp_path / "out"
    before = listing(root)
    config = _config()
    plans = plan_existing(root, config)
    res = LocalRunner(config, out).run(plans)
    m = res[WELL]
    _check_done(m)
    _check_outputs(m, out / "wells" / WELL, s)
    # rerun: nothing runs again
    started = {k: v.started for k, v in m.stages.items()}
    m2 = LocalRunner(config, out).run(plan_existing(root, config))[WELL]
    assert {k: v.started for k, v in m2.stages.items()} == started
    # accepted_types change: only curate and analyze rerun (split does not depend on curate)
    config2 = _config(curation={"accepted_types": [1]})
    m3 = LocalRunner(config2, out).run(plan_existing(root, config2))[WELL]
    _check_done(m3)
    for k in ("prepare", "sort", "split"):
        assert m3.stages[k].started == started[k], k
    for k in ("curate", "analyze"):
        assert m3.stages[k].started != started[k], k
    t = KilosortTemplates.from_npz(out / "wells" / WELL / m3.stages["analyze"].outputs["templates_file"])
    assert t.unit_ids.tolist() == [0, 4]
    # read-only: the input tree is unchanged and gained no file
    assert listing(root) == before


def test_subprocess_run(data, tmp_path):
    root, s = data
    out = tmp_path / "out"
    config = _config("subprocess")
    before = listing(root)
    m = LocalRunner(config, out).run(plan_existing(root, config))[WELL]
    _check_done(m)
    _check_outputs(m, out / "wells" / WELL, s)
    assert (out / "wells" / WELL / "logs" / "prepare.log").exists()
    assert listing(root) == before


def test_run_with_relabelled_subset_segment_folders(tmp_path):
    root = tmp_path / "input"
    s = write_existing_sorting(root / "251020" / "chip1" / "well000" / "sorter_output",
                               segment_units=[0, 2, 4])
    out = tmp_path / "out"
    config = _config()
    m = LocalRunner(config, out).run(plan_existing(root, config))[WELL]
    _check_done(m)
    pieces = m.stages["split"].outputs["pieces"]
    from deephys.acquisition.split import load_pieces

    for p, piece in zip(pieces, load_pieces(out / "wells" / WELL, m.stages["split"].outputs)):
        i = p["segment_index"]
        assert p["start_frame"] == s.offsets[i]
        # cut from the PARENT sorting: all units, the parent's labels, not the folder's subset
        assert p["n_spikes"] == s.segment_counts(i)
        assert p["n_spikes"] > np.load(s.folder / f"segment_{i}" / "spike_times.npy").size
        assert sorted(int(u) for u in piece.sorting.unit_ids) == sorted(set(int(t) for t in s.templates[s.segment_mask(i)]))


def test_run_explicit_segments_and_analysis_windows(data, tmp_path):
    root, s = data
    meta = tmp_path / "meta.csv"
    meta.write_text("file,well,segments,analysis_windows\n"
                    "sorter_output,0,0.5-2.5;2.5-5.5,0-1;1-2\n")
    out = tmp_path / "out"
    config = _config()
    m = LocalRunner(config, out).run(plan_existing(root, config, meta))[WELL]
    _check_done(m)
    assert m.stages["prepare"].outputs["segment_source"] == "explicit"
    pieces = m.stages["split"].outputs["pieces"]
    assert [(p["segment_index"], p["window_index"]) for p in pieces] == [(0, 0), (0, 1), (1, 0), (1, 1)]
    assert [(p["start_frame"], p["end_frame"]) for p in pieces if p["window_index"] == 0] == [
        (5000, 15000), (25000, 35000)]
    t = s.times
    assert pieces[0]["n_spikes"] == int(((t >= 5000) & (t < 15000)).sum())


def test_failure_without_gain_is_recorded(tmp_path):
    root = tmp_path / "input"
    s = write_existing_sorting(root / "251020" / "chip1" / "well000" / "sorter_output")
    (s.root / "spikeinterface_recording.json").unlink()
    config = _config()
    # without the JSON the segment lengths are unknown too: explicit segments are given
    meta = tmp_path / "meta.csv"
    meta.write_text("file,well,segments\nsorter_output,0,0-8\n")
    m = LocalRunner(config, tmp_path / "out").run(plan_existing(root, config, meta))[WELL]
    assert m.stages["analyze"].status is StageStatus.FAILED
    assert "gain_to_uV" in m.stages["analyze"].error
    # the override fixes it, and the earlier stages are not rerun
    started = m.stages["curate"].started
    config = _config(existing={"gain_to_uv": 0.25})
    m = LocalRunner(config, tmp_path / "out").run(plan_existing(root, config, meta))[WELL]
    assert m.stages["analyze"].status is StageStatus.DONE
    assert m.stages["curate"].started == started


# ---- CLI ---------------------------------------------------------------------------------
def test_cli_plan(data, capsys):
    root, _ = data
    assert main(["import", str(root), "--plan"]) == 0
    out = capsys.readouterr().out.strip().splitlines()
    assert len(out) == 1
    well, folder = out[0].split("\t")
    assert well == WELL and folder.endswith("sorter_output")


def test_cli_import_inline(data, tmp_path, capsys):
    root, s = data
    out = tmp_path / "out"
    before = listing(root)
    assert main(["import", str(root), "--out", str(out), "--inline"]) == 0
    assert (out / "wells" / WELL / "split").is_dir()
    assert listing(root) == before
    # stop-after and --from
    assert main(["import", str(root), "--out", str(out), "--inline", "--from", "curate",
                 "--stop-after", "curate"]) == 0


def test_cli_import_summary_lists_done_stages(data, tmp_path, capsys):
    root, _ = data
    assert main(["import", str(root), "--out", str(tmp_path / "out"), "--inline"]) == 0
    text = capsys.readouterr().out
    summary = json.loads(text[text.index("{"):])
    assert summary[WELL]["done"] == list(STAGE_ORDER)


def test_cli_out_inside_input_exits(data, capsys):
    root, _ = data
    with pytest.raises(SystemExit, match="inside the input folder"):
        main(["import", str(root), "--out", str(root / "results"), "--inline"])
    with pytest.raises(SystemExit, match="--out is required"):
        main(["import", str(root)])
    with pytest.raises(SystemExit, match="No sorter folders"):
        main(["import", str(root / "nothing"), "--out", str(root.parent / "o")])


def test_cli_failure_exit_code(data, tmp_path, capsys):
    root, s = data
    (s.root / "spikeinterface_recording.json").unlink()
    meta = tmp_path / "m.csv"
    meta.write_text("file,well,segments\nsorter_output,0,0-8\n")
    assert main(["import", str(root), "--out", str(tmp_path / "out"), "--inline",
                 "--metadata", str(meta)]) == 1


def test_unit_positions_are_stored_but_not_features(data, tmp_path):
    import pandas as pd

    from deephys.ml.experiment import Experiment

    root, _ = data
    out = tmp_path / "out"
    config = _config(features={"families": ["activity"]})
    m = LocalRunner(config, out).run(plan_existing(root, config))[WELL]
    units = pd.read_parquet(out / "wells" / WELL / m.stages["features"].outputs["units_file"])
    assert {"x_um", "y_um"} <= set(units.columns) and units[["x_um", "y_um"]].notna().all().all()
    exp = Experiment.from_project(out)
    assert "x_um" not in exp.feature_columns("unit")
    X, _, _ = exp.matrix("unit")
    assert "x_um" not in X.columns and "FiringRate" in X.columns


def test_well_ids_include_the_date_folder_and_sources_are_not_replaced(tmp_path):
    from deephys.pipeline.manifest import Manifest
    from deephys.pipeline.workflow import existing_well_id

    # <date>/<plate>/Network/wellNNN: the date sits above the last three folders
    a = tmp_path / "250122" / "T001" / "Network" / "well000" / "sorter_output"
    b = tmp_path / "250129" / "T001" / "Network" / "well000" / "sorter_output"
    assert existing_well_id(a) == "250122_T001_Network_well000" != existing_well_id(b)
    assert existing_well_id(tmp_path / "251020" / "chip1" / "well000" / "sorter_output") == WELL
    # a well folder keeps its source: another sorting with the same well ID is refused
    m = Manifest("w")
    m.assign_inputs([{"sorter_folder": str(a)}])
    m.assign_inputs([{"sorter_folder": str(a), "identity": {"x": 1}}])  # same source: fine
    with pytest.raises(ValueError, match="refusing to replace"):
        m.assign_inputs([{"sorter_folder": str(b)}])


def test_stream_from_path_reads_suffixed_well_folders(tmp_path):
    from deephys.pipeline.workflow import _stream_from_path

    assert _stream_from_path(tmp_path / "well003" / "sorter_output") == "well003"
    assert _stream_from_path(tmp_path / "240101_T001_well020") == "well020"
    assert _stream_from_path(tmp_path / "plate-Well005" / "ks") == "well005"
    assert _stream_from_path(tmp_path / "farewell007x") == "well000"
    assert _stream_from_path(tmp_path / "sorting") == "well000"
