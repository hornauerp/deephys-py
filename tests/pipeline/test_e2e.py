"""End to end: raw MaxWell files -> prepare -> sort -> curate -> analyze -> split.

The CPU test replaces Kilosort and Bombcell by the ground truth; the GPU test runs them for
real, each stage in a worker process, as ``deephys run`` does.
"""

import sys

import numpy as np
import pandas as pd
import pytest

from deephys.config.schema import resolve_config
from deephys.pipeline import workflow
from deephys.pipeline.manifest import StageStatus
from deephys.pipeline.registry import Registry
from deephys.pipeline.runner import LocalRunner
from deephys.pipeline.workflow import STAGE_ORDER, plan_wells
from synthetic_session import write_ground_truth_session
from synthetic_sorting import write_fake_kilosort


def _check_well(manifest, well_folder, n_files):
    for s in STAGE_ORDER:
        assert manifest.stages[s].status is StageStatus.DONE, (s, manifest.stages[s].error)
    pieces = manifest.stages["split"].outputs["pieces"]
    assert sorted({p["segment_index"] for p in pieces}) == list(range(n_files))
    analyze = manifest.stages["analyze"].outputs
    assert analyze["n_units"] > 0
    assert (well_folder / analyze["templates_file"]).is_file()
    return pieces


def test_e2e_with_ground_truth_sorter(tmp_path, monkeypatch):
    paths, gt = write_ground_truth_session(tmp_path / "raw" / "251020", n_files=2, file_duration=4.0)
    # Integer IDs as Kilosort writes, and no generator channel property (its IDs are strings).
    gt = gt.rename_units(np.arange(gt.get_num_units()))
    gt.delete_property("main_channel_id")

    def fake_sort(ctx):
        from deephys.acquisition.sort import _save_sorting

        recording, _, _ = workflow.rebuild_recording(ctx)
        folder = ctx.stage_folder("sort")
        _save_sorting(gt, recording, folder / "sorting")
        write_fake_kilosort(folder / "sorter_output", gt, recording.get_num_channels())
        return {"sorter": "ground_truth", "sorter_folder": "sort/sorter_output",
                "sorting_folder": "sort/sorting", "n_units": gt.get_num_units(), "binary": None}

    def fake_curate(ctx):
        folder = ctx.stage_folder("curate")
        pd.DataFrame({"unit_id": gt.unit_ids, "bc_unit_type": 1, "bc_label": "GOOD",
                      "ks_label": "good", "accepted": True}).to_csv(
            folder / "unit_types.tsv", sep="\t", index=False)
        return {"unit_types_file": "curate/unit_types.tsv", "n_units": gt.get_num_units(),
                "n_accepted": gt.get_num_units()}

    monkeypatch.setattr(workflow, "stage_sort", fake_sort)
    monkeypatch.setattr(workflow, "stage_curate", fake_curate)
    meta = tmp_path / "meta.csv"
    meta.write_text("file,condition,analysis_windows\n"
                    "rec_00.raw.h5,ctrl,0-2;2-4\nrec_01.raw.h5,drug,\n")
    config = resolve_config({"runner": {"mode": "inline", "gpus": []}})
    plans = plan_wells(tmp_path / "raw", config, meta)
    assert len(plans) == 1 and len(plans[0].inputs) == 2
    out = tmp_path / "out"
    res = LocalRunner(config, out).run(plans)
    well = plans[0].well_id
    pieces = _check_well(res[well], out / "wells" / well, n_files=2)
    # Segment 0 has two analysis windows, segment 1 one piece over the whole file.
    assert [(p["segment_index"], p["window_index"]) for p in pieces] == [(0, 0), (0, 1), (1, 0)]
    gt_counts = gt.count_num_spikes_per_unit(outputs="array").sum()
    assert sum(p["n_spikes"] for p in pieces) == pytest.approx(gt_counts, abs=gt.get_num_units())
    with Registry(out) as reg:
        df = reg.wells(stage="split", status="done")
    assert list(df["well_id"]) == [well]


@pytest.mark.gpu
def test_e2e_kilosort_bombcell_in_workers(tmp_path):
    pytest.importorskip("kilosort")
    pytest.importorskip("bombcell")
    write_ground_truth_session(tmp_path / "raw" / "251020", n_files=2, file_duration=45.0,
                               num_units=10)
    config = resolve_config({"runner": {"mode": "subprocess", "gpus": "auto",
                                        "sorting_python": sys.executable}})
    plans = plan_wells(tmp_path / "raw", config)
    out = tmp_path / "out"
    res = LocalRunner(config, out).run(plans)
    well = plans[0].well_id
    m = res[well]
    _check_well(m, out / "wells" / well, n_files=2)
    curate = m.stages["curate"].outputs
    assert curate["raw_metrics_source"] == "binary" and "binary_deleted" in curate
    assert not any((out / "wells" / well).rglob("*.dat"))
    types = pd.read_csv(out / "wells" / well / curate["unit_types_file"], sep="\t")
    assert np.all(types["bc_unit_type"].between(0, 4))
