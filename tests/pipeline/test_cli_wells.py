from types import SimpleNamespace

from deephys.cli import select_wells


def _plan(stream_id, well_id):
    return SimpleNamespace(stream_id=stream_id, well_id=well_id)


def test_select_wells_by_stream_id_well_id_and_glob():
    plans = [_plan("well000", "240318_T1_well000"), _plan("well001", "240318_T1_well001"),
             _plan("well010", "240318_T2_well010")]
    assert [p.stream_id for p in select_wells(plans, ["well000"])] == ["well000"]
    assert [p.stream_id for p in select_wells(plans, ["*_T2_*"])] == ["well010"]
    assert [p.stream_id for p in select_wells(plans, ["well00?"])] == ["well000", "well001"]
    assert select_wells(plans, ["well999"]) == []


def test_plan_lists_stream_ids(monkeypatch, capsys, tmp_path):
    import deephys.pipeline.workflow as wf
    from deephys.cli import main

    plans = [SimpleNamespace(stream_id="well003", well_id="240318_T1_well003", scan=None,
                             inputs=[{"path": str(tmp_path / "a.raw.h5")}])]
    monkeypatch.setattr(wf, "plan_wells", lambda *a, **k: plans)
    assert main(["plan", str(tmp_path)]) == 0
    assert capsys.readouterr().out.split("\t")[:2] == ["240318_T1_well003", "well003"]
