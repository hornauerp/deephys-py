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
