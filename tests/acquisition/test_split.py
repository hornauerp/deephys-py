import json

import numpy as np
import pytest
import spikeinterface.core as sc

from deephys.acquisition import recording as rc
from deephys.acquisition import split as sp

FS = 1000.0


def _table(lengths):
    records, start = [], 0
    for i, n in enumerate(lengths):
        records.append(
            rc.SegmentRecord(i, f"f{i}.h5", "well000", "rec0000", None, start, start + n, FS)
        )
        start += n
    return rc.SegmentTable(tuple(records))


def _sorting(trains, total):
    return sc.NumpySorting.from_unit_dict([trains], FS, unit_ids=list(range(len(trains))))


def test_default_one_piece_per_segment():
    table = _table([2000, 3000])
    trains = {0: np.array([0, 1999, 2000, 4999]), 1: np.array([2500, 3500])}
    sorting = sc.NumpySorting.from_unit_dict([trains], FS)
    pieces = sp.split_sorting(sorting, table)
    assert [(p.segment_index, p.window_index) for p in pieces] == [(0, 0), (1, 0)]
    assert [(p.start_frame, p.end_frame) for p in pieces] == [(0, 2000), (2000, 5000)]
    assert pieces[0].window_s == (0.0, 2.0) and pieces[1].window_s == (0.0, 3.0)
    # frames are relative to the piece start; boundary spikes go to the right piece
    np.testing.assert_array_equal(pieces[0].sorting.get_unit_spike_train(0), [0, 1999])
    np.testing.assert_array_equal(pieces[1].sorting.get_unit_spike_train(0), [0, 2999])
    np.testing.assert_array_equal(pieces[1].sorting.get_unit_spike_train(1), [500, 1500])


def test_windows_counts_and_boundaries():
    table = _table([4000, 4000])
    rng = np.random.default_rng(0)
    trains = {u: np.sort(rng.choice(8000, 300, replace=False)) for u in range(3)}
    sorting = sc.NumpySorting.from_unit_dict([trains], FS)
    windows = {0: [(0.0, 1.0), (1.0, 3.0)], 1: [(1.0, 2.0)]}
    pieces = sp.split_sorting(sorting, table, windows)
    assert [(p.segment_index, p.window_index) for p in pieces] == [(0, 0), (0, 1), (1, 0)]
    assert [(p.start_frame, p.end_frame) for p in pieces] == [(0, 1000), (1000, 3000), (5000, 6000)]
    total = sum(sum(len(p.sorting.get_unit_spike_train(u)) for u in range(3)) for p in pieces)
    expected = sum(
        int(np.sum((t >= a) & (t < b))) for t in trains.values() for a, b in [(0, 3000), (5000, 6000)]
    )
    assert total == expected
    for p in pieces:
        for u in range(3):
            st = p.sorting.get_unit_spike_train(u)
            ref = trains[u][(trains[u] >= p.start_frame) & (trains[u] < p.end_frame)]
            np.testing.assert_array_equal(st, ref - p.start_frame)


def test_invalid_windows_raise():
    table = _table([2000, 2000])
    sorting = sc.NumpySorting.from_unit_dict([{0: np.array([5])}], FS)
    for bad in ({0: [(0.0, 5.0)]}, {1: [(-1.0, 1.0)]}, {0: [(1.0, 1.0)]}, {0: [(1.5, 1.0)]}, {9: [(0.0, 1.0)]}):
        with pytest.raises(ValueError):
            sp.split_sorting(sorting, table, bad)


def test_run_split_and_load_pieces(tmp_path):
    table = _table([2000, 2000])
    trains = {0: np.array([10, 1500, 2100]), 1: np.array([3000])}
    sorting = sc.NumpySorting.from_unit_dict([trains], FS)
    out = sp.run_split(sorting, table, tmp_path / "well" / "split", {0: [(0.0, 1.0), (1.0, 2.0)]})
    json.dumps(out)
    assert out["parent_sorting"] is None
    names = [p["sorting_folder"] for p in out["pieces"]]
    assert names == ["split/seg00_win00", "split/seg00_win01", "split/seg01_win00"]
    assert [p["n_spikes"] for p in out["pieces"]] == [1, 1, 2]
    assert [p["n_units_active"] for p in out["pieces"]] == [1, 1, 2]
    assert out["pieces"][1]["window_s"] == [1.0, 2.0]

    loaded = sp.load_pieces(tmp_path / "well", out)
    assert [p.window_s for p in loaded] == [(0.0, 1.0), (1.0, 2.0), (0.0, 2.0)]
    np.testing.assert_array_equal(loaded[1].sorting.get_unit_spike_train(0), [500])
    np.testing.assert_array_equal(loaded[2].sorting.get_unit_spike_train(1), [1000])
