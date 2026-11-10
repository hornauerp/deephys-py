from datetime import date, datetime

import pytest

from deephys.acquisition.metadata import (
    MetadataTable,
    RecordingMetadata,
    div,
    normalize_stream_id,
)

RAW = "E:/data/chip_01/2024-01-19/rec_A.raw.h5"


def _csv(tmp_path, text, name="meta.csv"):
    path = tmp_path / name
    path.write_text(text, encoding="utf-8")
    return path


def _yaml(tmp_path, text, name="meta.yaml"):
    path = tmp_path / name
    path.write_text(text, encoding="utf-8")
    return path


# ---- reading --------------------------------------------------------------------------
def test_csv_rows_and_typed_fields(tmp_path):
    path = _csv(tmp_path, (
        "file,condition,plating_date,sort_window,analysis_windows,order\n"
        "rec_A.raw.h5,ctrl,240105,60-660,0-300;600-900,2\n"
    ))
    table = MetadataTable.read(path)
    meta = table.lookup(RAW, "well000")
    assert meta.condition == "ctrl"
    assert meta.plating_date == date(2024, 1, 5)
    assert meta.sort_window == (60.0, 660.0)
    assert meta.analysis_windows == ((0.0, 300.0), (600.0, 900.0))
    assert meta.order == 2


def test_yaml_list_of_mappings(tmp_path):
    path = _yaml(tmp_path, (
        "- file: rec_A.raw.h5\n"
        "  condition: drug\n"
        "  plating_date: 2024-01-05\n"
        "  dose: 10\n"
        "- chip_id: 12345\n"
        "  well: 3\n"
        "  treatment: vehicle\n"
    ))
    table = MetadataTable.read(path)
    meta = table.lookup(RAW, "well000")
    assert meta.plating_date == date(2024, 1, 5)
    assert meta.extra == {"dose": "10"}
    other = table.lookup("E:/elsewhere/rec_B.raw.h5", "well003", chip_id="12345")
    assert other.treatment == "vehicle"


def test_yaml_must_be_a_list(tmp_path):
    path = _yaml(tmp_path, "file: rec_A.raw.h5\ncondition: ctrl\n")
    with pytest.raises(ValueError, match=f"{path.name}"):
        MetadataTable.read(path)


def test_unknown_suffix_rejected(tmp_path):
    path = tmp_path / "meta.txt"
    path.write_text("x", encoding="utf-8")
    with pytest.raises(ValueError, match="must be a .csv, .yaml or .yml"):
        MetadataTable.read(path)


def test_extra_columns_kept_as_strings(tmp_path):
    path = _csv(tmp_path, "file,dose,notes\nrec_A.raw.h5,10,\n")
    meta = MetadataTable.read(path).lookup(RAW, "well000")
    assert meta.extra == {"dose": "10"}


def test_blank_cells_are_unset(tmp_path):
    path = _csv(tmp_path, "file,condition,treatment\nrec_A.raw.h5,,vehicle\n")
    meta = MetadataTable.read(path).lookup(RAW, "well000")
    assert meta.condition is None
    assert meta.treatment == "vehicle"


# ---- windows and dates ----------------------------------------------------------------
@pytest.mark.parametrize("text, expected", [
    ("60-660", (60.0, 660.0)),
    ("-600", (None, 600.0)),
    ("60-", (60.0, None)),
    (" 60 - 660 ", (60.0, 660.0)),
])
def test_sort_window_formats(text, expected):
    assert RecordingMetadata(sort_window=text).sort_window == expected


@pytest.mark.parametrize("text", ["600", "660-60", "-", "a-b", "-600-700", "-5-10"])
def test_bad_sort_window(text):
    with pytest.raises(ValueError, match="sort_window"):
        RecordingMetadata(sort_window=text)


@pytest.mark.parametrize("text, expected", [
    ("0-300", ((0.0, 300.0),)),
    ("0-300;600-900", ((0.0, 300.0), (600.0, 900.0))),
    ("600-900; 0-300", ((0.0, 300.0), (600.0, 900.0))),
    (["0-300", "600-900"], ((0.0, 300.0), (600.0, 900.0))),
])
def test_analysis_window_formats(text, expected):
    assert RecordingMetadata(analysis_windows=text).analysis_windows == expected


@pytest.mark.parametrize("text", [
    "0-300;", "300", "0-", "0-300;200-400", "300-300", "x-y", "", "-300",
])
def test_bad_analysis_windows(text):
    with pytest.raises(ValueError):
        RecordingMetadata(analysis_windows=text)


@pytest.mark.parametrize("text, expected", [
    ("2024-01-05", date(2024, 1, 5)),
    ("240105", date(2024, 1, 5)),
    ("20240105", date(2024, 1, 5)),
    (date(2024, 1, 5), date(2024, 1, 5)),
    (240105, date(2024, 1, 5)),
])
def test_plating_date_formats(text, expected):
    assert RecordingMetadata(plating_date=text).plating_date == expected


@pytest.mark.parametrize("text", ["2024-13-01", "20241301", "240230", "05/01/2024"])
def test_bad_plating_date(text):
    with pytest.raises(ValueError, match="plating_date"):
        RecordingMetadata(plating_date=text)


def test_bad_row_error_names_file_and_row(tmp_path):
    path = _csv(tmp_path, (
        "file,condition,sort_window\n"
        "rec_A.raw.h5,ctrl,60-660\n"
        "rec_B.raw.h5,ctrl,600\n"
    ))
    with pytest.raises(ValueError) as err:
        MetadataTable.read(path)
    msg = str(err.value)
    assert str(path) in msg
    assert "row 3" in msg
    assert "sort_window" in msg


def test_bad_yaml_row_error_names_file_and_row(tmp_path):
    path = _yaml(tmp_path, "- file: a.raw.h5\n- file: b.raw.h5\n  order: -1\n")
    with pytest.raises(ValueError) as err:
        MetadataTable.read(path)
    assert str(path) in str(err.value)
    assert "row 2" in str(err.value)


def test_impossible_yaml_date_names_file(tmp_path):
    path = _yaml(tmp_path, "- file: a.raw.h5\n  plating_date: 2024-02-30\n")
    with pytest.raises(ValueError, match="cannot parse YAML") as err:
        MetadataTable.read(path)
    assert str(path) in str(err.value)


def test_row_without_identifier_rejected(tmp_path):
    path = _csv(tmp_path, "file,condition\n,ctrl\n")
    with pytest.raises(ValueError, match="needs 'file' or 'chip_id'") as err:
        MetadataTable.read(path)
    assert "row 2" in str(err.value)


def test_well_without_chip_or_file_rejected(tmp_path):
    path = _csv(tmp_path, "well,condition\n3,ctrl\n")
    with pytest.raises(ValueError, match="needs 'file' or 'chip_id'"):
        MetadataTable.read(path)


def test_bad_well_rejected(tmp_path):
    path = _csv(tmp_path, "chip_id,well\n1,wellX\n")
    with pytest.raises(ValueError, match="stream number"):
        MetadataTable.read(path)


def test_order_must_be_non_negative_int():
    assert RecordingMetadata(order="3").order == 3
    with pytest.raises(ValueError, match="order"):
        RecordingMetadata(order=-1)
    with pytest.raises(ValueError, match="order"):
        RecordingMetadata(order="x")


# ---- stream ids -------------------------------------------------------------------------
@pytest.mark.parametrize("value", ["0", "000", "well000", "well0", 0, "Well000"])
def test_stream_id_forms(value):
    assert normalize_stream_id(value) == "well000"


def test_stream_id_number_above_999():
    assert normalize_stream_id("1234") == "well1234"


# ---- matching and merging ----------------------------------------------------------------
def test_file_match_by_name_relative_path_and_glob(tmp_path):
    path = _csv(tmp_path, (
        "file,condition\n"
        "rec_A.raw.h5,name\n"
        "chip_01/2024-01-19/rec_B.raw.h5,relpath\n"
        "*/rec_C*.raw.h5,glob\n"
    ))
    table = MetadataTable.read(path)
    assert table.lookup(RAW, "well000").condition == "name"
    assert table.lookup("E:/data/chip_01/2024-01-19/rec_B.raw.h5", "well000").condition == "relpath"
    assert table.lookup("E:/x/rec_C1.raw.h5", "well000").condition == "glob"
    assert table.lookup("E:/x/rec_D.raw.h5", "well000").condition is None


def test_file_match_is_case_insensitive_for_windows_paths(tmp_path):
    path = _csv(tmp_path, "file,condition\nREC_A.RAW.H5,ctrl\n")
    table = MetadataTable.read(path)
    assert table.lookup(r"E:\Data\rec_a.raw.h5", "well000").condition == "ctrl"
    # POSIX paths are case-sensitive.
    assert table.lookup("/data/rec_a.raw.h5", "well000").condition is None


def test_backslash_and_slash_interchangeable(tmp_path):
    path = _csv(tmp_path, "file,condition\nchip_01\\2024-01-19\\rec_A.raw.h5,ctrl\n")
    table = MetadataTable.read(path)
    assert table.lookup(RAW, "well000").condition == "ctrl"


def test_file_name_does_not_match_partial_component(tmp_path):
    path = _csv(tmp_path, "file,condition\nrec_A.raw.h5,ctrl\n")
    table = MetadataTable.read(path)
    assert table.lookup("E:/data/xrec_A.raw.h5", "well000").condition is None


def test_chip_rows_need_chip_id(tmp_path):
    path = _csv(tmp_path, "chip_id,condition\n12345,ctrl\n")
    table = MetadataTable.read(path)
    assert table.lookup(RAW, "well000").condition is None
    assert table.lookup(RAW, "well000", chip_id="12345").condition == "ctrl"
    assert table.lookup(RAW, "well000", chip_id="99999").condition is None


def test_chip_well_matches_only_that_well(tmp_path):
    path = _csv(tmp_path, "chip_id,well,condition\n12345,3,ctrl\n")
    table = MetadataTable.read(path)
    assert table.lookup(RAW, "well003", chip_id="12345").condition == "ctrl"
    assert table.lookup(RAW, "well000", chip_id="12345").condition is None


def test_specificity_file_over_chip_well_over_chip(tmp_path):
    path = _csv(tmp_path, (
        "chip_id,well,file,condition,treatment,experiment\n"
        "12345,,,chip,vehicle,\n"
        "12345,3,,chipwell,,exp_well\n"
        "12345,,rec_A.raw.h5,filecond,,\n"
    ))
    table = MetadataTable.read(path)
    # The file row beats chip + well, which beats chip only. Treatment comes from the chip
    # row and experiment from the chip + well row.
    meta = table.lookup(RAW, "well003", chip_id="12345")
    assert meta.condition == "filecond"
    assert meta.treatment == "vehicle"
    assert meta.experiment == "exp_well"
    other = table.lookup("E:/data/rec_B.raw.h5", "well003", chip_id="12345")
    assert other.condition == "chipwell"


def test_chip_well_over_chip_only_without_file_row(tmp_path):
    path = _csv(tmp_path, (
        "chip_id,well,condition,treatment\n"
        "12345,,chip,vehicle\n"
        "12345,3,chipwell,\n"
    ))
    table = MetadataTable.read(path)
    meta = table.lookup(RAW, "well003", chip_id="12345")
    assert meta.condition == "chipwell"
    assert meta.treatment == "vehicle"
    assert table.lookup(RAW, "well001", chip_id="12345").condition == "chip"


def test_fields_merge_from_less_to_more_specific(tmp_path):
    path = _csv(tmp_path, (
        "file,chip_id,condition,treatment,segment_label,order\n"
        ",12345,ctrl,vehicle,base,1\n"
        "rec_A.raw.h5,,,,seg_file,\n"
    ))
    meta = MetadataTable.read(path).lookup(RAW, "well000", chip_id="12345")
    assert meta.condition == "ctrl"
    assert meta.treatment == "vehicle"
    assert meta.segment_label == "seg_file"
    assert meta.order == 1


def test_specific_row_overrides_less_specific_without_error(tmp_path):
    path = _csv(tmp_path, (
        "file,chip_id,condition\n"
        ",12345,ctrl\n"
        "rec_A.raw.h5,,drug\n"
    ))
    assert MetadataTable.read(path).lookup(RAW, "well000", chip_id="12345").condition == "drug"


def test_conflicting_rows_of_same_specificity_raise(tmp_path):
    path = _csv(tmp_path, (
        "file,condition\n"
        "rec_A.raw.h5,ctrl\n"
        "*.raw.h5,drug\n"
    ))
    table = MetadataTable.read(path)
    with pytest.raises(ValueError, match="Conflicting 'condition'") as err:
        table.lookup(RAW, "well000")
    assert "row 2" in str(err.value)
    assert "row 3" in str(err.value)


def test_identical_duplicate_rows_do_not_conflict(tmp_path):
    path = _csv(tmp_path, (
        "file,condition\n"
        "rec_A.raw.h5,ctrl\n"
        "rec_A.raw.h5,ctrl\n"
    ))
    assert MetadataTable.read(path).lookup(RAW, "well000").condition == "ctrl"


def test_no_match_gives_empty_metadata(tmp_path):
    path = _csv(tmp_path, "file,condition\nother.raw.h5,ctrl\n")
    meta = MetadataTable.read(path).lookup(RAW, "well000")
    assert meta == RecordingMetadata()
    assert meta.plating_date is None


# ---- DIV --------------------------------------------------------------------------------
def test_div_counts_days_from_plating():
    meta = RecordingMetadata(plating_date="2024-01-05")
    assert div(meta, "2024-01-19T10:00:00") == 14
    assert div(meta, datetime(2024, 1, 19, 8, 30)) == 14
    assert div(meta, date(2024, 1, 5)) == 0
    assert div(meta, "2024-01-19 10:00:00") == 14


def test_div_missing_values_give_none():
    assert div(RecordingMetadata(), "2024-01-19") is None
    assert div(RecordingMetadata(plating_date="2024-01-05"), None) is None
    assert div(RecordingMetadata(plating_date="2024-01-05"), "") is None


def test_div_before_plating_or_bad_date_raises():
    meta = RecordingMetadata(plating_date="2024-01-05")
    with pytest.raises(ValueError, match="precedes plating"):
        div(meta, "2024-01-01")
    with pytest.raises(ValueError, match="ISO date"):
        div(meta, "19/01/2024")


def test_unmatched_rows_and_recordings_are_logged(tmp_path, caplog):
    path = _csv(tmp_path, (
        "file,chip_id,well,condition\n"
        "rec_A.raw.h5,,,ctrl\n"
        ",chip_99,0,ko\n"  # a chip that is not in the data
    ))
    table = MetadataTable.read(path)
    with caplog.at_level("WARNING", logger="deephys.acquisition.metadata"):
        table.warn_unmatched([(RAW, "well000", None), ("E:/data/other.raw.h5", "well001", None)])
    text = caplog.text
    assert "1 metadata row(s) match no recording" in text and "row 3" in text
    assert "1 of 2 recording(s) have no metadata row" in text and "other.raw.h5" in text
    caplog.clear()
    with caplog.at_level("WARNING", logger="deephys.acquisition.metadata"):
        MetadataTable.read(_csv(tmp_path, "file,condition\nrec_A.raw.h5,ctrl\n", "m2.csv")
                           ).warn_unmatched([(RAW, "well000", None)])
    assert caplog.text == ""
