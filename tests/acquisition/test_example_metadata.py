"""The example metadata tables in docs/examples parse and match as their README describes."""

from pathlib import Path

import pytest

from deephys.acquisition.metadata import MetadataTable

EXAMPLES = Path(__file__).parents[2] / "docs" / "examples"


@pytest.mark.parametrize("name", sorted(p.name for p in EXAMPLES.glob("*.csv")))
def test_example_tables_parse(name):
    assert MetadataTable.read(EXAMPLES / name)


def test_run_example_merges_from_chip_to_file():
    t = MetadataTable.read(EXAMPLES / "metadata_run.csv")
    m = t.lookup("D:/data/250318/10001/Network/000012/data.raw.h5", "well001", "10001")
    assert (m.condition, m.treatment, m.segment_label, m.order) == ("KO", "vehicle", "baseline", 1)
    assert m.sort_window == (0.0, 600.0) and m.analysis_windows == ((0.0, 300.0), (300.0, 600.0))
    assert str(m.plating_date) == "2025-03-04"
    assert t.lookup("D:/data/250318/10001/Network/000014/data.raw.h5", "well000", "10001").condition == "WT"


def test_celltype_examples_carry_their_columns():
    dose = MetadataTable.read(EXAMPLES / "metadata_drug_response.csv")
    m = dose.lookup("D:/data/250401/20001/Network/000031/data.raw.h5", "well000", "20001")
    assert m.extra == {"group": "treated", "dose": "1"}
    labels = MetadataTable.read(EXAMPLES / "metadata_cell_type_labels.csv")
    m = labels.lookup("D:/data/250401/30001/Network/000070/data.raw.h5", "well002", "30001")
    assert m.extra == {"cell_type": "pure I"}
