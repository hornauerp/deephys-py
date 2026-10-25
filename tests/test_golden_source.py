"""The golden files must come from the tagged MATLAB reference and be readable."""

import json

import pytest

from golden_io import GOLDEN, load_case

REFERENCE_TAG = "parity-ref-2026-10"

pytestmark = pytest.mark.golden


def _source():
    path = GOLDEN / "SOURCE.json"
    if not path.exists():
        pytest.skip("golden files not exported")
    return json.loads(path.read_text(encoding="utf-8"))


def test_golden_files_come_from_reference_tag():
    # A MATLAB fix during the port moves the tag; regenerate the export and mirror the fix.
    assert _source()["deephys_describe"] == REFERENCE_TAG


def test_every_case_loads():
    cases = _source()["cases"]
    assert cases
    for entry in cases:
        function, case = entry.split("/", 1) if isinstance(entry, str) else (
            entry["function"], entry["case"])
        c = load_case(function, case)
        assert c.outputs, f"{function}/{case} has no outputs"
