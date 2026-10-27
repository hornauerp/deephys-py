import importlib.util
import sys
from pathlib import Path

import matplotlib
import pytest

matplotlib.use("Agg")

TESTS = Path(__file__).resolve().parents[1]
for sub in ("ei", "ml"):  # shared synthetic-data helpers
    if str(TESTS / sub) not in sys.path:
        sys.path.append(str(TESTS / sub))


@pytest.fixture(autouse=True)
def close_figures():
    yield
    import matplotlib.pyplot as plt

    plt.close("all")


@pytest.fixture(scope="session")
def celltype_inputs_factory():
    """``_make_inputs`` of the cell-type pipeline tests (loaded by path: the module name is
    shared with other test packages)."""
    spec = importlib.util.spec_from_file_location(
        "celltype_pipeline_tests", TESTS / "celltype" / "test_pipeline.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod._make_inputs
