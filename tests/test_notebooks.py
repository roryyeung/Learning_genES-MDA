"""Run each teaching notebook from top to bottom and check that no cell fails.

The notebooks are executed in memory with the `esmda-learn` kernel, with
notebooks/ as the working directory (as when Rory opens them). The files on
disk are not changed.
"""
import time
from pathlib import Path

import nbformat
import pytest
from nbclient import NotebookClient

from ert import notebook05

NOTEBOOK_DIR = Path(__file__).resolve().parents[1] / "notebooks"

NOTEBOOKS = [
    "01_ESMDA_Foundations",
    "02_Case1_Reverse_Flow_Routing",
    "03_Case2_Hydraulic_Conductivity",
    "04_Case3_Contaminant_Release",
]


def run_notebook(name, timeout_s):
    """AI GENERATED FUNCTION - Execute notebooks/<name>.ipynb in memory; return the wall time (s). Raises if a cell fails."""
    path = NOTEBOOK_DIR / f"{name}.ipynb"
    notebook = nbformat.read(path, as_version=4)
    client = NotebookClient(notebook, kernel_name="esmda-learn", timeout=timeout_s,
                            resources={"metadata": {"path": str(NOTEBOOK_DIR)}})
    start = time.perf_counter()
    client.execute()   # raises CellExecutionError if any cell fails
    return time.perf_counter() - start


# AI-generated test function.
@pytest.mark.slow
@pytest.mark.parametrize("name", NOTEBOOKS)
def test_notebook_runs(name):
    run_notebook(name, timeout_s=600)


# AI-generated test function.
@pytest.mark.slow
@pytest.mark.r2
def test_notebook_05_runs():
    # Runs R2. With the cache warm (notebooks/05b_run_r2_box_ensembles.py run once) it takes minutes;
    # with a cold cache the box case alone takes hours, so the test is skipped until the cache is filled.
    if not notebook05.cache_is_filled():
        pytest.skip("notebook 05's R2 cache is empty (a cold fill takes about 4.3 h): "
                    "run notebooks/05b_run_r2_box_ensembles.py first")
    seconds = run_notebook("05_ERT_ESMDA_Pixel_and_Lens", timeout_s=3600)
    print(f"\nnotebook 05: {seconds / 60:.1f} min")
    assert seconds < 900, "a warm run must take under 15 min: is the R2 cache filled?"


# AI-generated test function.
def test_notebook_05_is_skipped_when_the_r2_cache_is_empty(monkeypatch, tmp_path):
    monkeypatch.setattr(notebook05, "DONE_FILE", tmp_path / "fill_cache_done.txt")   # an empty cache
    with pytest.raises(pytest.skip.Exception, match="05b_run_r2_box_ensembles"):
        test_notebook_05_runs()
