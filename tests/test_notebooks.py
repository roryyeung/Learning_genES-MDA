"""Run each teaching notebook from top to bottom and check that no cell fails.

The notebooks are executed in memory with the `esmda-learn` kernel, with
notebooks/ as the working directory (as when Rory opens them). The files on
disk are not changed.
"""
from pathlib import Path

import nbformat
import pytest
from nbclient import NotebookClient

NOTEBOOK_DIR = Path(__file__).resolve().parents[1] / "notebooks"

# Later tasks add their notebook names here.
NOTEBOOKS = [
    "01_ESMDA_Foundations",
    "02_Case1_Reverse_Flow_Routing",
    "03_Case2_Hydraulic_Conductivity",
    "04_Case3_Contaminant_Release",
]


# AI-generated test function.
@pytest.mark.slow
@pytest.mark.parametrize("name", NOTEBOOKS)
def test_notebook_runs(name):
    path = NOTEBOOK_DIR / f"{name}.ipynb"
    notebook = nbformat.read(path, as_version=4)
    client = NotebookClient(notebook, kernel_name="esmda-learn", timeout=600,
                            resources={"metadata": {"path": str(NOTEBOOK_DIR)}})
    client.execute()   # raises CellExecutionError if any cell fails
