"""Pytest configuration for the project test suite."""

from __future__ import annotations

import sys
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPO_ROOT / "src"

if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

# REVIEW: Everything below is AI generated (R2 solver fixtures).

import os
import platform
import shutil

import pytest

R2_BINARY = REPO_ROOT / "solver_binaries" / "R2" / "R2.e"


def _r2_unavailable_reason() -> str | None:
    """AI GENERATED FUNCTION - Return why the bundled R2 binary cannot run here, or None if it can.

    The bundled R2.e is a statically linked Linux x86-64 executable.
    """
    if not R2_BINARY.is_file():
        return f"R2 binary not found at {R2_BINARY}"
    if platform.system() != "Linux" or platform.machine() not in ("x86_64", "AMD64"):
        return f"R2 binary is Linux x86-64; this machine is {platform.system()} {platform.machine()}"
    if not os.access(R2_BINARY, os.X_OK):
        return f"R2 binary is not executable: {R2_BINARY}"
    return None


def pytest_collection_modifyitems(config, items):
    """AI GENERATED FUNCTION - Skip tests marked `r2` when the R2 binary cannot run on this machine."""
    reason = _r2_unavailable_reason()
    if reason is None:
        return
    skip = pytest.mark.skip(reason=reason)
    for item in items:
        if "r2" in item.keywords:
            item.add_marker(skip)


@pytest.fixture
def r2_workdir(tmp_path):
    """AI GENERATED FUNCTION - Temporary directory containing a copy of the R2 executable."""
    workdir = tmp_path / "r2_run"
    workdir.mkdir()
    shutil.copy(R2_BINARY, workdir / "R2.e")
    return workdir


@pytest.fixture
def training_workdir(tmp_path):
    """AI GENERATED FUNCTION - Working directory laid out for create_buried_box_training_data.

    Contains r2_storage/R2.e, as the function requires.
    """
    workdir = tmp_path / "training_run"
    (workdir / "r2_storage").mkdir(parents=True)
    shutil.copy(R2_BINARY, workdir / "r2_storage" / "R2.e")
    return workdir
