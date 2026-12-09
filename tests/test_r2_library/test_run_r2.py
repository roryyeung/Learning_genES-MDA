"""AI-generated tests for R2_library.utilities.run_r2 (the R2 solver runner).

REVIEW: This whole file is AI generated.

These run the real R2 binary on deliberately broken inputs. R2 v5.00 returns exit
code 0 on FATAL input errors, so run_r2 must detect failure from R2.out instead.
"""

from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

from R2_library.utilities import R2Error, run_r2
from r2_test_utils import make_plpl_survey, plpl_protocol, prepare_workdir

pytestmark = pytest.mark.r2


def _good_case(directory: Path):
    """AI GENERATED FUNCTION - Write a valid small pole-pole case and return its protocol."""
    protocol = plpl_protocol(8)
    prepare_workdir(directory, make_plpl_survey(100.0), protocol)
    return protocol


# AI-generated test function.
def test_run_r2_succeeds_on_valid_input(r2_workdir: Path) -> None:
    protocol = _good_case(r2_workdir)

    result = run_r2(r2_workdir, expected_measurements=len(protocol))

    assert result.returncode == 0
    assert (r2_workdir / "R2_forward.dat").exists()
    assert "ended normally" in (r2_workdir / "R2.out").read_text()


# AI-generated test function.
def test_r2_exits_zero_on_fatal_error(r2_workdir: Path) -> None:
    # Documents the R2 behaviour that run_r2 exists to handle.
    _good_case(r2_workdir)
    (r2_workdir / "protocol.dat").unlink()

    result = subprocess.run(["./R2.e"], cwd=r2_workdir, capture_output=True, text=True)

    assert result.returncode == 0
    assert "FATAL" in result.stdout


# AI-generated test function.
def test_run_r2_raises_on_missing_protocol(r2_workdir: Path) -> None:
    _good_case(r2_workdir)
    (r2_workdir / "protocol.dat").unlink()

    with pytest.raises(R2Error, match="FATAL"):
        run_r2(r2_workdir)


# AI-generated test function.
def test_run_r2_raises_on_invalid_electrode_in_protocol(r2_workdir: Path) -> None:
    protocol = _good_case(r2_workdir)
    path = r2_workdir / "protocol.dat"
    lines = path.read_text().splitlines()
    lines[0] = str(len(protocol) + 1)
    lines.append("99 1 2 30 8")  # electrode 30 does not exist
    path.write_text("\n".join(lines) + "\n")

    with pytest.raises(R2Error, match="FATAL"):
        run_r2(r2_workdir)


# AI-generated test function.
def test_run_r2_raises_on_fortran_read_crash(r2_workdir: Path) -> None:
    _good_case(r2_workdir)
    r2_in = r2_workdir / "R2.in"
    r2_in.write_text(r2_in.read_text().replace("8 << num_electrodes", "9 << num_electrodes"))

    with pytest.raises(R2Error, match="exit code"):
        run_r2(r2_workdir)


# AI-generated test function.
def test_run_r2_raises_on_unexpected_measurement_count(r2_workdir: Path) -> None:
    protocol = _good_case(r2_workdir)

    with pytest.raises(R2Error, match="expected"):
        run_r2(r2_workdir, expected_measurements=len(protocol) + 1)


# AI-generated test function.
def test_run_r2_clears_stale_output_before_running(r2_workdir: Path) -> None:
    _good_case(r2_workdir)
    run_r2(r2_workdir)
    (r2_workdir / "protocol.dat").unlink()  # next run fails, leaving no new R2_forward.dat

    with pytest.raises(R2Error):
        run_r2(r2_workdir)
    assert not (r2_workdir / "R2_forward.dat").exists()


# AI-generated test function.
def test_run_r2_raises_when_executable_missing(tmp_path: Path) -> None:
    with pytest.raises(R2Error, match="not found"):
        run_r2(tmp_path)
