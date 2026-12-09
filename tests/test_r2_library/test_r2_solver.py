"""AI-generated solver tests: run R2 and compare with analytic results and a stored reference case.

REVIEW: This whole file is AI generated.

Each case uses the small pole-pole survey in r2_test_utils (61 x 21 main nodes, 8 electrodes),
which R2 solves in about 0.3 s.
"""

from __future__ import annotations

import shutil
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from R2_library.box_model import create_buried_box
from R2_library.generators import generate2DSurvey
from R2_library.utilities import R2Error, read_pseudosection_from_file, run_r2
from r2_test_utils import (
    REFERENCE_DIR,
    REFERENCE_FILES,
    SMALL_SURVEY,
    add_box_regions,
    analytic_transfer_resistance,
    build_reference_case,
    make_plpl_survey,
    plpl_protocol,
    prepare_workdir,
    read_forward_model,
    read_r2_forward,
    write_protocol,
    write_res_dat,
)

pytestmark = pytest.mark.r2

R2_SENTINEL = -100000.0  # R2 manual: apparent resistivity written when |geometric factor| < 1e-10
# Dipole-dipole on the small mesh: measured 0.017% worst case vs analytic (2026-11-25); 0.1% leaves margin.
RTOL_DD = 1e-3


def _run(directory: Path, survey, protocol: pd.DataFrame) -> pd.DataFrame:
    """AI GENERATED FUNCTION - Write inputs, run R2 with checks, and return R2_forward.dat."""
    prepare_workdir(directory, survey, protocol)
    run_r2(directory, expected_measurements=len(protocol))
    return read_r2_forward(directory / "R2_forward.dat")


# ---------------------------------------------------------------- analytic half-space

# AI-generated test function.
def test_homogeneous_half_space_matches_analytic(tmp_path: Path) -> None:
    survey = make_plpl_survey(100.0)
    protocol = plpl_protocol(survey.num_electrodes)
    forward = _run(tmp_path, survey, protocol)

    assert len(forward) == len(protocol)
    # Measured 0.24% worst case on this mesh (2026-11-25); 0.5% leaves margin.
    np.testing.assert_allclose(forward["apparent_res"], 100.0, rtol=5e-3)
    np.testing.assert_allclose(forward["transfer_resistance"],
                               analytic_transfer_resistance(survey, forward, 100.0), rtol=5e-3)


# AI-generated test function.
def test_pseudosection_reader_parses_real_r2_output(tmp_path: Path) -> None:
    survey = make_plpl_survey(100.0)
    protocol = plpl_protocol(survey.num_electrodes)
    _run(tmp_path, survey, protocol)

    frame = read_pseudosection_from_file(tmp_path / "R2_forward.dat", mode="plpl", plot=False)

    assert len(frame) == len(protocol)
    assert frame["calc_apparent_res"].between(99.0, 101.0).all()
    assert (frame["depth_index"] < 0).all()


# ---------------------------------------------------------------- physics checks

# AI-generated test function.
def test_scaling_resistivity_scales_outputs(tmp_path: Path) -> None:
    def model(rho_bg):
        survey = make_plpl_survey(rho_bg)
        add_box_regions(survey, col_range=(30, 40), row_range=(3, 8), rho_ohm_m=10 * rho_bg)
        return survey

    protocol = plpl_protocol(SMALL_SURVEY["num_electrodes"])
    low = _run(tmp_path / "low", model(100.0), protocol)
    high = _run(tmp_path / "high", model(1000.0), protocol)

    np.testing.assert_allclose(high["transfer_resistance"], 10 * low["transfer_resistance"], rtol=1e-6)
    np.testing.assert_allclose(high["apparent_res"], 10 * low["apparent_res"], rtol=1e-5)


# AI-generated test function.
@pytest.mark.parametrize("with_box", [False, True])
def test_reciprocity_swapping_current_and_potential_pairs(tmp_path: Path, with_box: bool) -> None:
    survey = make_plpl_survey(100.0)
    if with_box:
        add_box_regions(survey, col_range=(30, 40), row_range=(3, 8), rho_ohm_m=1000.0)
    normal = plpl_protocol(survey.num_electrodes)
    cols = list(normal.columns)  # written as elec1 (P+), elec2 (P-), elec3 (C+), elec4 (C-)
    reciprocal = normal[[cols[2], cols[3], cols[0], cols[1]]].set_axis(cols, axis=1)
    both = pd.concat([normal, reciprocal], ignore_index=True)

    forward = _run(tmp_path, survey, both)
    n = len(normal)

    # Not exact: measured 0.16% worst case (2026-11-25), likely because singularity removal
    # mixes an analytic primary field with the numerical secondary field. 0.5% leaves margin.
    np.testing.assert_allclose(forward["transfer_resistance"].iloc[n:].to_numpy(),
                               forward["transfer_resistance"].iloc[:n].to_numpy(), rtol=5e-3)


# AI-generated test function.
def test_resistive_box_changes_the_data(tmp_path: Path) -> None:
    protocol = plpl_protocol(SMALL_SURVEY["num_electrodes"])
    background = _run(tmp_path / "bg", make_plpl_survey(100.0), protocol)
    survey = make_plpl_survey(100.0)
    add_box_regions(survey, col_range=(30, 40), row_range=(3, 8), rho_ohm_m=1000.0)
    boxed = _run(tmp_path / "box", survey, protocol)

    change = boxed["apparent_res"] / background["apparent_res"] - 1
    # Pole-pole sensitivity can be negative, so individual values may fall; the anomaly must be visible.
    assert change.abs().max() > 0.05
    assert change.mean() > 0


# AI-generated test function.
def test_no_sentinel_apparent_resistivities(tmp_path: Path) -> None:
    survey = make_plpl_survey(100.0)
    add_box_regions(survey, col_range=(30, 40), row_range=(3, 8), rho_ohm_m=1000.0)
    forward = _run(tmp_path, survey, plpl_protocol(survey.num_electrodes))

    assert not np.isclose(forward["apparent_res"], R2_SENTINEL).any()
    assert (forward["apparent_res"] > 0).all()


# ---------------------------------------------------------------- res.dat round trip

# AI-generated test function.
def test_res_dat_round_trip_and_element_order(tmp_path: Path) -> None:
    protocol = plpl_protocol(SMALL_SURVEY["num_electrodes"])
    # 1. uniform run gives forward_model.dat with element centroids (z negative, R2 sign convention)
    _run(tmp_path / "uniform", make_plpl_survey(100.0), protocol)
    uniform = read_forward_model(tmp_path / "uniform" / "forward_model.dat")
    assert (uniform["z"] < 0).all()

    # 2. element order is down each column, then left to right (create_region docstring)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        survey = generate2DSurvey(electrode_sequence="plpl", **SMALL_SURVEY)
    assert len(uniform) == (survey.numnp_x - 1) * (survey.numnp_z - 1)
    first_column = uniform.iloc[: survey.numnp_z - 1]
    assert first_column["x"].nunique() == 1
    assert first_column["z"].is_monotonic_decreasing

    # 3. write a res.dat with a box, as the training generator does; R2 must echo it unchanged
    boxed = create_buried_box(uniform.copy(), x_start=5.0, x_end=8.0, z_start=-1.0, z_end=-2.5,
                              box_resistivity=1000.0)
    workdir = tmp_path / "boxed"
    survey.import_res_file("res.dat")
    prepare_workdir(workdir, survey, protocol)
    write_res_dat(workdir, boxed)
    run_r2(workdir, expected_measurements=len(protocol))
    echoed = read_forward_model(workdir / "forward_model.dat")

    np.testing.assert_allclose(echoed[["x", "z"]], boxed[["x", "z"]], rtol=1e-4)
    np.testing.assert_allclose(echoed["resis"], boxed["resis"], rtol=1e-4)
    assert (echoed["resis"] == 1000.0).sum() == (boxed["resis"] == 1000.0).sum() > 0


# ---------------------------------------------------------------- stored reference case

# AI-generated test function.
def test_reference_inputs_match_current_generator(tmp_path: Path) -> None:
    # Fails when the generator changes the mesh, electrodes or file format. If the change is
    # intended, regenerate with: python tests/fixtures/r2/make_reference.py
    build_reference_case(tmp_path)

    for name in REFERENCE_FILES:
        assert (tmp_path / name).read_text() == (REFERENCE_DIR / name).read_text(), name


# AI-generated test function.
def test_reference_output_matches_stored_r2_forward(tmp_path: Path, r2_workdir: Path) -> None:
    # Runs the stored inputs (not the generator), so this isolates changes in the R2 binary.
    for name in REFERENCE_FILES:
        shutil.copy(REFERENCE_DIR / name, r2_workdir / name)
    expected = read_r2_forward(REFERENCE_DIR / "R2_forward.dat")

    run_r2(r2_workdir, expected_measurements=len(expected))
    actual = read_r2_forward(r2_workdir / "R2_forward.dat")

    pd.testing.assert_frame_equal(actual[["j", "e1", "e2", "e3", "e4"]], expected[["j", "e1", "e2", "e3", "e4"]])
    np.testing.assert_allclose(actual["transfer_resistance"], expected["transfer_resistance"], rtol=1e-6)
    np.testing.assert_allclose(actual["apparent_res"], expected["apparent_res"], rtol=1e-6)


# ---------------------------------------------------------------- topography (demo 4)

# AI-generated test function.
def test_topography_invalidates_r2_apparent_resistivity(tmp_path: Path) -> None:
    # R2 manual: apparent resistivities assume flat topography at z=0 and infinite boundaries.
    # Demo 4 (Warden embankment) has topography, so its targets must not be R2's apparent
    # resistivities. A geometric factor from a uniform run on the same mesh corrects this.
    n = SMALL_SURVEY["survey_length_nodes"]
    embankment_m = [2.0 * max(0.0, 1 - abs(i - 30) / 15) for i in range(n)]
    protocol = plpl_protocol(SMALL_SURVEY["num_electrodes"])

    uniform = _run(tmp_path / "u100", make_plpl_survey(100.0, topography=embankment_m), protocol)
    other = _run(tmp_path / "u50", make_plpl_survey(50.0, topography=embankment_m), protocol)

    # Measured up to 60% error on this 2 m embankment (2026-11-25).
    assert (uniform["apparent_res"] / 100.0 - 1).abs().max() > 0.2
    geometric_factor = 100.0 / uniform["transfer_resistance"]
    np.testing.assert_allclose(geometric_factor * other["transfer_resistance"], 50.0, rtol=1e-5)


# AI-generated test function.
def test_dipole_dipole_electrode_x_m_matches_analytic(tmp_path: Path) -> None:
    # 8 electrodes every 1 m from 2 m to 9 m on the flat 0.25 m test mesh, given in metres
    electrode_x_m = [2.0 + i for i in range(SMALL_SURVEY["num_electrodes"])]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        survey = generate2DSurvey(electrode_x_m=electrode_x_m, **SMALL_SURVEY)
    survey.create_region(1, (survey.numnp_x - 1) * (survey.numnp_z - 1), 100.0)
    # Dipole-dipole, R2 order elec1=M (P+), elec2=N (P-), elec3=A (C+), elec4=B (C-)
    protocol = pd.DataFrame([[3, 4, 2, 1], [4, 5, 2, 1], [5, 6, 2, 1], [6, 7, 5, 4], [7, 8, 5, 4]],
                            columns=["M", "N", "A", "B"])
    forward = _run(tmp_path, survey, protocol)

    # Analytic half-space from the electrode positions the caller gave (not from the mesh)
    x = dict(enumerate(electrode_x_m, start=1))
    m, n, a, b = (protocol[c].map(x).to_numpy() for c in ("M", "N", "A", "B"))
    expected = 100.0 / (2 * np.pi) * ((1 / abs(a - m) - 1 / abs(b - m)) - (1 / abs(a - n) - 1 / abs(b - n)))
    assert (forward["transfer_resistance"] > 0).all()
    np.testing.assert_allclose(forward["transfer_resistance"], expected, rtol=RTOL_DD)
    np.testing.assert_allclose(forward["apparent_res"], 100.0, rtol=RTOL_DD)
