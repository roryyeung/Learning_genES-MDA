"""AI-generated helpers shared by the R2 test suite.

REVIEW: This whole module is AI generated.

These helpers build small, fast R2 test cases and read R2 files. They live in
`tests/` (not `src/`) because the protocol / res.dat writers are currently inline
code in `box_model.py` and notebook 001. If shared writer helpers are later added
to `R2_library`, these test copies should be replaced by calls to them.
"""

from __future__ import annotations

import contextlib
import io
import os
import shutil
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from R2_library.generators import create_protocol_file, generate2DSurvey

REPO_ROOT = Path(__file__).resolve().parents[1]
R2_BINARY = REPO_ROOT / "solver_binaries" / "R2" / "R2.e"
REFERENCE_DIR = Path(__file__).resolve().parent / "fixtures" / "r2" / "plpl_small"

# Small pole-pole test survey: 61 x 21 main nodes (15 m x 5 m at 0.25 m), 8 electrodes.
# R2 runs in about 0.3 s on this mesh.
SMALL_SURVEY = dict(survey_length_nodes=61, survey_depth_nodes=21, num_electrodes=8,
                    cell_width=0.25, cell_depth=0.25)


def make_plpl_survey(rho_ohm_m: float = 100.0, **overrides):
    """AI GENERATED FUNCTION - Build the small pole-pole survey with a uniform resistivity region.

    Returns:
    - Survey2dStructuredMesh with one region covering all elements.
    """
    params = {**SMALL_SURVEY, **overrides}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        survey = generate2DSurvey(electrode_sequence="plpl", **params)
    survey.create_region(1, num_elements(survey), rho_ohm_m)
    return survey


def num_elements(survey) -> int:
    """AI GENERATED FUNCTION - Number of elements in a structured quadrilateral mesh, (numnp_x-1)*(numnp_z-1)."""
    return (survey.numnp_x - 1) * (survey.numnp_z - 1)


def element_number(survey, column: int, row: int) -> int:
    """AI GENERATED FUNCTION - Element number for a 1-based (column, row) of elements.

    Follows the numbering documented in Survey2dStructuredMesh.create_region:
    elements are numbered down each column first, then left to right.
    """
    return (column - 1) * (survey.numnp_z - 1) + row


def add_box_regions(survey, col_range: tuple[int, int], row_range: tuple[int, int], rho_ohm_m: float) -> None:
    """AI GENERATED FUNCTION - Add one region per element column to set a rectangular box of elements.

    Parameters:
    - col_range, row_range: inclusive 1-based element column / row ranges.
    """
    for col in range(col_range[0], col_range[1] + 1):
        survey.create_region(element_number(survey, col, row_range[0]),
                             element_number(survey, col, row_range[1]), rho_ohm_m)


def plpl_protocol(num_electrodes: int) -> pd.DataFrame:
    """AI GENERATED FUNCTION - create_protocol_file for pole-pole, with its debug prints suppressed."""
    with contextlib.redirect_stdout(io.StringIO()):
        return create_protocol_file(num_electrodes, mode="plpl")


def write_protocol(directory, protocol: pd.DataFrame) -> Path:
    """AI GENERATED FUNCTION - Write protocol.dat the same way as box_model.create_buried_box_training_data.

    Line 1 is num_ind_meas, then `j elec1 elec2 elec3 elec4` per measurement (R2 manual section 9).
    Column order is the DataFrame column order.
    """
    path = Path(directory) / "protocol.dat"
    with open(path, "w", encoding="utf-8") as f:
        f.write(f"{protocol.shape[0]}\n")
    protocol.to_csv(path, index=True, header=False, mode="a", sep=" ")
    return path


def write_res_dat(directory, forward_model: pd.DataFrame, file_name: str = "res.dat") -> Path:
    """AI GENERATED FUNCTION - Write a res.dat file the same way as box_model.create_buried_box_training_data.

    Columns: x, z, resis, log10(resis). R2 reads the rows in element order.
    """
    path = Path(directory) / file_name
    with open(path, "w") as f:
        for _, line in forward_model.iterrows():
            f.write(f"   {line.x:.5E}   {line.z:.5E}   {line.resis:.5E}   {line['log10(resis)']:.5E}\n")
    return path


def read_forward_model(path) -> pd.DataFrame:
    """AI GENERATED FUNCTION - Read forward_model.dat / res.dat as columns x, z, resis, log10(resis).

    Note the R2 sign convention: z is written as negative depth in output .dat files.
    """
    return pd.read_csv(path, header=None, sep=r"\s+", names=["x", "z", "resis", "log10(resis)"])


def read_r2_forward(path) -> pd.DataFrame:
    """AI GENERATED FUNCTION - Read R2_forward.dat as j, elec1..elec4, transfer_resistance, apparent_res."""
    return pd.read_csv(path, skiprows=1, header=None, sep=r"\s+",
                       names=["j", "e1", "e2", "e3", "e4", "transfer_resistance", "apparent_res"])


def prepare_workdir(directory, survey, protocol: pd.DataFrame) -> Path:
    """AI GENERATED FUNCTION - Copy the R2 binary and write R2.in + protocol.dat into a directory."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    shutil.copy(R2_BINARY, directory / "R2.e")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        survey.write_to_file(os.fspath(directory))
    write_protocol(directory, protocol)
    return directory


def electrode_x_m(survey) -> dict[int, float]:
    """AI GENERATED FUNCTION - Map electrode number to x coordinate (m) for surface electrodes."""
    return {num: float(survey.x_coords[x_idx - 1]) for num, x_idx, _ in survey.electrodes}


def analytic_transfer_resistance(survey, forward: pd.DataFrame, rho_ohm_m: float) -> np.ndarray:
    """AI GENERATED FUNCTION - Homogeneous half-space transfer resistance for surface electrodes.

    R = rho / (2 pi) * [(1/AM - 1/BM) - (1/AN - 1/BN)], with R2's electrode order
    elec1 = M (P+), elec2 = N (P-), elec3 = A (C+), elec4 = B (C-) (R2 manual section 9).
    Remote electrodes are included at their finite mesh positions.
    """
    xe = electrode_x_m(survey)
    m, n, a, b = (forward[c].map(xe).to_numpy() for c in ("e1", "e2", "e3", "e4"))

    def inv(p, q):
        return 1.0 / np.abs(p - q)

    return rho_ohm_m / (2 * np.pi) * ((inv(a, m) - inv(b, m)) - (inv(a, n) - inv(b, n)))


def parse_r2_in(path) -> dict:
    """AI GENERATED FUNCTION - Parse an R2.in written for mesh_type 4, forward mode, into its fields.

    Reads tokens in the order given in the R2 manual section 8 (Lines 1-6, 11-13, 25-29).
    Text after "<<" on a line is a comment and is ignored.
    """
    lines = Path(path).read_text().splitlines()
    title = lines[0]
    tokens: list[str] = []
    for line in lines[1:]:
        tokens.extend(line.split("<<")[0].split())
    it = iter(tokens)

    def take(k, cast=float):
        return [cast(next(it)) for _ in range(k)]

    out = {"title": title}
    out["job_type"], out["mesh_type"] = take(2, int)
    out["flux_type"] = take(1)[0]
    out["singular_type"], out["res_matrix"] = take(2, int)
    out["numnp_x"], out["numnp_z"] = take(2, int)
    out["x"] = take(out["numnp_x"])
    out["topo"] = take(out["numnp_x"])
    out["z"] = take(out["numnp_z"])
    out["num_regions"] = take(1, int)[0]
    if out["num_regions"] == 0:
        out["file_name"] = next(it)
        out["regions"] = []
    else:
        out["regions"] = [(int(next(it)), int(next(it)), float(next(it))) for _ in range(out["num_regions"])]
    out["num_poly"] = take(1, int)[0]
    out["poly"] = [take(2) for _ in range(out["num_poly"])]
    out["num_electrodes"] = take(1, int)[0]
    out["electrodes"] = [tuple(take(3, int)) for _ in range(out["num_electrodes"])]
    out["leftover_tokens"] = list(it)
    return out


# Reference case: small pole-pole survey with a resistive box, stored in tests/fixtures/r2/plpl_small/.
REFERENCE_BOX = dict(col_range=(30, 40), row_range=(3, 8), rho_ohm_m=1000.0)
REFERENCE_BACKGROUND_OHM_M = 100.0
REFERENCE_FILES = ("R2.in", "protocol.dat")


def build_reference_case(directory):
    """AI GENERATED FUNCTION - Write the reference case inputs (R2.in, protocol.dat, R2.e) to a directory.

    Small pole-pole survey (SMALL_SURVEY), 100 ohm.m background with a 1000 ohm.m box of
    elements (columns 30-40, rows 3-8). Used by tests/fixtures/r2/make_reference.py and
    test_r2_solver.py, so both always build the same case.

    Returns:
    - (survey, protocol)
    """
    survey = make_plpl_survey(REFERENCE_BACKGROUND_OHM_M)
    add_box_regions(survey, **REFERENCE_BOX)
    protocol = plpl_protocol(survey.num_electrodes)
    prepare_workdir(directory, survey, protocol)
    return survey, protocol
