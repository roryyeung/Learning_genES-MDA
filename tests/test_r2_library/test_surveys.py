"""AI-generated tests for Survey2dStructuredMesh.write_to_file against the R2 manual (no R2 run).

REVIEW: This whole file is AI generated.
"""

from __future__ import annotations

import warnings
from pathlib import Path

import pytest

from R2_library.surveys import Survey2dStructuredMesh
from r2_test_utils import add_box_regions, make_plpl_survey, num_elements, parse_r2_in


def _write(survey, tmp_path: Path) -> Path:
    """AI GENERATED FUNCTION - Write R2.in with warnings silenced and return its path."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        survey.write_to_file(str(tmp_path))
    return tmp_path / "R2.in"


# AI-generated test function.
def test_r2_in_fields_match_manual_line_by_line(tmp_path: Path) -> None:
    survey = make_plpl_survey(100.0)
    fields = parse_r2_in(_write(survey, tmp_path))

    # Line 2: forward job, regular quadrilateral mesh, 3D current flow
    assert (fields["job_type"], fields["mesh_type"], fields["flux_type"]) == (0, 4, 3.0)
    assert fields["singular_type"] == 1 and fields["res_matrix"] == 0
    # Lines 3-6
    assert (fields["numnp_x"], fields["numnp_z"]) == (survey.numnp_x, survey.numnp_z)
    assert fields["x"] == pytest.approx(survey.x_coords, abs=1e-3)
    assert fields["z"][0] == 0.0
    assert all(b > a for a, b in zip(fields["z"], fields["z"][1:]))
    assert len(fields["topo"]) == survey.numnp_x
    # Lines 27-29: electrodes as (number, column, row)
    assert fields["num_electrodes"] == survey.num_electrodes == len(fields["electrodes"])
    assert [e[0] for e in fields["electrodes"]] == list(range(1, survey.num_electrodes + 1))
    assert all(1 <= col <= survey.numnp_x and row == 1 for _, col, row in fields["electrodes"])
    assert fields["leftover_tokens"] == []


# AI-generated test function.
def test_line_2_is_a_single_record_of_five_values(tmp_path: Path) -> None:
    lines = _write(make_plpl_survey(), tmp_path).read_text().splitlines()
    data_lines = [line for line in lines[1:] if line.strip()]

    assert len(data_lines[0].split()) == 5


# AI-generated test function.
def test_comments_only_follow_values_on_a_line(tmp_path: Path) -> None:
    # R2 manual section 14: a "<<" comment on its own line makes R2 crash
    for line in _write(make_plpl_survey(), tmp_path).read_text().splitlines():
        if "<<" in line:
            assert line.split("<<")[0].strip(), f"comment without values: {line!r}"


# AI-generated test function.
def test_regions_cover_every_element(tmp_path: Path) -> None:
    survey = make_plpl_survey(100.0)
    add_box_regions(survey, col_range=(20, 30), row_range=(2, 6), rho_ohm_m=1000.0)
    fields = parse_r2_in(_write(survey, tmp_path))

    covered = set()
    for start, end, value in fields["regions"]:
        assert 1 <= start <= end <= num_elements(survey)
        assert value > 0
        covered.update(range(start, end + 1))
    assert covered == set(range(1, num_elements(survey) + 1))


# AI-generated test function.
def test_res_file_name_is_written_when_no_regions(tmp_path: Path) -> None:
    survey = Survey2dStructuredMesh(4, 3, 1)
    survey.set_x_coords([0.0, 1.0, 2.0, 3.0])
    survey.set_z_coords([0.0, 1.0, 2.0])
    survey.add_electrode(1, 2, 1)
    survey.import_res_file("res.dat")
    fields = parse_r2_in(_write(survey, tmp_path))

    assert fields["num_regions"] == 0
    assert fields["file_name"] == "res.dat"


# AI-generated test function.
def test_res_file_name_longer_than_15_characters_is_rejected() -> None:
    # R2 manual Line 12: file_name is at most 15 characters
    survey = Survey2dStructuredMesh(4, 3, 1)
    with pytest.raises(ValueError, match="15 characters"):
        survey.import_res_file("a_very_long_name.dat")


# AI-generated test function.
def test_write_without_regions_raises(tmp_path: Path) -> None:
    survey = Survey2dStructuredMesh(4, 3, 1)
    survey.set_x_coords([0.0, 1.0, 2.0, 3.0])
    survey.set_z_coords([0.0, 1.0, 2.0])
    with pytest.raises(ValueError, match="num_regions not set"):
        _write(survey, tmp_path)
