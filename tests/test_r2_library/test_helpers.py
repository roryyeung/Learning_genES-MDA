from __future__ import annotations

import pytest

from R2_library.helpers import _generate_electrode_sequence, _generate_x_coords


def test_generate_x_coords_builds_boundary_and_survey_nodes() -> None:
    coords = _generate_x_coords(cell_width=1.0, survey_length_nodes=4, num_boundary_nodes=2)

    assert len(coords) == 8
    assert coords[2:6] == [0.0, 1.0, 2.0, 3.0]
    assert coords[0] < coords[1] < 0.0
    assert coords[-2] > coords[-3]


def test_generate_electrode_sequence_pole_pole_uses_infinity_endpoints() -> None:
    sequence = _generate_electrode_sequence(
        "pole-pole", survey_length_nodes=12, num_electrodes=6, boundary_nodes=2
    )

    assert sequence[0] == 1
    assert sequence[-1] == 16
    assert len(sequence) == 6


# AI-generated test function.
@pytest.mark.parametrize("survey_length_nodes, num_electrodes, boundary_nodes", [
    (12, 6, 2),     # round(11/3) = 4 would push the last inner electrode into the padding
    (61, 8, 14),    # tests/r2_test_utils.SMALL_SURVEY
    (400, 25, 14),  # demo 1 (100 m at 0.25 m)
])
def test_generate_electrode_sequence_pole_pole_inner_electrodes_on_survey_nodes(
        survey_length_nodes: int, num_electrodes: int, boundary_nodes: int) -> None:
    sequence = _generate_electrode_sequence("plpl", survey_length_nodes=survey_length_nodes,
                                            num_electrodes=num_electrodes, boundary_nodes=boundary_nodes)
    inner = sequence[1:-1]
    spacing = (survey_length_nodes - 1) // (num_electrodes - 3)

    assert len(sequence) == num_electrodes
    assert inner[0] == boundary_nodes + 1  # first main survey column
    assert all(b - a == spacing for a, b in zip(inner, inner[1:]))
    assert inner[-1] <= boundary_nodes + survey_length_nodes
    assert sequence[0] == 1 and sequence[-1] == survey_length_nodes + 2 * boundary_nodes


# AI-generated test function.
def test_generate_electrode_sequence_pole_pole_demo_columns() -> None:
    # Demo 1: 4.5 m spacing (18 nodes); electrode 2 at column 15 (x = 0 m), electrode 24 at 411 (x = 99 m)
    sequence = _generate_electrode_sequence("plpl", survey_length_nodes=400, num_electrodes=25)

    assert sequence[:3] == [1, 15, 33]
    assert sequence[-2:] == [411, 428]


# AI-generated test function.
def test_generate_electrode_sequence_pole_pole_too_many_electrodes_raises() -> None:
    # 10 survey nodes cannot hold 12 inner electrodes on separate nodes
    with pytest.raises(ValueError, match="survey nodes"):
        _generate_electrode_sequence("plpl", survey_length_nodes=10, num_electrodes=15, boundary_nodes=2)


def test_generate_electrode_sequence_rejects_invalid_length() -> None:
    with pytest.raises(ValueError, match="Length of electrode_sequence"):
        _generate_electrode_sequence([1, 2], survey_length_nodes=12, num_electrodes=3)

# REVIEW: Everything below is AI generated (padding helper tests).

from R2_library.helpers import _boundary_offsets, _pad_x_coords


# AI-generated test function.
def test_boundary_offsets_are_cumulative_and_reach_inf_distance() -> None:
    offsets = _boundary_offsets(inf_distance=1000.0, num_boundary_nodes=14)

    assert len(offsets) == 14
    assert all(b > a for a, b in zip(offsets, offsets[1:]))
    # sum(i**2, i=1..14) = 1015, so the outermost node is 1.015 x inf_distance away
    assert offsets[-1] == pytest.approx(1015.0)


# AI-generated test function.
def test_pad_x_coords_keeps_supplied_nodes_and_adds_padding() -> None:
    survey_x = [0.0, 0.4, 0.9, 1.5, 2.0]  # irregular, as for real electrode positions
    padded = _pad_x_coords(survey_x, num_boundary_nodes=3)

    assert len(padded) == len(survey_x) + 6
    assert padded[3:-3] == survey_x
    assert all(b > a for a, b in zip(padded, padded[1:]))


# AI-generated test function.
def test_pad_x_coords_default_reaches_about_ten_times_survey_span() -> None:
    survey_x = [10.0 + 0.5 * i for i in range(41)]  # 20 m span, not starting at 0
    padded = _pad_x_coords(survey_x)
    span_m = survey_x[-1] - survey_x[0]

    assert survey_x[0] - padded[0] == pytest.approx(10 * span_m, rel=0.02)
    assert padded[-1] - survey_x[-1] == pytest.approx(10 * span_m, rel=0.02)


# AI-generated test function.
def test_generate_x_coords_is_strictly_increasing_and_reaches_ten_survey_lengths() -> None:
    coords = _generate_x_coords(cell_width=0.25, survey_length_nodes=400)
    survey_length_m = 0.25 * 400

    assert len(coords) == 400 + 2 * 14
    assert all(b > a for a, b in zip(coords, coords[1:]))
    assert -coords[0] == pytest.approx(10 * survey_length_m, rel=0.02)
