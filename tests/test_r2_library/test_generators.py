"""AI-generated tests for R2_library.generators (survey and protocol generation, no R2 run).

REVIEW: This whole file is AI generated.
"""

from __future__ import annotations

import warnings

import numpy as np
import pytest

from R2_library.generators import generate2DSurvey
from r2_test_utils import SMALL_SURVEY, plpl_protocol

NUM_X_BOUNDARY = 14
NUM_Z_BOUNDARY = 8


def _survey(**kwargs):
    """AI GENERATED FUNCTION - generate2DSurvey with the small test survey and warnings silenced."""
    params = {**SMALL_SURVEY, "electrode_sequence": "plpl", **kwargs}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return generate2DSurvey(**params)


# ---------------------------------------------------------------- mesh coordinates

# AI-generated test function.
def test_default_mesh_has_padding_and_strictly_increasing_coordinates() -> None:
    survey = _survey()

    assert survey.numnp_x == SMALL_SURVEY["survey_length_nodes"] + 2 * NUM_X_BOUNDARY
    assert survey.numnp_z == SMALL_SURVEY["survey_depth_nodes"] + NUM_Z_BOUNDARY
    assert len(survey.x_coords) == survey.numnp_x
    assert len(survey.z_coords) == survey.numnp_z
    assert np.all(np.diff(survey.x_coords) > 0)
    assert np.all(np.diff(survey.z_coords) > 0)
    # R2 manual Line 6: zz(1) is zero and zz holds positive depths
    assert survey.z_coords[0] == 0


# AI-generated test function.
def test_supplied_x_coords_are_padded_and_kept() -> None:
    n = SMALL_SURVEY["survey_length_nodes"]
    x_m = [0.3 * i + 0.01 * (i % 3) for i in range(n)]  # irregular spacing
    survey = _survey(x_coords=x_m)

    assert survey.x_coords[NUM_X_BOUNDARY:NUM_X_BOUNDARY + n] == pytest.approx(x_m)
    assert np.all(np.diff(survey.x_coords) > 0)


# AI-generated test function.
def test_supplied_z_coords_are_kept_and_padded_below() -> None:
    d = SMALL_SURVEY["survey_depth_nodes"]
    z_m = [round(0.49 * i, 3) for i in range(d)]
    survey = _survey(z_coords=z_m)

    assert survey.z_coords[:d] == pytest.approx(z_m)
    assert len(survey.z_coords) == d + NUM_Z_BOUNDARY
    assert np.all(np.diff(survey.z_coords) > 0)


# AI-generated test function.
@pytest.mark.parametrize("coord", ["x_coords", "z_coords"])
def test_supplied_coords_with_wrong_length_raise(coord: str) -> None:
    with pytest.raises(ValueError, match="Length of"):
        _survey(**{coord: [0.0, 1.0, 2.0]})


# AI-generated test function.
@pytest.mark.xfail(strict=True, raises=IndexError,
                   reason="Known bug: a single supplied z value raises IndexError instead of a clear ValueError")
def test_single_supplied_z_value_raises_value_error() -> None:
    with pytest.raises(ValueError):
        _survey(survey_depth_nodes=1, z_coords=[0.0])


# ---------------------------------------------------------------- topography

# AI-generated test function.
def test_topography_numpy_array_and_list_give_the_same_mesh() -> None:
    n = SMALL_SURVEY["survey_length_nodes"]
    topo_m = [1.0 + 0.02 * i for i in range(n)]
    from_list = _survey(topography=topo_m)
    from_array = _survey(topography=np.array(topo_m))

    assert from_list.topo == pytest.approx(from_array.topo)
    assert len(from_array.topo) == from_array.numnp_x
    # padding columns copy the first / last survey elevations
    assert from_array.topo[:NUM_X_BOUNDARY] == pytest.approx([topo_m[0]] * NUM_X_BOUNDARY)
    assert from_array.topo[-NUM_X_BOUNDARY:] == pytest.approx([topo_m[-1]] * NUM_X_BOUNDARY)


# AI-generated test function.
def test_singularity_removal_only_with_flat_topography() -> None:
    # R2 manual Line 2: singularity removal needs a flat upper boundary at z=0 and infinite boundaries
    flat = _survey()
    with_topo = _survey(topography=[0.5] * SMALL_SURVEY["survey_length_nodes"])

    assert flat.singular_type == 1
    assert with_topo.singular_type == 0


# AI-generated test function.
def test_topography_with_wrong_length_raises() -> None:
    with pytest.raises(ValueError, match="Length of topography"):
        _survey(topography=[0.0, 1.0])


# ---------------------------------------------------------------- electrodes (known bugs)

# AI-generated test function.
def test_no_electrode_positions_raises() -> None:
    # Previously this silently added no electrodes while R2.in still declared num_electrodes.
    with pytest.raises(ValueError, match="No electrode positions given"):
        _survey(electrode_sequence=None)


# ---------------------------------------------------------------- electrode locations (real surveys)

# Electrodes every 1 m (every 4th node) from 2 m to 9 m on the small 0.25 m survey.
ELECTRODE_X_M = [2.0 + i for i in range(SMALL_SURVEY["num_electrodes"])]
ELECTRODE_X_INDICES = [9 + 4 * i for i in range(SMALL_SURVEY["num_electrodes"])]  # 1-based, unpadded


# AI-generated test function.
def test_electrode_x_m_places_electrodes_on_matching_padded_columns() -> None:
    survey = _survey(electrode_sequence=None, electrode_x_m=ELECTRODE_X_M)

    assert len(survey.electrodes) == survey.num_electrodes
    assert [e[0] for e in survey.electrodes] == list(range(1, survey.num_electrodes + 1))
    assert all(row == 1 for _, _, row in survey.electrodes)  # surface
    assert [c for _, c, _ in survey.electrodes] == [i + NUM_X_BOUNDARY for i in ELECTRODE_X_INDICES]
    # The padded column points at the same x as the user asked for
    np.testing.assert_allclose([survey.x_coords[c - 1] for _, c, _ in survey.electrodes], ELECTRODE_X_M)


# AI-generated test function.
def test_electrode_x_indices_match_electrode_x_m() -> None:
    by_m = _survey(electrode_sequence=None, electrode_x_m=ELECTRODE_X_M)
    by_idx = _survey(electrode_sequence=None, electrode_x_indices=ELECTRODE_X_INDICES)

    assert by_m.electrodes == by_idx.electrodes


# AI-generated test function.
def test_electrode_x_m_on_user_x_coords_with_non_uniform_spacing() -> None:
    x_coords = np.cumsum([0.0, 0.1, 0.2, 0.15, 0.3, 0.25, 0.1, 0.2, 0.3, 0.2])  # 10 nodes, metres
    electrode_x_m = x_coords[[0, 3, 6, 9]]
    survey = _survey(electrode_sequence=None, survey_length_nodes=10, num_electrodes=4,
                     x_coords=list(x_coords), electrode_x_m=electrode_x_m)

    assert [c for _, c, _ in survey.electrodes] == [1 + NUM_X_BOUNDARY, 4 + NUM_X_BOUNDARY,
                                                    7 + NUM_X_BOUNDARY, 10 + NUM_X_BOUNDARY]
    np.testing.assert_allclose([survey.x_coords[c - 1] for _, c, _ in survey.electrodes], electrode_x_m)


# AI-generated test function.
def test_electrode_x_m_off_node_raises() -> None:
    off_node = [*ELECTRODE_X_M[:-1], ELECTRODE_X_M[-1] + 0.1]  # 0.1 m from the nearest node
    with pytest.raises(ValueError, match="Electrode 8 .* nearest survey node"):
        _survey(electrode_sequence=None, electrode_x_m=off_node)


# AI-generated test function.
def test_electrode_x_m_outside_survey_raises() -> None:
    # -1 m is in the padding, which the user cannot see, so it is not a valid electrode node
    with pytest.raises(ValueError, match="Electrode 1 "):
        _survey(electrode_sequence=None, electrode_x_m=[-1.0, *ELECTRODE_X_M[1:]])


# AI-generated test function.
@pytest.mark.parametrize("bad_indices, message", [
    ([0, *ELECTRODE_X_INDICES[1:]], "outside the survey nodes"),
    ([*ELECTRODE_X_INDICES[:-1], SMALL_SURVEY["survey_length_nodes"] + 1], "outside the survey nodes"),
    ([9, 9, *ELECTRODE_X_INDICES[2:]], "same node"),
    (ELECTRODE_X_INDICES[:-1], "Length of electrode_x_indices"),
    ([9.5, *ELECTRODE_X_INDICES[1:]], "not an integer"),
])
def test_invalid_electrode_x_indices_raise(bad_indices, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        _survey(electrode_sequence=None, electrode_x_indices=bad_indices)


# AI-generated test function.
def test_conflicting_electrode_inputs_raise() -> None:
    with pytest.raises(ValueError, match="Give only one of"):
        _survey(electrode_sequence="plpl", electrode_x_m=ELECTRODE_X_M)
    with pytest.raises(ValueError, match="Give only one of"):
        _survey(electrode_sequence=None, electrode_x_m=ELECTRODE_X_M, electrode_x_indices=ELECTRODE_X_INDICES)


# AI-generated test function.
def test_protocol_dataframe_as_electrode_sequence_raises() -> None:
    import pandas as pd
    protocol = pd.DataFrame([[3, 4, 2, 1]], columns=["M", "N", "A", "B"])
    with pytest.raises(TypeError, match="protocol.dat"):
        _survey(electrode_sequence=protocol)


# AI-generated test function.
def test_unknown_electrode_sequence_string_raises() -> None:
    with pytest.raises(ValueError, match="Invalid electrode_sequence"):
        _survey(electrode_sequence="dipole-dipole")


# AI-generated test function.
# REVIEW: xfail removed. The pole-pole off-by-one is fixed (electrode 2 was on the last padding column).
def test_pole_pole_survey_electrodes_lie_on_survey_nodes() -> None:
    survey = _survey()
    first_survey_col = NUM_X_BOUNDARY + 1
    last_survey_col = NUM_X_BOUNDARY + SMALL_SURVEY["survey_length_nodes"]
    survey_electrode_cols = survey.electrode_sequence[1:-1]  # exclude the two remote electrodes

    assert all(first_survey_col <= c <= last_survey_col for c in survey_electrode_cols)
    assert survey.x_coords[survey_electrode_cols[0] - 1] >= 0.0


# AI-generated test function.
def test_pole_pole_survey_first_active_electrode_at_origin_and_regular() -> None:
    survey = _survey()
    active_x_m = np.array([survey.x_coords[c - 1] for c in survey.electrode_sequence[1:-1]])

    assert active_x_m[0] == pytest.approx(0.0)  # electrode 2 on the first survey node
    spacing_m = np.diff(active_x_m)
    np.testing.assert_allclose(spacing_m, spacing_m[0])  # regular layout, no deviating electrode
    # remotes stay on the outermost padding nodes
    assert survey.electrode_sequence[0] == 1
    assert survey.electrode_sequence[-1] == survey.numnp_x


# ---------------------------------------------------------------- protocol

# AI-generated test function.
@pytest.mark.parametrize("num_electrodes", [8, 25])
def test_pole_pole_protocol_counts_and_remote_electrodes(num_electrodes: int) -> None:
    protocol = plpl_protocol(num_electrodes)
    values = protocol.to_numpy(dtype=int)

    assert len(protocol) == (num_electrodes - 3) * (num_electrodes - 2) // 2  # 253 for 25 electrodes
    assert values.min() >= 1 and values.max() <= num_electrodes
    assert all(len(set(row)) == 4 for row in values)
    # columns are written as elec1..elec4; elec1 and elec4 are the remote electrodes
    assert set(values[:, 0]) == {1}
    assert set(values[:, 3]) == {num_electrodes}
    assert len({tuple(r) for r in values}) == len(values)
