from __future__ import annotations

from pathlib import Path

from R2_library.utilities import read_pseudosection_from_file


def test_read_pseudosection_from_file_computes_midpoints_and_depth(tmp_path: Path) -> None:
    output_path = tmp_path / "R2_forward_1.dat"
    output_path.write_text(
        "header line\n"
        "1  1  2  3  4  50.0  75.0\n"
        "2  2  4  5  6  60.0  90.0\n"
    )

    frame = read_pseudosection_from_file(output_path, mode="pole-pole", plot=False)

    assert frame.loc[1, "midpoint_x_idx"] == 2.5
    assert frame.loc[1, "depth_index"] == -1
    assert frame.loc[2, "midpoint_x_idx"] == 4.5
    assert frame.loc[2, "depth_index"] == -1

# REVIEW: Everything below is AI generated (utilities tests).

import pandas as pd
import pytest

from R2_library.utilities import clear_box_R2_filepath, interpolate_surface_nodes


# AI-generated test function.
def test_interpolate_surface_nodes_adds_evenly_spaced_nodes() -> None:
    electrodes = pd.DataFrame({"label": [1, 2, 3], "x": [0.0, 1.0, 3.0],
                               "y": [0.0, 0.0, 0.0], "z": [10.0, 11.0, 11.0]})
    nodes = interpolate_surface_nodes(electrodes, nodes_per_electrode=3)

    assert len(nodes) == (3 - 1) * 4 + 1
    assert list(nodes["x"].iloc[:5]) == pytest.approx([0.0, 0.25, 0.5, 0.75, 1.0])
    assert list(nodes["z"].iloc[:5]) == pytest.approx([10.0, 10.25, 10.5, 10.75, 11.0])
    assert list(nodes["label"].iloc[:5]) == pytest.approx([1.0, 1.25, 1.5, 1.75, 2.0])
    # every electrode remains a node
    assert list(nodes.loc[nodes["label"] % 1 == 0, "x"]) == [0.0, 1.0, 3.0]


# AI-generated test function.
def test_clear_box_r2_filepath_recreates_folders_and_copies_r2(tmp_path: Path) -> None:
    storage = tmp_path / "storage"
    storage.mkdir()
    (storage / "R2.e").write_text("placeholder")
    working = tmp_path / "working"
    working.mkdir()
    (working / "stale.txt").write_text("old")

    clear_box_R2_filepath(str(working), str(storage))

    assert sorted(p.name for p in working.iterdir()) == ["Input_data", "Output_data", "R2.e"]


# ~~~~~~~~~~ copy_r2_solver ~~~~~~~~~~

import os
import shutil

from R2_library.utilities import copy_r2_solver


@pytest.fixture
def solver_source(tmp_path: Path) -> Path:
    """Fake solver folder: an executable R2.e plus a nested file."""
    source = tmp_path / "solver_source"
    source.mkdir()
    r2 = source / "R2.e"
    r2.write_text("binary placeholder")
    r2.chmod(0o755)
    (source / "sub").mkdir()
    (source / "sub" / "notes.txt").write_text("nested")
    return source


# AI-generated test function.
def test_copy_r2_solver_copies_into_missing_destination(tmp_path: Path, solver_source: Path) -> None:
    destination = tmp_path / "run" / "r2_storage"

    copy_r2_solver(str(solver_source), str(destination))

    assert (destination / "R2.e").read_text() == "binary placeholder"
    assert os.access(destination / "R2.e", os.X_OK)
    assert (destination / "sub" / "notes.txt").read_text() == "nested"


# AI-generated test function.
def test_copy_r2_solver_leaves_existing_destination_untouched(tmp_path: Path, solver_source: Path) -> None:
    destination = tmp_path / "r2_storage"
    destination.mkdir()
    (destination / "R2.e").write_text("already here")

    copy_r2_solver(str(solver_source), str(destination))

    assert (destination / "R2.e").read_text() == "already here"
    assert sorted(p.name for p in destination.iterdir()) == ["R2.e"]


# AI-generated test function.
def test_copy_r2_solver_leaves_no_temporary_folders(tmp_path: Path, solver_source: Path) -> None:
    run = tmp_path / "run"
    destination = run / "r2_storage"

    copy_r2_solver(str(solver_source), str(destination))
    copy_r2_solver(str(solver_source), str(destination))

    assert sorted(p.name for p in run.iterdir()) == ["r2_storage"]


# AI-generated test function.
def test_copy_r2_solver_keeps_winner_when_another_process_copies_first(
    tmp_path: Path, solver_source: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Simulate a concurrent segment completing its copy while this one is mid-copy.
    run = tmp_path / "run"
    destination = run / "r2_storage"
    real_copytree = shutil.copytree

    def copytree_then_lose_race(src, dst, *args, **kwargs):
        result = real_copytree(src, dst, *args, **kwargs)
        # copytree recurses through the module-level name, so only lose the race once.
        if not destination.exists():
            destination.mkdir()
            (destination / "R2.e").write_text("winner")
        return result

    monkeypatch.setattr(shutil, "copytree", copytree_then_lose_race)

    copy_r2_solver(str(solver_source), str(destination))

    assert (destination / "R2.e").read_text() == "winner"
    assert sorted(p.name for p in run.iterdir()) == ["r2_storage"]


# AI-generated test function.
def test_copy_r2_solver_missing_source_raises(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="does_not_exist"):
        copy_r2_solver(str(tmp_path / "does_not_exist"), str(tmp_path / "r2_storage"))
    assert not (tmp_path / "r2_storage").exists()


# ~~~~~~~~~~ Electrode positions and pseudosection axes (AI generated) ~~~~~~~~~~

import warnings

import numpy as np

from R2_library.utilities import nominal_electrode_layout, read_electrode_x_m

# Electrode x positions (m) of 261105_Demo_Training_Run_1 (cache/electrodes.dat).
# Electrodes 1 and 25 are the pole-pole remotes; electrode 2 sits on a padding node at -1.0 m.
RUN_1_ELECTRODE_X_M = np.array([-1015.0, -1.0] + [4.25 + 4.5 * i for i in range(22)] + [1114.75])


# AI-generated test function.
def test_read_electrode_x_m_reads_first_column(tmp_path: Path) -> None:
    path = tmp_path / "electrodes.dat"
    path.write_text("   -1015.000      -0.000       0.000\n"
                    "      -1.000      -0.000       0.000\n"
                    "       4.250      -0.000       0.000\n")

    x_m = read_electrode_x_m(path)

    assert x_m.shape == (3,)
    assert list(x_m) == pytest.approx([-1015.0, -1.0, 4.25])


# AI-generated test function.
def test_read_electrode_x_m_rejects_wrong_column_count(tmp_path: Path) -> None:
    path = tmp_path / "electrodes.dat"
    path.write_text("1.0\n2.0\n")
    with pytest.raises(ValueError, match="columns"):
        read_electrode_x_m(path)


# AI-generated test function.
def test_nominal_electrode_layout_regular_survey_has_no_warning() -> None:
    x_m = np.array([-1000.0] + [2.0 * i for i in range(10)] + [1000.0])
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        spacing_m, origin_m, deviations_m = nominal_electrode_layout(x_m)

    assert spacing_m == pytest.approx(2.0)
    # Electrode 2 (index 1) is at 0 m, so x_nom(j) = 2*j - 4.
    assert origin_m == pytest.approx(-4.0)
    assert np.allclose(deviations_m[1:-1], 0.0)
    assert np.isnan(deviations_m[0]) and np.isnan(deviations_m[-1])


# AI-generated test function.
def test_nominal_electrode_layout_flags_run_1_electrode_2() -> None:
    with pytest.warns(UserWarning, match="electrode 2"):
        spacing_m, origin_m, deviations_m = nominal_electrode_layout(RUN_1_ELECTRODE_X_M)

    assert spacing_m == pytest.approx(4.5)
    assert origin_m == pytest.approx(-9.25)
    assert deviations_m[1] == pytest.approx(-0.75)
    assert np.allclose(deviations_m[2:-1], 0.0)


# AI-generated test function.
def test_read_pseudosection_from_file_frame_unchanged_by_x_coords(tmp_path: Path) -> None:
    output_path = tmp_path / "R2_forward_1.dat"
    output_path.write_text(
        "header line\n"
        "1  1  2  3  25  50.0  75.0\n"
        "2  1  2  5  25  60.0  90.0\n"
    )

    without = read_pseudosection_from_file(output_path, mode="pole-pole", plot=False)
    with_coords = read_pseudosection_from_file(output_path, mode="pole-pole", plot=False,
                                               x_coords=RUN_1_ELECTRODE_X_M)

    pd.testing.assert_frame_equal(without, with_coords)
