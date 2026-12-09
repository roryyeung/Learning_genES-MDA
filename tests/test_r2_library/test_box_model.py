"""AI-generated unit tests for R2_library.box_model (no R2 run).

REVIEW: This whole file is AI generated.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from R2_library.box_model import create_buried_box, merge_box_parameter_csvs


def _grid(background_ohm_m: float = 100.0) -> pd.DataFrame:
    """AI GENERATED FUNCTION - Element centroids on a 0.5 m grid, z negative (R2 output sign convention)."""
    xs = np.arange(0.25, 10.0, 0.5)
    zs = -np.arange(0.25, 5.0, 0.5)
    x, z = np.meshgrid(xs, zs, indexing="ij")
    return pd.DataFrame({"x": x.ravel(), "z": z.ravel(), "resis": background_ohm_m,
                         "log10(resis)": np.log10(background_ohm_m)})


# AI-generated test function.
def test_create_buried_box_changes_only_cells_inside_the_box() -> None:
    model = create_buried_box(_grid(), x_start=2.0, x_end=4.0, z_start=-1.0, z_end=-2.0,
                              box_resistivity=1000.0)
    inside = model["x"].between(2.0, 4.0) & model["z"].between(-2.0, -1.0)

    assert inside.sum() == 4 * 2
    assert (model.loc[inside, "resis"] == 1000.0).all()
    assert (model.loc[~inside, "resis"] == 100.0).all()
    np.testing.assert_allclose(model["log10(resis)"], np.log10(model["resis"]))


# AI-generated test function.
@pytest.mark.parametrize(
    "kwargs, match",
    [
        (dict(x_start=2.0, x_end=4.0, z_start=-2.0, z_end=-1.0), "z_start must be greater"),
        (dict(x_start=2.0, x_end=4.0, z_start=1.0, z_end=-1.0), "must be negative"),
        (dict(x_start=4.0, x_end=2.0, z_start=-1.0, z_end=-2.0), "x_start must be less"),
    ],
)
def test_create_buried_box_rejects_invalid_geometry(kwargs: dict, match: str) -> None:
    with pytest.raises(ValueError, match=match):
        create_buried_box(_grid(), box_resistivity=1000.0, **kwargs)


def _write_segment(directory: Path, tag: str, iterations: list[int], width_m: float = 1.0) -> None:
    """AI GENERATED FUNCTION - Write a minimal box_parameters_<tag>.csv segment file."""
    pd.DataFrame({"iteration": iterations, "box_width_m": [width_m] * len(iterations)}).to_csv(
        directory / f"box_parameters_{tag}.csv", index=False)


# AI-generated test function.
def test_merge_box_parameter_csvs_sorts_and_drops_exact_duplicates(tmp_path: Path) -> None:
    training = tmp_path / "training_data"
    training.mkdir()
    _write_segment(training, "b", [3, 4, 4])  # a re-run segment leaves an exact repeat row
    _write_segment(training, "a", [1, 2])

    merged = merge_box_parameter_csvs(tmp_path, expected_num_samples=4)

    assert list(merged["iteration"]) == [1, 2, 3, 4]
    assert (training / "box_parameters.csv").exists()


# AI-generated test function.
def test_merge_box_parameter_csvs_rejects_conflicting_rows(tmp_path: Path) -> None:
    training = tmp_path / "training_data"
    training.mkdir()
    _write_segment(training, "a", [1, 2], width_m=1.0)
    _write_segment(training, "b", [2], width_m=2.0)

    with pytest.raises(ValueError, match="Conflicting"):
        merge_box_parameter_csvs(tmp_path)


# AI-generated test function.
def test_merge_box_parameter_csvs_detects_missing_iterations(tmp_path: Path) -> None:
    training = tmp_path / "training_data"
    training.mkdir()
    _write_segment(training, "a", [1, 2, 4])

    with pytest.raises(ValueError, match="not exactly"):
        merge_box_parameter_csvs(tmp_path, expected_num_samples=4)


# AI-generated test function.
def test_merge_box_parameter_csvs_requires_segment_files(tmp_path: Path) -> None:
    (tmp_path / "training_data").mkdir()
    with pytest.raises(ValueError, match="No box_parameters"):
        merge_box_parameter_csvs(tmp_path)
