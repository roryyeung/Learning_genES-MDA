"""AI-generated tests for create_buried_box_training_data, which calls R2 once per sample.

REVIEW: This whole file is AI generated.

Uses a 15 m x 5 m survey with 8 electrodes so each R2 call takes about 0.3 s.
"""

from __future__ import annotations

import filecmp
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from R2_library.box_model import create_buried_box_training_data, merge_box_parameter_csvs
from r2_test_utils import read_forward_model, read_r2_forward

pytestmark = [pytest.mark.r2, pytest.mark.slow]

NUM_SAMPLES = 3
SEED = 1234
CONFIG = dict(
    box_min_width_m=1.0, box_max_width_m=3.0,
    box_min_height_m=0.5, box_max_height_m=1.0,
    box_min_depth_m=-0.5, box_max_depth_m=-3.0,
    survey_length_m=15.0, survey_depth_m=-5.0,
    box_min_resistivity=200.0, box_max_resistivity=10000.0,
    num_electrodes=8, electrode_sequence="plpl",
    cell_width=0.25, cell_depth=0.25, background_resistivity=100.0,
    num_samples=NUM_SAMPLES, seed=SEED,
)
EXPECTED_MEASUREMENTS = (8 - 3) * (8 - 2) // 2


def _generate(workdir: Path, **kwargs) -> Path:
    """AI GENERATED FUNCTION - Run create_buried_box_training_data and return training_data/."""
    assert create_buried_box_training_data(str(workdir), **{**CONFIG, **kwargs}) == 0
    return workdir / "training_data"


@pytest.fixture
def serial_run(training_workdir: Path) -> Path:
    """AI GENERATED FUNCTION - One serial seeded generation run, shared by tests that only read it."""
    _generate(training_workdir)
    return training_workdir


# AI-generated test function.
def test_training_run_writes_expected_files(serial_run: Path) -> None:
    training = serial_run / "training_data"

    for i in range(1, NUM_SAMPLES + 1):
        assert (training / "input_data" / f"forward_model_{i}.dat").exists()
        forward = read_r2_forward(training / "output_data" / f"R2_forward_{i}.dat")
        assert len(forward) == EXPECTED_MEASUREMENTS
        assert (forward["apparent_res"] > 0).all()

    params = pd.read_csv(training / "box_parameters.csv")
    assert list(params["iteration"]) == list(range(1, NUM_SAMPLES + 1))
    assert params["box_resistivity"].between(200.0, 10000.0).all()
    np.testing.assert_allclose(params["log10_box_resistivity"], np.log10(params["box_resistivity"]))


# AI-generated test function.
def test_training_run_protocol_file_header_matches_rows(serial_run: Path) -> None:
    lines = (serial_run / "r2_storage" / "protocol.dat").read_text().split("\n")
    rows = [line for line in lines[1:] if line.strip()]

    assert int(lines[0]) == len(rows) == EXPECTED_MEASUREMENTS


# AI-generated test function.
def test_each_sample_model_matches_its_recorded_box(serial_run: Path) -> None:
    training = serial_run / "training_data"
    params = pd.read_csv(training / "box_parameters.csv").set_index("iteration")

    for i, box in params.iterrows():
        model = read_forward_model(training / "input_data" / f"forward_model_{i}.dat")
        inside = model["x"].between(box.x_start, box.x_end) & model["z"].between(box.z_end, box.z_start)
        assert inside.sum() > 0, f"sample {i}: no element centroids inside the box"
        np.testing.assert_allclose(model.loc[inside, "resis"], box.box_resistivity, rtol=1e-4)
        np.testing.assert_allclose(model.loc[~inside, "resis"], 100.0, rtol=1e-4)


# AI-generated test function.
def test_same_seed_gives_identical_outputs(serial_run: Path, tmp_path: Path) -> None:
    repeat = tmp_path / "repeat"
    repeat.mkdir()
    (repeat / "r2_storage").mkdir()
    (repeat / "r2_storage" / "R2.e").write_bytes((serial_run / "r2_storage" / "R2.e").read_bytes())
    (repeat / "r2_storage" / "R2.e").chmod(0o755)
    _generate(repeat)

    for i in range(1, NUM_SAMPLES + 1):
        rel = Path("training_data") / "output_data" / f"R2_forward_{i}.dat"
        assert filecmp.cmp(serial_run / rel, repeat / rel, shallow=False), rel
    pd.testing.assert_frame_equal(pd.read_csv(serial_run / "training_data" / "box_parameters.csv"),
                                  pd.read_csv(repeat / "training_data" / "box_parameters.csv"))


# AI-generated test function.
def test_segmented_run_matches_serial_run(serial_run: Path, tmp_path: Path) -> None:
    # The HPC parallel generation relies on per-sample seeding giving the same samples
    # however the index range is split.
    segmented = tmp_path / "segmented"
    (segmented / "r2_storage").mkdir(parents=True)
    (segmented / "r2_storage" / "R2.e").write_bytes((serial_run / "r2_storage" / "R2.e").read_bytes())
    (segmented / "r2_storage" / "R2.e").chmod(0o755)
    _generate(segmented, start_index=1, end_index=2, segment_tag="a")
    _generate(segmented, start_index=3, end_index=3, segment_tag="b")
    merged = merge_box_parameter_csvs(str(segmented), expected_num_samples=NUM_SAMPLES)

    serial_params = pd.read_csv(serial_run / "training_data" / "box_parameters.csv")
    pd.testing.assert_frame_equal(merged.reset_index(drop=True), serial_params)
    for i in range(1, NUM_SAMPLES + 1):
        for sub, name in (("input_data", f"forward_model_{i}.dat"), ("output_data", f"R2_forward_{i}.dat")):
            rel = Path("training_data") / sub / name
            assert filecmp.cmp(serial_run / rel, segmented / rel, shallow=False), rel
    # segments clean up their private cache directories
    assert not list(segmented.glob("cache*"))
