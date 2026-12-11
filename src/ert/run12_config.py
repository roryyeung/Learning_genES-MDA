"""Settings of the DNN_Tuned surrogate (ML_for_ERT_R2, Training Run 12) and of its training data.

Run 12 trained its models on the data of Training Run 10, copied unchanged into the Run 12
folder (see data/261203_Training_Run_12/261203_Plan_Training_Run_12.md, "Phase 0"). So:

* the survey and the box prior are those of the Run 10 generator job
  (notebooks/002_R2_PLPL_Generate_Buried_Box_HPC.py, run with --survey_length_m 200
  --num_electrodes 48 --seed 42);
* the normalisation bounds are Run 10's normalization_params.npz.

The files (the model, the normalisation bounds, the stored test arrays and box_parameters.csv) are
in data/ert_run12/ of this repo, copied from ML_for_ERT_R2 (see the README there). Nothing is read
from outside the repo. The two test arrays are compressed .npz files, so they cannot be memory-mapped:
each is loaded once, on first use, and kept (x_test is 531 MB in memory).
"""
import math
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = REPO_ROOT / "data" / "ert_run12"
MODEL_FILE = "20261203_182738_DNN_Tuned.keras"


@dataclass(frozen=True)
class Survey:
    """AI GENERATED FUNCTION - A synthetic surface survey on R2's structured mesh.

    Lengths in m; depth_m is negative (down). background_ohm_m is the resistivity outside the box.
    run10_mesh: True lays the mesh out exactly as the Run 10 training data (needed wherever R2
    must match the surrogate); False uses R2_library's own defaults (R2-only surveys).
    """
    length_m: float
    depth_m: float
    cell_m: float
    n_electrodes: int
    sequence: str
    background_ohm_m: float
    run10_mesh: bool = True

    @property
    def length_nodes(self):
        """AI GENERATED FUNCTION - Mesh nodes along the line, without padding (800 for Run 10)."""
        return int(self.length_m / self.cell_m)

    @property
    def depth_nodes(self):
        """AI GENERATED FUNCTION - Mesh nodes down to depth_m, without padding (100 for Run 10)."""
        return -int(self.depth_m / self.cell_m)


@dataclass(frozen=True)
class BoxPrior:
    """AI GENERATED FUNCTION - Ranges of the generator's uniform box sampling (box_model.py lines 359-387).

    width_m, height_m: box size (m). top_m: the top of the box, z_start, is uniform between
    top_m[0] and top_m[1] - height (m, negative down). log10_rho: log10 of the box
    resistivity (log10 ohm.m), uniform.
    """
    width_m: tuple
    height_m: tuple
    top_m: tuple
    log10_rho: tuple


@dataclass(frozen=True)
class Normalisation:
    """AI GENERATED FUNCTION - Min-max bounds of ln(rho) (input) and ln(rho_a) (output), in ln(ohm.m)."""
    input_min: float
    input_max: float
    output_min: float
    output_max: float


@dataclass(frozen=True)
class Run12Config:
    """AI GENERATED FUNCTION - Everything the box case needs from the Run 12 files. See load().

    x_test and Y_test (properties) are the stored normalised test arrays, loaded once and shared.
    """
    survey: Survey
    prior: BoxPrior
    norm: Normalisation
    model_path: Path
    x_test_path: Path
    Y_test_path: Path
    box_csv: Path
    mesh_positions_path: Path
    predictions_path: Path

    @property
    def x_test(self):
        """AI GENERATED FUNCTION - (750, 107, 827, 1) float64: normalised ln(rho) of the stored test samples."""
        return load_array(self.x_test_path, "x_test")

    @property
    def Y_test(self):
        """AI GENERATED FUNCTION - (750, 45, 44, 1) float64: normalised ln(rho_a) of the stored test samples."""
        return load_array(self.Y_test_path, "Y_test")


@lru_cache(maxsize=None)
def load_array(npz_path, key):
    """AI GENERATED FUNCTION - The array `key` of an .npz file, loaded once per process (read-only)."""
    array = np.load(npz_path)[key]
    array.flags.writeable = False
    return array


# The constants of 002_R2_PLPL_Generate_Buried_Box_HPC.py, with the Run 10 job arguments
# (data/261103_Training_Run_10/000_R2_PLPL_Generate_Array_261103_Training_Run_10.sh).
SURVEY = Survey(length_m=200.0, depth_m=-25.0, cell_m=0.25, n_electrodes=48, sequence="plpl",
                background_ohm_m=100.0)
# The 50 m survey of the interactive lens and pixel cases: R2 only, no surrogate, so the mesh is
# R2_library's default layout (electrodes every 2 m from x = 0 to 42 m, remotes at the mesh ends).
SMALL_SURVEY = Survey(length_m=50.0, depth_m=-12.5, cell_m=0.5, n_electrodes=24, sequence="plpl",
                      background_ohm_m=100.0, run10_mesh=False)
PRIOR = BoxPrior(width_m=(1.0, 20.0), height_m=(1.0, 10.0), top_m=(-2.0, -15.0),
                 log10_rho=(math.log10(200.0), math.log10(10000.0)))


def load(data_dir=DATA_DIR):
    """AI GENERATED FUNCTION - The Run 12 settings, with paths into data_dir (default data/ert_run12 of this repo).

    Raises FileNotFoundError if a file is missing, and ValueError if box_parameters.csv
    disagrees with SURVEY or PRIOR.
    """
    data_dir = Path(data_dir)
    paths = {
        "norm": data_dir / "normalization_params.npz",
        "model": data_dir / MODEL_FILE,
        "x_test": data_dir / "x_test_normalized_gridded.npz",
        "Y_test": data_dir / "Y_test_normalized_gridded.npz",
        "box_csv": data_dir / "box_parameters.csv",
        "mesh_positions": data_dir / "mesh_positions.npy",
        "predictions": data_dir / "DNN_Tuned_predictions.npy",
    }
    for path in paths.values():
        if not path.is_file():
            raise FileNotFoundError(f"Run 12 file not found: {path}")

    npz = np.load(paths["norm"])
    norm = Normalisation(*(float(npz[key]) for key in ("input_min", "input_max", "output_min", "output_max")))
    check_against_box_csv(SURVEY, PRIOR, pd.read_csv(paths["box_csv"]))
    return Run12Config(
        survey=SURVEY, prior=PRIOR, norm=norm,
        model_path=paths["model"], x_test_path=paths["x_test"], Y_test_path=paths["Y_test"],
        box_csv=paths["box_csv"], mesh_positions_path=paths["mesh_positions"],
        predictions_path=paths["predictions"],
    )


def check_against_box_csv(survey, prior, boxes, tolerance=0.01):
    """AI GENERATED FUNCTION - Raise ValueError unless the generated boxes match survey and prior.

    boxes: the DataFrame of box_parameters.csv (one row per training sample). Every row must
    lie inside the prior, and the sampled minimum and maximum of width, height, log10(rho)
    and z_start must reach within `tolerance` (a fraction of the range) of the prior bounds.
    """
    problems = []
    survey_columns = {"survey_length_m": survey.length_m, "survey_depth_m": survey.depth_m,
                      "survey_cell_width_m": survey.cell_m, "survey_cell_depth_m": survey.cell_m,
                      "survey_num_electrodes": survey.n_electrodes}
    for column, value in survey_columns.items():
        if not np.all(boxes[column] == value):
            problems.append(f"{column} is not {value} in every row")

    sampled = {"box_width_m": prior.width_m, "box_height_m": prior.height_m,
               "log10_box_resistivity": prior.log10_rho}
    for column, (lo, hi) in sampled.items():
        slack = tolerance * (hi - lo)
        if not (lo <= boxes[column].min() <= lo + slack and hi - slack <= boxes[column].max() <= hi):
            problems.append(f"{column} spans [{boxes[column].min()}, {boxes[column].max()}], prior [{lo}, {hi}]")

    top_lo = prior.top_m[1] - boxes["box_height_m"]          # deepest allowed z_start of each row
    slack = tolerance * (prior.top_m[0] - prior.top_m[1])
    if not (np.all(boxes["z_start"] <= prior.top_m[0]) and np.all(boxes["z_start"] >= top_lo)):
        problems.append("z_start outside [top_m[1] - height, top_m[0]]")
    if boxes["z_start"].max() < prior.top_m[0] - slack:
        problems.append(f"max z_start {boxes['z_start'].max()} does not reach {prior.top_m[0]}")
    if not (np.all(boxes["x_start"] >= 0) and np.all(boxes["x_end"] <= survey.length_m)):
        problems.append("a box lies outside 0 <= x <= survey length")
    if problems:
        raise ValueError("box_parameters.csv disagrees with the Run 12 settings:\n" + "\n".join(problems))
