"""Settings of the DNN_Tuned surrogate (ML_for_ERT_R2, Training Run 12) and of its training data.

Run 12 trained its models on the data of Training Run 10, copied unchanged into the Run 12
folder (see data/261203_Training_Run_12/261203_Plan_Training_Run_12.md, "Phase 0"). So:

* the survey and the box prior are those of the Run 10 generator job
  (notebooks/002_R2_PLPL_Generate_Buried_Box_HPC.py, run with --survey_length_m 200
  --num_electrodes 48 --seed 42);
* the normalisation bounds are Run 10's normalization_params.npz.

Nothing is copied out of ML_for_ERT_R2's data/ folder: the paths below point into it, and
large arrays are memory-mapped.
"""
import math
import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
ERT_BRANCH = "Claude-Assisted-Mixup-PCA-and-model-fixes"
RUN10 = "data/261103_Training_Run_10"
RUN12 = "data/261203_Training_Run_12"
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
    """AI GENERATED FUNCTION - Everything the box case needs from ML_for_ERT_R2. See load()."""
    ert_repo: Path
    survey: Survey
    prior: BoxPrior
    norm: Normalisation
    model_path: Path
    x_test_path: Path
    Y_test_path: Path
    box_csv: Path
    mesh_positions_path: Path
    predictions_path: Path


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


def ert_repo_path():
    """AI GENERATED FUNCTION - Path of the ML_for_ERT_R2 repo.

    The environment variable ERT_R2_REPO if set, otherwise "../../../260804_ML_for_ERT_R2".
    A relative path is taken relative to <this repo>/notebooks, so the result is the same
    from the notebooks and from pytest at the repo root.
    """
    path = Path(os.environ.get("ERT_R2_REPO", "../../../260804_ML_for_ERT_R2"))
    if not path.is_absolute():
        path = REPO_ROOT / "notebooks" / path
    return path.resolve()


def load(ert_repo=None):
    """AI GENERATED FUNCTION - The Run 12 settings, with paths into ert_repo (default ert_repo_path()).

    Raises FileNotFoundError if a file is missing, and ValueError if box_parameters.csv
    disagrees with SURVEY or PRIOR.
    """
    ert_repo = ert_repo_path() if ert_repo is None else Path(ert_repo)
    run12 = ert_repo / RUN12
    paths = {
        "norm": ert_repo / RUN10 / "training_data_processing" / "normalization_params.npz",
        "model": run12 / "ml_models" / "DNN_Tuned" / MODEL_FILE,
        "x_test": run12 / "training_data_processing" / "x_test_normalized_gridded.npy",
        "Y_test": run12 / "training_data_processing" / "Y_test_normalized_gridded.npy",
        "box_csv": run12 / "training_data" / "box_parameters.csv",
        "mesh_positions": run12 / "training_data_processing" / "mesh_positions.npy",
    }
    for path in paths.values():
        if not path.is_file():
            raise FileNotFoundError(f"Run 12 file not found: {path}")

    npz = np.load(paths["norm"])
    norm = Normalisation(*(float(npz[key]) for key in ("input_min", "input_max", "output_min", "output_max")))
    check_against_box_csv(SURVEY, PRIOR, pd.read_csv(paths["box_csv"]))
    return Run12Config(
        ert_repo=ert_repo, survey=SURVEY, prior=PRIOR, norm=norm,
        model_path=paths["model"], x_test_path=paths["x_test"], Y_test_path=paths["Y_test"],
        box_csv=paths["box_csv"], mesh_positions_path=paths["mesh_positions"],
        # Tracked on the branch; may be absent from the working tree (see the tests).
        predictions_path=run12 / "ml_models" / "DNN_Tuned" / "DNN_Tuned_predictions" / "DNN_Tuned_predictions.npy",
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
