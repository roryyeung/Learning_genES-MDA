"""The data vector of the box case, and the DNN_Tuned surrogate as an ES-MDA forward model.

Data space: d = ln(rho_a) (ln ohm.m) on the 1034 cells of the folded pole-pole pseudosection
grid (45 rows x 44 columns) that hold a measurement (valid_mask).

Both forward models give d through the training run's own processing functions
(ML_library/processing_run12.py, copied verbatim from ML_for_ERT_R2):

    R2 path         R2_forward.dat --read_pseudosection_from_file--> table (1035, 3)
                    --tablular_coords_to_grid(round_left, flip_vertically)--> (45, 44)
                    --ln, valid cells--> d (1034,)
    surrogate path  u --render_box--> forward model --as R2 writes it--> ln, min-max
                    (normalize_array_log) --grid (107, 827)--> DNN_Tuned --> (45, 44) normalised
                    --y (max - min) + min, valid cells--> d (1034,)

The 1035th measurement is lost in the fold (one cell is written twice); the training targets
lost it in the same way.
"""
import os

import numpy as np

from esmda_lib import BatchedModel
from ert import mesh
from ert.box import render_box
from ML_library.processing_run12 import normalize_array_log, read_pseudosection_from_file, tablular_coords_to_grid


def valid_mask(cfg):
    """AI GENERATED FUNCTION - (45, 44) bool: the cells of the stored test targets that hold a value (1034)."""
    Y_test = np.load(cfg.Y_test_path, mmap_mode="r")
    return ~np.isnan(np.asarray(Y_test[0, ..., 0]))


def read_r2_table(member_dir):
    """AI GENERATED FUNCTION - R2_forward.dat of a run -> (1035, 3) float32: midpoint, depth index, rho_a (ohm.m).

    The same call, columns and dtype as data_to_arrays uses for each training output file.
    """
    table = read_pseudosection_from_file(f"{member_dir}/R2_forward.dat", "pole-pole", False, plot=False)
    return table[["midpoint_x_idx", "depth_index", "calc_apparent_res"]].to_numpy(dtype=np.float32)


def data_vector_from_r2(member_dir, mask):
    """AI GENERATED FUNCTION - ln(rho_a) (1034,) of one R2 run, on the cells of mask (45, 44).

    Grids the table as the training targets were gridded (folded left, flipped vertically).
    Raises ValueError if the measured cells are not exactly the cells of mask.
    """
    grid = tablular_coords_to_grid([read_r2_table(member_dir)], round_left=True, flip_vertically=True)[0][0]
    if not np.array_equal(~np.isnan(grid), mask):
        raise ValueError(f"the R2 pseudosection in {member_dir} does not fill exactly the valid cells")
    return np.log(grid[mask].astype(np.float64))


def input_grid_index(forward_model):
    """AI GENERATED FUNCTION - Row, column and grid shape (107, 827) of every forward-model cell.

    Places cells as tablular_coords_to_grid does: rows are the sorted unique z, columns the
    sorted unique x (as float32). Computing this once makes gridding one member a single
    assignment, instead of about 20 s in tablular_coords_to_grid (they agree exactly; see tests).
    """
    xz = forward_model[["x", "z"]].to_numpy(dtype=np.float32)
    x_positions = np.unique(xz[:, 0])
    z_positions = np.unique(xz[:, 1])
    rows = np.searchsorted(z_positions, xz[:, 1])
    columns = np.searchsorted(x_positions, xz[:, 0])
    if len(set(zip(rows, columns))) != len(xz):
        raise ValueError("two forward-model cells share a grid position")
    return rows, columns, (len(z_positions), len(x_positions))


def as_written_by_r2(resistivity):
    """AI GENERATED FUNCTION - Resistivities (ohm.m) as they appear in R2's forward_model.dat.

    The training inputs are R2's echo of res.dat: res.dat holds 6 significant digits ({:.5E}),
    and R2 writes forward_model.dat with 5 (e.g. 0.48380E+04). Rounding the same way makes the
    surrogate input equal to the training input (the difference would be up to 1e-5 otherwise).
    """
    values, positions = np.unique(resistivity, return_inverse=True)
    rounded = np.array([float(f"{float(f'{value:.5E}'):.4E}") for value in values])
    return rounded[positions]


def load_model(cfg):
    """AI GENERATED FUNCTION - The DNN_Tuned Keras model (CPU is fine). Input (B, 107, 827, 1), output (B, 45, 44, 1)."""
    # Hide TensorFlow's C++ start-up log (on a laptop without a GPU it prints "failed call to
    # cuInit"). Python-level errors still raise. Set TF_CPP_MIN_LOG_LEVEL yourself to see the log.
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
    import keras            # imported here so the R2 path does not need TensorFlow
    return keras.models.load_model(cfg.model_path, compile=False)


class BoxSurrogate(BatchedModel):
    """AI GENERATED FUNCTION - DNN_Tuned as a forward model: u (5, N_e) -> ln rho_a (1034, N_e).

    to_input:    (N_e, 5) unit parameters -> (N_e, 107, 827, 1) float32 normalised ln(rho)
    predict_fn:  the Keras model, normalised -> (N_e, 45, 44, 1) normalised ln(rho_a)
    from_output: (N_e, 45, 44, 1) -> (N_e, 1034) ln(rho_a) on the valid cells
    The 100 ohm.m background (one cached R2 run) is loaded on the first call of to_input.
    """

    def __init__(self, cfg, batch_size=128, cache_dir=mesh.CACHE_DIR):
        self.cfg = cfg
        self.mask = valid_mask(cfg)
        self.model = load_model(cfg)
        self.cache_dir = cache_dir
        self.background = None
        super().__init__(self.predict_normalised, self.to_input, self.from_output, batch_size)

    def predict_normalised(self, batch):
        """AI GENERATED FUNCTION - Model prediction for a (B, 107, 827, 1) float32 batch -> (B, 45, 44, 1)."""
        return self.model.predict(batch, verbose=0)

    def load_background(self):
        """AI GENERATED FUNCTION - The 100 ohm.m forward model of the Run 10 mesh (loaded once) and its grid index."""
        if self.background is None:
            self.background = mesh.background_forward_model(self.cfg.survey, self.cache_dir)
            self.rows, self.columns, self.grid_shape = input_grid_index(self.background)
        return self.background

    def to_input(self, params):
        """AI GENERATED FUNCTION - (N_e, 5) unit parameters -> (N_e, 107, 827, 1) float32 surrogate inputs."""
        background = self.load_background()
        return self.inputs_from_forward_models([render_box(background, u, self.cfg.survey) for u in params])

    def inputs_from_forward_models(self, forward_models):
        """AI GENERATED FUNCTION - Forward-model tables (any model drawn on the Run 10 mesh) -> (N, 107, 827, 1) inputs.

        The training run's input chain: resistivity as R2 echoes it, ln and min-max scaling, gridding.
        """
        self.load_background()
        norm = self.cfg.norm
        inputs = np.full((len(forward_models), *self.grid_shape, 1), np.nan, dtype=np.float32)
        for j, forward_model in enumerate(forward_models):
            table = forward_model[["x", "z", "resis"]].to_numpy(dtype=np.float64, copy=True)
            table[:, 2] = as_written_by_r2(table[:, 2])
            table = table.astype(np.float32)           # data_to_arrays reads float32
            normalize_array_log(table, norm.input_min, norm.input_max, inplace=True)
            inputs[j, self.rows, self.columns, 0] = table[:, 2]
        return inputs

    def predict_forward_models(self, forward_models):
        """AI GENERATED FUNCTION - ln(rho_a) (1034, N) the surrogate predicts for N forward-model tables drawn on the Run 10 mesh.

        For boxes this equals calling the model on their u. Any other model (a lens, a random field,
        two boxes) is outside the training distribution: the network still answers, with no warning.
        """
        return self.from_output(self.predict_fn(self.inputs_from_forward_models(forward_models))).T

    def from_output(self, outputs):
        """AI GENERATED FUNCTION - (B, 45, 44, 1) normalised predictions -> (B, 1034) ln(rho_a) on the valid cells."""
        norm = self.cfg.norm
        normalised = np.asarray(outputs, dtype=np.float64)[..., 0][:, self.mask]
        return normalised * (norm.output_max - norm.output_min) + norm.output_min


def surrogate_errors(cfg, batch_size=50):
    """AI GENERATED FUNCTION - Surrogate error (prediction - target) in ln(rho_a): (750, 1034).

    One row per stored test sample, on the valid cells (x_test is memory-mapped and predicted
    batch_size samples at a time). errors.mean(axis=0) is the bias: RMS about 0.0014, max about
    0.0055 ln(ohm.m).
    """
    model = load_model(cfg)
    mask = valid_mask(cfg)
    x_test = np.load(cfg.x_test_path, mmap_mode="r")
    Y_test = np.load(cfg.Y_test_path, mmap_mode="r")
    scale = cfg.norm.output_max - cfg.norm.output_min
    errors = []
    for start in range(0, len(x_test), batch_size):
        batch = np.asarray(x_test[start:start + batch_size], dtype=np.float32)
        predicted = model.predict(batch, verbose=0)[..., 0][:, mask]
        target = np.asarray(Y_test[start:start + batch_size, ..., 0])[:, mask]
        errors.append((predicted - target) * scale)
    return np.concatenate(errors)


def surrogate_error_cov(cfg, errors=None, batch_size=50):
    """AI GENERATED FUNCTION - Covariance (1034, 1034) of the surrogate error, and its diagonal-only copy.

    errors: the (750, 1034) result of surrogate_errors, computed here if not given (pass it to
    avoid predicting twice when you also want the bias, errors.mean(axis=0)). The covariance is
    about the mean error (np.cov), so the bias is not in it. Returns (C, C_diag).

    C has numerical rank about 695 (singular values above 1e-12 of the largest), below 1034, because it comes from only 750 samples. C is
    singular, so never use C alone as the data covariance R. C + R_noise is fine.
    """
    if errors is None:
        errors = surrogate_errors(cfg, batch_size)
    C = np.cov(errors, rowvar=False)
    return C, np.diag(np.diag(C))
