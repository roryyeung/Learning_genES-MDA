"""Tests of the ERT buried-box chain: box parameterisation, R2 member runner and DNN_Tuned surrogate.

AI-generated test module. Tests that need the ML_for_ERT_R2 data skip if run12_config.load()
cannot find it (set ERT_R2_REPO). Tests marked `r2` skip if the R2 binary cannot run.
"""
import math
import subprocess
import time

import numpy as np
import pandas as pd
import pytest
from scipy.stats import ks_2samp

from esmda_lib import BatchedModel, ExternalProgramModel
from ert import box, mesh, r2_member, run12_config, surrogate
from ML_library.processing_run12 import data_to_arrays, tablular_coords_to_grid
from r2_test_utils import write_res_dat as generator_write_res_dat


@pytest.fixture(scope="module")
def cfg():
    """AI GENERATED FUNCTION - The Run 12 settings; skips the test if ML_for_ERT_R2's data is not found."""
    try:
        return run12_config.load()
    except FileNotFoundError as error:
        pytest.skip(f"ML_for_ERT_R2 Run 12 data not found ({error}). Set ERT_R2_REPO.")


@pytest.fixture(scope="module")
def background(cfg):
    """AI GENERATED FUNCTION - The 100 ohm.m forward model of the Run 10 mesh (one R2 run, cached)."""
    return mesh.background_forward_model(cfg.survey)


def stored_box_of_test_sample(cfg, surrogate_model, i):
    """AI GENERATED FUNCTION - Unit parameters u (5,) of x_test sample i, found by exact input match.

    The candidates are the rows of box_parameters.csv whose box resistivity equals the
    largest resistivity of sample i (to 1e-4 in log10). Each candidate is rendered with
    the surrogate's to_input; exactly one must equal x_test[i] within 1e-6.
    """
    x_test = np.load(cfg.x_test_path, mmap_mode="r")
    boxes = pd.read_csv(cfg.box_csv)
    norm = cfg.norm
    log10_rho_max = (x_test[i].max() * (norm.input_max - norm.input_min) + norm.input_min) / math.log(10)
    candidates = boxes[np.abs(boxes["log10_box_resistivity"] - log10_rho_max) < 1e-4]
    matches = []
    for _, row in candidates.iterrows():
        u = box.box_to_unit({"x_start": row["x_start"], "x_end": row["x_end"], "z_start": row["z_start"],
                             "z_end": row["z_end"], "log10_rho": row["log10_box_resistivity"]})
        rendered = surrogate_model.to_input(u.T)[0]
        if np.allclose(rendered, x_test[i], rtol=0, atol=1e-6):
            matches.append(u[:, 0])
    assert len(matches) == 1, f"x_test[{i}]: {len(matches)} matching rows among {len(candidates)} candidates"
    return matches[0]


def round_to_tf32(values):
    """AI GENERATED FUNCTION - Round to TF32 (float32 with a 10-bit mantissa), to nearest, ties to even."""
    bits = np.asarray(values, dtype=np.float32).view(np.uint32)
    kept_lowest_bit = (bits >> 13) & 1
    rounded = (bits + 0xFFF + kept_lowest_bit) & np.uint32(0xFFFFE000)
    return rounded.astype(np.uint32).view(np.float32).astype(np.float64)


def dense_forward(keras_model, x, round_operands=None):
    """AI GENERATED FUNCTION - Float64 NumPy pass through a Flatten-Dense-...-Reshape Keras model.

    x: (B, 107, 827, 1). round_operands, if given, is applied to each layer's input and
    weight matrix before the product (to imitate reduced-precision GPU arithmetic).
    Returns (B, 45, 44, 1).
    """
    h = np.asarray(x, dtype=np.float64).reshape(len(x), -1)
    dense_layers = [layer for layer in keras_model.layers if type(layer).__name__ == "Dense"]
    assert {type(layer).__name__ for layer in keras_model.layers} == {"Flatten", "Dense", "Reshape"}
    for layer in dense_layers:
        weights, bias = (np.asarray(w, dtype=np.float64) for w in layer.get_weights())
        if round_operands is not None:
            h, weights = round_operands(h), round_operands(weights)
        h = h @ weights + bias
        if layer.activation.__name__ == "relu":
            h = np.maximum(h, 0.0)
        else:
            assert layer.activation.__name__ == "linear"
    return h.reshape(len(x), 45, 44, 1)


# --------------------------------------------------------------- config ----
# AI-generated test function.
def test_ert_repo_path_uses_env_var_or_notebooks_relative_default(monkeypatch, tmp_path):
    monkeypatch.delenv("ERT_R2_REPO", raising=False)
    expected = (run12_config.REPO_ROOT / "notebooks" / "../../../260804_ML_for_ERT_R2").resolve()
    assert run12_config.ert_repo_path() == expected
    monkeypatch.setenv("ERT_R2_REPO", str(tmp_path))
    assert run12_config.ert_repo_path() == tmp_path.resolve()


# AI-generated test function.
def test_run12_config_matches_training_files(cfg):
    assert cfg.survey == run12_config.Survey(200.0, -25.0, 0.25, 48, "plpl", 100.0)
    assert (cfg.survey.length_nodes, cfg.survey.depth_nodes) == (800, 100)
    assert np.allclose([cfg.norm.input_min, cfg.norm.input_max, cfg.norm.output_min, cfg.norm.output_max],
                       [4.6052, 9.2063, 4.4495, 5.6985], atol=1e-4)
    boxes = pd.read_csv(cfg.box_csv)
    wrong_prior = run12_config.BoxPrior((1.0, 25.0), (1.0, 10.0), (-2.0, -15.0), (math.log10(200), 4.0))
    with pytest.raises(ValueError, match="box_width_m"):
        run12_config.check_against_box_csv(cfg.survey, wrong_prior, boxes)


# ------------------------------------------------------------------ box ----
# AI-generated test function.
def test_unit_to_box_reproduces_generator_ranges(cfg):
    u = np.random.default_rng(0).uniform(size=(5, 100_000))
    b = box.unit_to_box(u)
    width, height = b["x_end"] - b["x_start"], b["z_start"] - b["z_end"]
    assert width.min() >= 1 and width.max() <= 20
    assert height.min() >= 1 and height.max() <= 10
    assert b["x_start"].min() >= 0 and b["x_end"].max() <= 200
    assert b["z_start"].max() <= -2 and b["z_start"].min() >= -25
    assert b["z_end"].min() >= -35
    assert b["log10_rho"].min() >= math.log10(200) and b["log10_rho"].max() <= 4

    # The 5000 generated boxes: the uniform draws reach the same extremes (within 1% of the range).
    # z_start, z_end and x_start/x_end are not uniform (their range depends on the box size), so
    # their extremes are rare and 5000 samples do not reach them; for those (and all) columns we
    # check that every generated box lies within our range, and that the whole distribution
    # matches (two-sample Kolmogorov-Smirnov distance below 0.03, i.e. p < 0.001 for n = 5000).
    boxes = pd.read_csv(cfg.box_csv)
    ours = {"box_width_m": width, "box_height_m": height, "x_start": b["x_start"], "x_end": b["x_end"],
            "z_start": b["z_start"], "z_end": b["z_end"], "log10_box_resistivity": b["log10_rho"]}
    for column, values in ours.items():
        spread = boxes[column].max() - boxes[column].min()
        assert values.min() - 0.01 * spread <= boxes[column].min(), column
        assert boxes[column].max() <= values.max() + 0.01 * spread, column
        assert ks_2samp(values, boxes[column]).statistic < 0.03, column
        if column in ("box_width_m", "box_height_m", "log10_box_resistivity"):
            assert abs(values.min() - boxes[column].min()) <= 0.01 * spread, column
            assert abs(values.max() - boxes[column].max()) <= 0.01 * spread, column


# AI-generated test function.
def test_box_to_unit_inverts_unit_to_box():
    u = np.random.default_rng(1).uniform(size=(5, 50))
    assert np.allclose(box.box_to_unit(box.unit_to_box(u)), u, atol=1e-12)


# AI-generated test function.
def test_box_transform_never_leaves_domain():
    transform = box.box_transform()
    z = np.array([[-50.0, 50.0, 0.0, -50.0], [50.0, -50.0, 0.0, 50.0], [-50.0, -50.0, 50.0, 0.0],
                  [50.0, 50.0, -50.0, 0.0], [-50.0, 50.0, 50.0, -50.0]])
    u = transform.backward(z)
    assert np.all((u >= 0) & (u <= 1))
    b = box.unit_to_box(u)
    assert np.all(b["x_end"] - b["x_start"] >= 1) and np.all(b["x_end"] <= 200) and np.all(b["x_start"] >= 0)
    assert np.all(b["z_start"] <= -2) and np.all(b["z_start"] - b["z_end"] >= 1) and np.all(b["z_end"] >= -35)
    assert np.all((b["log10_rho"] >= math.log10(200)) & (b["log10_rho"] <= 4))


# ------------------------------------------------------- mesh and R2 files ----
# AI-generated test function.
def test_run10_mesh_layout():
    survey = run12_config.SURVEY
    columns = mesh.run10_electrode_columns(survey)
    assert columns == [1] + [14 + 18 * k for k in range(46)] + [828]
    z_nodes = mesh.run10_z_nodes(survey)
    assert len(z_nodes) == 108 and z_nodes[99] == 24.75
    assert z_nodes[100:] == [28.75, 40.75, 60.75, 88.75, 124.75, 168.75, 220.75, 280.75]
    r2_mesh = mesh.make_mesh(survey)
    assert [e[1] for e in r2_mesh.electrodes] == columns
    assert r2_mesh.z_coords == z_nodes


# AI-generated test function.
def test_write_res_dat_matches_generator_format(tmp_path):
    forward_model = pd.DataFrame({"x": [-1834.0, 0.125, 199.38], "z": [-0.125, -12.375, -250.75],
                                  "resis": [100.0, 4837.993275, 100.0]})
    forward_model["log10(resis)"] = np.log10(forward_model["resis"])
    (tmp_path / "ours").mkdir()
    (tmp_path / "generator").mkdir()
    mesh.write_res_dat(tmp_path / "ours" / "res.dat", forward_model)
    generator_write_res_dat(tmp_path / "generator", forward_model)
    assert (tmp_path / "ours" / "res.dat").read_bytes() == (tmp_path / "generator" / "res.dat").read_bytes()


# AI-generated test function.
def test_check_r2_run_needs_normal_end_and_every_measurement(tmp_path):
    completed = subprocess.CompletedProcess(args=["R2.e"], returncode=0, stdout="", stderr="")
    (tmp_path / "R2.out").write_text(" >> R2 ended normally\n")
    (tmp_path / "R2_forward.dat").write_text("2\n 1 1 2 3 4 0.1 99.0\n 2 1 2 4 4 0.2 98.0\n")
    r2_member.check_r2_run(tmp_path, completed, n_measurements=2)
    with pytest.raises(RuntimeError, match="measurements"):
        r2_member.check_r2_run(tmp_path, completed, n_measurements=3)
    (tmp_path / "R2.out").write_text(" FATAL: electrode not found\n >> R2 ended normally\n")
    with pytest.raises(RuntimeError, match="FATAL"):
        r2_member.check_r2_run(tmp_path, completed, n_measurements=2)
    (tmp_path / "R2.out").write_text(" >> R2 stopped\n")
    with pytest.raises(RuntimeError, match="ended normally"):
        r2_member.check_r2_run(tmp_path, completed, n_measurements=2)


# ---------------------------------------------------- tests that run R2 ----
# AI-generated test function.
@pytest.mark.r2
@pytest.mark.slow
def test_background_matches_training_mesh_and_readers(cfg, background, tmp_path):
    # The cell centres of the 100 ohm.m run are those of the Run 10 inputs.
    positions = np.load(cfg.mesh_positions_path, allow_pickle=True).item()
    xz = background[["x", "z"]].to_numpy(dtype=np.float32)
    assert np.array_equal(np.unique(xz[:, 0]), positions["x_input_positions"])
    assert np.array_equal(np.unique(xz[:, 1]), positions["z_input_positions"])

    # Reading one R2 output folder gives the same arrays as data_to_arrays on a training-data folder.
    run_dir = mesh.background_dir(cfg.survey)
    (tmp_path / "input_data").mkdir()
    (tmp_path / "output_data").mkdir()
    (tmp_path / "input_data" / "forward_model_1.dat").write_bytes((run_dir / "forward_model.dat").read_bytes())
    (tmp_path / "output_data" / "R2_forward_1.dat").write_bytes((run_dir / "R2_forward.dat").read_bytes())
    inputs, outputs, _, _ = data_to_arrays(str(tmp_path), "pole-pole", supress_output=True, dtype=np.float32)
    assert np.array_equal(surrogate.read_r2_table(run_dir), outputs[0])
    mask = surrogate.valid_mask(cfg)
    grid = tablular_coords_to_grid(outputs, round_left=True, flip_vertically=True)[0][0]
    assert np.array_equal(surrogate.data_vector_from_r2(run_dir, mask), np.log(grid[mask]))

    # The fast input gridding equals tablular_coords_to_grid (about 20 s for one sample).
    rows, columns, shape = surrogate.input_grid_index(background)
    fast = np.full(shape, np.nan, dtype=np.float32)
    fast[rows, columns] = inputs[0][:, 2]
    slow = tablular_coords_to_grid(inputs)[0][0]
    assert np.array_equal(fast, slow)


# AI-generated test function.
@pytest.mark.r2
@pytest.mark.slow
def test_r2_member_reproduces_stored_run10_test_sample(cfg, background, tmp_path):
    x_test = np.load(cfg.x_test_path, mmap_mode="r")
    Y_test = np.load(cfg.Y_test_path, mmap_mode="r")
    surrogate_model = surrogate.BoxSurrogate(cfg)
    test_samples = [0, 1, 2]
    U = np.column_stack([stored_box_of_test_sample(cfg, surrogate_model, i) for i in test_samples])

    # The surrogate input of the matched parameters equals the stored input.
    inputs = surrogate_model.to_input(U.T)
    input_diff = np.abs(inputs - x_test[test_samples]).max()
    print(f"\nmax |to_input - x_test| = {input_diff:.3g}")
    assert input_diff <= 1e-6

    r2 = r2_member.BoxR2(cfg, tmp_path / "r2", n_workers=3)
    assert isinstance(r2, ExternalProgramModel)
    start = time.perf_counter()
    Y = r2(U)
    print(f"3 parallel R2 runs: {time.perf_counter() - start:.0f} s")
    mask = surrogate.valid_mask(cfg)
    assert Y.shape == (1034, 3)
    for k, i in enumerate(test_samples):
        stored = Y_test[i, ..., 0][mask] * (cfg.norm.output_max - cfg.norm.output_min) + cfg.norm.output_min
        difference = np.abs(Y[:, k] - stored).max()
        print(f"test sample {i}: max |ln rho_a(R2) - ln rho_a(stored)| = {difference:.3g}")
        assert difference <= 1e-4


# ------------------------------------------------------------ surrogate ----
# AI-generated test function.
def test_surrogate_reproduces_stored_prediction(cfg, tmp_path):
    if cfg.predictions_path.is_file():
        stored = np.load(cfg.predictions_path)
    else:
        # Not on disk: read the tracked file from the branch with `git show` (read-only).
        tracked = cfg.predictions_path.relative_to(cfg.ert_repo).as_posix()
        extracted = tmp_path / "DNN_Tuned_predictions.npy"
        with open(extracted, "wb") as file:
            shown = subprocess.run(["git", "-C", str(cfg.ert_repo), "show", f"{run12_config.ERT_BRANCH}:{tracked}"],
                                   stdout=file, stderr=subprocess.PIPE)
        if shown.returncode != 0:
            pytest.skip(f"DNN_Tuned_predictions.npy not on disk and git show failed: {shown.stderr.decode()[:200]}")
        stored = np.load(extracted)

    model = surrogate.BoxSurrogate(cfg)
    assert isinstance(model, BatchedModel)
    x_test = np.asarray(np.load(cfg.x_test_path, mmap_mode="r")[:5], dtype=np.float32)
    predicted = model.predict_fn(x_test)
    assert predicted.shape == (5, 45, 44, 1)

    # 1. predict_fn is the network itself: it equals a float64 NumPy pass through the same weights.
    exact = dense_forward(model.model, x_test)
    exact_diff = np.abs(predicted - exact).max()
    # 2. The stored file came from this network on the training GPU (an RTX A5000), where
    #    TensorFlow multiplies matrices in TF32 (10-bit mantissa). The same pass with TF32-rounded
    #    operands reproduces it closely; the exact network differs from it by up to ~1e-3.
    tf32_diff = np.abs(dense_forward(model.model, x_test, round_operands=round_to_tf32) - stored[:5])
    stored_diff = np.abs(predicted - stored[:5])
    print(f"\nmax |prediction - float64 pass| = {exact_diff:.3g}; "
          f"max |TF32 pass - stored| = {tf32_diff.max():.3g} (mean {tf32_diff.mean():.3g}); "
          f"max |prediction - stored| = {stored_diff.max():.3g} (mean {stored_diff.mean():.3g}) (normalised)")
    assert exact_diff <= 1e-5
    assert tf32_diff.max() <= 1e-4 and tf32_diff.mean() <= 1e-6
    assert stored_diff.max() <= 1e-3 and stored_diff.mean() <= 1e-4

    # from_output: normalised grid -> ln rho_a on the valid cells.
    mask = surrogate.valid_mask(cfg)
    assert mask.shape == (45, 44) and mask.sum() == 1034
    d = model.from_output(predicted)
    assert d.shape == (5, 1034)
    expected = predicted[0, ..., 0][mask] * (cfg.norm.output_max - cfg.norm.output_min) + cfg.norm.output_min
    assert np.allclose(d[0], expected)


# AI-generated test function.
def test_surrogate_error_cov(cfg):
    start = time.perf_counter()
    errors = surrogate.surrogate_errors(cfg)
    C, C_diag = surrogate.surrogate_error_cov(cfg, errors)
    bias = errors.mean(axis=0)
    rms_error = np.sqrt(np.mean(errors ** 2))
    rank = np.linalg.matrix_rank(C)
    print(f"\nsurrogate_error_cov: {time.perf_counter() - start:.1f} s; RMS error {rms_error:.4f} ln(ohm.m); "
          f"bias RMS {np.sqrt(np.mean(bias ** 2)):.4f}, max {np.abs(bias).max():.4f}; rank of C {rank}")
    assert errors.shape == (750, 1034) and bias.shape == (1034,)
    assert 0.005 <= rms_error <= 0.012                    # ln(ohm.m): a units slip (e.g. normalised units) would fail this
    assert np.sqrt(np.mean(bias ** 2)) < 0.003 and np.abs(bias).max() < 0.01
    # rank 695 (the docstring) counts singular values above 1e-12 of the largest; numpy's default tolerance gives 749
    assert rank < 1034                                    # from 750 samples: C alone is singular, never use it as R
    assert C.shape == C_diag.shape == (1034, 1034)
    assert np.allclose(C, C.T)
    assert np.all(np.diag(C) > 0)
    assert np.array_equal(np.diag(C_diag), np.diag(C))
    assert np.count_nonzero(C_diag - np.diag(np.diag(C_diag))) == 0
