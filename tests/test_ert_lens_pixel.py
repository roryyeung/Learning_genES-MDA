"""Tests of the lens and pixel parameterisations, the R2 result cache and MeshR2 on the 50 m survey.

AI-generated test module. The test marked `r2` runs the R2 binary and skips if it cannot run.
"""
import math
import time
import warnings

import numpy as np
import pandas as pd
import pytest

from ert import box, lens, mesh, pixel, r2_member
from ert.cache import cached_forward
from ert.run12_config import SMALL_SURVEY, SURVEY

CENTRED_LENS = np.array([20.0, -5.0, 12.0, 3.0, 2.0, 0.0, 1.0, 2.0])      # xc, zc, L, T, p, dip, lens, bg


def fine_grid(half_width=15.0, half_height=8.0, step=0.05):
    """AI GENERATED FUNCTION - Cell centres (x, z) of a fine regular grid around (20, -5), and the cell area."""
    x = 20.0 + np.arange(-half_width, half_width, step) + step / 2
    z = -5.0 + np.arange(-half_height, half_height, step) + step / 2
    x_grid, z_grid = np.meshgrid(x, z)
    return x_grid.ravel(), z_grid.ravel(), step * step


def lens_area(params):
    """AI GENERATED FUNCTION - Area (m^2) of the cells of fine_grid inside the lens of params."""
    cell_x, cell_z, cell_area = fine_grid()
    rho = lens.render(params, cell_x, cell_z)
    return np.sum(rho == 10.0 ** params[6]) * cell_area


# --------------------------------------------------------------- lens ----
# AI-generated test function.
def test_lens_area_is_ellipse_at_p2_and_rectangle_at_p20():
    length, thickness = CENTRED_LENS[2], CENTRED_LENS[3]
    assert lens_area(CENTRED_LENS) == pytest.approx(math.pi * length * thickness / 4, rel=0.03)
    rectangle = CENTRED_LENS.copy()
    rectangle[4] = 20.0
    assert lens_area(rectangle) == pytest.approx(length * thickness, rel=0.05)


# AI-generated test function.
def test_lens_dip_mirrors_about_xc():
    cell_x, cell_z, _ = fine_grid()
    positive, negative = CENTRED_LENS.copy(), CENTRED_LENS.copy()
    positive[5], negative[5] = 25.0, -25.0
    rho_positive = lens.render(positive, cell_x, cell_z).reshape(-1, 600)
    rho_negative = lens.render(negative, cell_x, cell_z).reshape(-1, 600)
    assert not np.array_equal(rho_positive, rho_negative)                  # the dip does something
    assert np.array_equal(rho_positive, rho_negative[:, ::-1])             # the grid is symmetric about xc


# AI-generated test function.
def test_lens_positive_dip_rises_towards_plus_x():
    params = CENTRED_LENS.copy()
    params[5] = 25.0
    xc, zc = params[:2]
    rho = lens.render(params, np.array([xc + 4, xc + 4]), np.array([zc + 1.5, zc - 1.5]))
    assert rho.tolist() == [10.0, 100.0]


# AI-generated test function.
def test_lens_values_inside_and_outside():
    rho = lens.render(CENTRED_LENS, np.array([20.0, 20.0]), np.array([-5.0, -9.0]))
    assert np.allclose(rho, [10.0, 100.0])


# AI-generated test function.
def test_lens_prior_samples_stay_in_bounds_and_transform_inverts():
    prior = lens.LensPrior()
    members = prior.sample(500, np.random.default_rng(0))
    low, high = prior.bounds().T
    assert members.shape == (8, 500)
    assert np.all((members >= low[:, None]) & (members <= high[:, None]))
    transform = prior.transform()
    assert np.allclose(transform.backward(transform.forward(members)), members)
    extreme = transform.backward(np.full((8, 1), 50.0) * np.array([[1], [-1], [1], [-1], [1], [-1], [1], [-1]]))
    assert np.all((extreme >= low[:, None] - 1e-9) & (extreme <= high[:, None] + 1e-9))


# AI-generated test function.
def test_nan_parameters_are_rejected_not_rendered_as_background():
    with pytest.raises(ValueError):
        lens.render(np.where(np.arange(8) == 3, np.nan, CENTRED_LENS), np.zeros(2), np.zeros(2))
    for bad in (np.nan, np.inf, -0.1, 1.1):
        with pytest.raises(ValueError):
            box.unit_to_box(np.array([[0.5], [0.5], [bad], [0.5], [0.5]]))
    box.unit_to_box(np.array([[0.0], [1.0], [0.0], [1.0], [0.5]]))         # the limits themselves are fine
    grid = pixel.GridMap(2, 2, np.array([0.5]), np.array([-0.5]), 2.0, 2.0)
    with pytest.raises(ValueError):
        grid.to_mesh(np.array([1.0, np.nan, 1.0, 1.0]))


# -------------------------------------------------------------- pixel ----
# AI-generated test function.
def test_grid_map_blocks_and_padding_take_nearest_block():
    grid = pixel.GridMap(2, 4, np.array([0.5, 3.5, -10.0, 99.0, 1.5, 1.5]), np.array([-0.5, -1.5, -0.5, -0.5, -50.0, -1.5]),
                         length_m=4.0, depth_m=2.0)
    blocks = np.arange(8.0)                                  # row 0: 0..3, row 1: 4..7
    assert grid.to_mesh(blocks).tolist() == [0, 7, 0, 3, 5, 5]
    positions = pixel.block_positions(grid)
    assert positions.shape == (8, 2)
    assert positions[0].tolist() == [0.5, -0.5] and positions[7].tolist() == [3.5, -1.5]
    # A cell at each block's centre maps back to that block.
    centres = pixel.GridMap(2, 4, positions[:, 0], positions[:, 1], 4.0, 2.0)
    assert centres.to_mesh(blocks).tolist() == blocks.tolist()


# AI-generated test function.
def test_grf_sample_covariance_matches_exponential_target():
    nz, nx, dx, dz = 25, 100, 0.5, 0.5
    corr_x, corr_z, std = 8.0, 2.0, 0.4
    start = time.perf_counter()
    with warnings.catch_warnings():
        warnings.simplefilter("error")                       # no clipped eigenvalues for the default prior
        X = pixel.grf_prior(nz, nx, dx, dz, corr_x, corr_z, mean_log10=2.0, std_log10=std,
                            N_e=2000, rng=np.random.default_rng(0))
    elapsed = time.perf_counter() - start
    fields = X.reshape(nz, nx, -1) - 2.0
    assert X.shape == (nz * nx, 2000) and elapsed < 10
    assert abs(X.mean() - 2.0) < 0.01

    def covariance_at_lag(lag_z, lag_x):
        """AI GENERATED FUNCTION - Sample covariance of block pairs lag_z, lag_x blocks apart, averaged over the grid."""
        a = fields[:nz - lag_z, :nx - lag_x]
        b = fields[lag_z:, lag_x:]
        return np.mean(a * b)

    lag_x_cells, lag_z_cells = int(corr_x / dx), int(corr_z / dz)
    cases = {"lag 0": (0, 0, std ** 2),
             "lag corr_len_x": (0, lag_x_cells, std ** 2 * math.exp(-1)),
             "lag corr_len_z": (lag_z_cells, 0, std ** 2 * math.exp(-1))}
    for name, (lag_z, lag_x, target) in cases.items():
        sample = covariance_at_lag(lag_z, lag_x)
        print(f"GRF {name}: sample {sample:.5f}, target {target:.5f}, ratio {sample / target:.3f}; {elapsed:.1f} s")
        assert sample == pytest.approx(target, rel=0.10)


# AI-generated test function.
def test_grf_warns_with_fraction_clipped_when_embedding_is_not_positive():
    # A correlation length 10 times the grid is too long for even the 4x embedding.
    with pytest.warns(UserWarning, match="clipped"):
        pixel.grf_prior(20, 20, 1.0, 1.0, corr_len_x=200.0, corr_len_z=200.0, N_e=2, rng=np.random.default_rng(0))


# -------------------------------------------------------------- cache ----
class CountingForward:
    """AI GENERATED FUNCTION - A forward model Y = [sum, product of the first two rows]; records the columns it is given."""

    def __init__(self):
        self.calls = []

    def __call__(self, X):
        """AI GENERATED FUNCTION - Record X and return (2, N_e)."""
        self.calls.append(X.copy())
        return np.vstack([X.sum(axis=0), X[0] * X[1]])


# AI-generated test function.
def test_cache_hits_same_parameter_and_misses_changed_one(tmp_path):
    forward = CountingForward()
    cached = cached_forward(forward, tmp_path, "survey-A")
    X = np.array([[1.0], [2.0], [3.0]])
    first = cached(X)
    assert np.array_equal(cached(X), first) and len(forward.calls) == 1        # hit
    changed = X.copy()
    changed[2, 0] += 1e-12
    cached(changed)
    assert len(forward.calls) == 2                                              # miss
    assert not list(tmp_path.glob("*.tmp"))
    assert len(list(tmp_path.glob("*.npy"))) == 2


# AI-generated test function.
def test_cache_key_includes_key_extra(tmp_path):
    forward = CountingForward()
    X = np.array([[1.0], [2.0]])
    cached_forward(forward, tmp_path, "model-A")(X)
    cached_forward(forward, tmp_path, "model-B")(X)
    assert len(forward.calls) == 2


# AI-generated test function.
def test_cache_mixed_ensemble_runs_only_new_columns_and_keeps_order(tmp_path):
    forward = CountingForward()
    cached = cached_forward(forward, tmp_path, "x")
    old = np.array([[1.0, 5.0], [2.0, 6.0]])
    cached(old)
    forward.calls.clear()
    X = np.array([[7.0, 1.0, 8.0, 5.0], [9.0, 2.0, 10.0, 6.0]])               # new, old, new, old
    Y = cached(X)
    assert len(forward.calls) == 1
    assert np.array_equal(forward.calls[0], X[:, [0, 2]])
    assert np.array_equal(Y, np.vstack([X.sum(axis=0), X[0] * X[1]]))
    forward.calls.clear()
    assert np.array_equal(cached(X), Y) and forward.calls == []


# AI-generated test function.
def test_cache_chunks_survive_a_failing_later_chunk(tmp_path):
    class FailsOnMember(CountingForward):
        """AI GENERATED FUNCTION - Raises when asked for a column whose first entry is 5 (the third member)."""
        def __call__(self, X):
            """AI GENERATED FUNCTION - As CountingForward, but fails on the marked member."""
            self.calls.append(X.copy())
            if 5.0 in X[0]:
                raise RuntimeError("R2 failed")
            return np.vstack([X.sum(axis=0), X[0] * X[1]])

    X = np.array([[1.0, 2.0, 5.0, 4.0], [1.0, 1.0, 1.0, 1.0]])
    forward = FailsOnMember()
    with pytest.raises(RuntimeError, match="R2 failed"):
        cached_forward(forward, tmp_path, "k", chunk_size=2)(X)
    assert len(forward.calls) == 2                                  # chunk 1 ran and was cached, chunk 2 failed
    assert len(list(tmp_path.glob("*.npy"))) == 2 and not list(tmp_path.glob("*.tmp"))
    retry = CountingForward()
    Y = cached_forward(retry, tmp_path, "k", chunk_size=2)(X)
    assert len(retry.calls) == 1 and np.array_equal(retry.calls[0], X[:, 2:])
    assert np.array_equal(Y, np.vstack([X.sum(axis=0), X[0] * X[1]]))


# AI-generated test function.
def test_cache_refuses_non_finite_output(tmp_path):
    bad = cached_forward(lambda X: np.full((2, X.shape[1]), np.nan), tmp_path, "k")
    with pytest.raises(ValueError, match="non-finite"):
        bad(np.ones((2, 1)))
    assert not list(tmp_path.glob("*"))


# ---------------------------------------------------------- R2, 50 m ----
# AI-generated test function.
def test_small_survey_mesh_is_library_default_and_run10_mesh_unchanged():
    small = mesh.make_mesh(SMALL_SURVEY)
    assert (SMALL_SURVEY.length_nodes, SMALL_SURVEY.depth_nodes) == (100, 25)
    assert small.num_electrodes == 24
    x_electrodes = [small.x_coords[column - 1] for _, column, _ in small.electrodes]
    assert x_electrodes[1:-1] == [2.0 * k for k in range(22)]
    run10 = mesh.make_mesh(SURVEY)
    assert [x for x in (run10.x_coords[e[1] - 1] for e in run10.electrodes)][:3] == [-2030.0, -2.0, 4.25]


# AI-generated test function.
@pytest.mark.r2
def test_mesh_r2_on_small_survey_times_a_run_and_sees_a_clay_lens(tmp_path):
    try:
        r2 = r2_member.MeshR2(SMALL_SURVEY, lens.render_forward_model, tmp_path / "r2", n_workers=1)
    except (FileNotFoundError, OSError) as error:
        pytest.skip(f"R2 cannot run here: {error}")
    members = np.column_stack([CENTRED_LENS, CENTRED_LENS])
    members[:, 1] = [25.0, -3.0, 10.0, 2.0, 4.0, 10.0, 1.0, 2.0]               # a second, different lens
    start = time.perf_counter()
    Y = r2(members)
    seconds_per_run = (time.perf_counter() - start) / 2
    print(f"\nSMALL_SURVEY: {seconds_per_run:.1f} s per R2 run (1 worker, {Y.shape[0]} measurements)")
    assert Y.shape == (r2.n_measurements, 2) and np.all(np.isfinite(Y))
    assert not np.allclose(Y[:, 0], Y[:, 1])

    # With no contrast (lens = background = 100 ohm.m) every apparent resistivity is 100 ohm.m.
    flat = CENTRED_LENS.copy()
    flat[6], flat[7] = 2.0, 2.0
    Y_flat = r2(flat[:, None])
    assert np.abs(Y_flat - math.log(100.0)).max() < 0.01
    assert np.abs(Y[:, 0] - math.log(100.0)).max() > 0.05                       # the lens is seen

    positions = r2.observation_positions()
    assert positions.shape == (r2.n_measurements, 2)
    assert positions[:, 1].min() >= -0.35 * 42 - 1e-9 and positions[:, 1].max() < 0 and 0 < positions[:, 0].min() and positions[:, 0].max() < 42   # N, A are inner electrodes

    # The pixel parameterisation reuses the same runner.
    cells = r2.background
    grid = pixel.GridMap(25, 100, cells["x"], cells["z"], 50.0, 12.5)
    pixel_r2 = r2_member.MeshR2(SMALL_SURVEY, grid.render_forward_model, tmp_path / "pixel", n_workers=1)
    Y_pixel = pixel_r2(np.full((25 * 100, 1), 2.0))
    assert np.abs(Y_pixel - math.log(100.0)).max() < 0.01
