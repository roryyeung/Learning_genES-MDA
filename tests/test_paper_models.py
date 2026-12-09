"""Tests for the Case 1 stand-in routing model."""
import numpy as np

from paper_models.routing import route_and_stage, muskingum

DT = 3600.0
K_S = (3 * 3600.0, 1.5 * 3600.0)
X_MUSK = (0.15, 0.2)
RATING = (0.5, 0.5, 20.0)


def _hydrograph(n_t=200):
    """AI GENERATED FUNCTION - A flood wave on zero base flow that has fully passed by the end."""
    t = np.arange(n_t)
    return 25.0 * np.exp(-((t - 40) / 12.0) ** 2)


# AI-generated test function.
def test_mass_balance_after_the_wave_has_passed():
    q_in = _hydrograph()
    q_trib = np.full(q_in.size, 5.0)
    linear_rating = (1.0, 1.0, 0.0)          # stage = Q, so the output is the discharge itself
    q_out = route_and_stage(q_in, DT, K_S, X_MUSK, q_trib, linear_rating)
    assert abs(q_out.sum() / (q_in.sum() + q_trib.sum()) - 1) < 1e-3


# AI-generated test function.
def test_pulse_peak_comes_later_and_lower():
    q_in = np.zeros(60)
    q_in[10] = 30.0
    q_out = muskingum(q_in, DT, K_S[0], X_MUSK[0])
    assert q_out.argmax() > q_in.argmax()
    assert q_out.max() < q_in.max()


# AI-generated test function.
def test_constant_inflow_gives_constant_stage():
    q_in = np.full(73, 12.0)
    q_trib = np.full(73, 5.0)
    stage = route_and_stage(q_in, DT, K_S, X_MUSK, q_trib, RATING)
    assert np.allclose(stage, stage[0])
    assert np.isclose(stage[0], RATING[2] + RATING[0] * 17.0 ** RATING[1])


# AI-generated test function.
def test_batch_equals_member_by_member():
    rng = np.random.default_rng(0)
    q_batch = 5.0 + 30.0 * rng.random((73, 4))
    q_trib = np.full(73, 5.0)
    batch = route_and_stage(q_batch, DT, K_S, X_MUSK, q_trib, RATING)
    assert batch.shape == (73, 4)
    for j in range(4):
        single = route_and_stage(q_batch[:, j], DT, K_S, X_MUSK, q_trib, RATING)
        assert np.allclose(batch[:, j], single)


# ---------------------------------------------------------------- Case 2 ----
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest

from paper_models.groundwater import AyvazGrid, ModflowCase2, darcy_velocity, heads_at, steady_heads, boundary_inflow

CASE2 = Path(__file__).resolve().parents[1] / "Examples/Examples_paper_Todaro_et_al_2022/Case2"


# AI-generated test function.
def test_grid_is_read_from_the_modflow_files():
    grid = AyvazGrid.from_case_dir(CASE2)
    assert grid.zone.shape == (15, 25)
    assert (grid.delr, grid.delc, grid.thickness_m) == (100.0, 100.0, 30.0)
    assert len(grid.chd_cells) == 10 and sorted(set(grid.chd_heads)) == [80.0, 100.0]
    assert grid.well_cell == (4, 11) and grid.well_rate == -3000.0
    assert grid.active.sum() == (grid.zone > 0).sum()


def _open_strip(n_rows, n_cols):
    """AI GENERATED FUNCTION - An all-active strip of cells with no boundary conditions (for velocity tests)."""
    return AyvazGrid(zone=np.ones((n_rows, n_cols), int), delr=100.0, delc=100.0, thickness_m=30.0,
                     chd_cells=[], chd_heads=np.array([]), well_cell=(0, 0), well_rate=0.0)


# AI-generated test function.
def test_uniform_k_without_well_is_linear_between_boundaries():
    # A small strip: 1 row of 6 cells, fixed heads at both ends, no well.
    grid = AyvazGrid(zone=np.ones((1, 6), int), delr=100.0, delc=100.0, thickness_m=30.0,
                     chd_cells=[(0, 0), (0, 5)], chd_heads=np.array([100.0, 80.0]),
                     well_cell=(0, 2), well_rate=0.0)
    heads = steady_heads(grid, np.array([10.0]))
    assert np.allclose(heads[0], np.linspace(100, 80, 6), atol=1e-6)


# AI-generated test function.
def test_mass_balance_boundary_inflow_equals_pumping_rate():
    grid = AyvazGrid.from_case_dir(CASE2)
    K_zone = np.loadtxt(CASE2 / "Par.txt")[:, 4]
    heads = steady_heads(grid, K_zone)
    inflow = boundary_inflow(grid, heads, K_zone)
    assert abs(inflow / -grid.well_rate - 1) < 1e-6


# AI-generated test function.
def test_true_k_reproduces_the_modflow_observations():
    grid = AyvazGrid.from_case_dir(CASE2)
    K_zone = np.loadtxt(CASE2 / "Par.txt")[:, 4]
    obs = np.loadtxt(CASE2 / "Obs.txt")
    predicted = heads_at(grid, steady_heads(grid, K_zone), obs[:, :2])
    assert np.abs(predicted - obs[:, 4]).max() < 0.05


# AI-generated test function.
def test_heads_at_uses_the_mod_py_cell_mapping():
    grid = AyvazGrid.from_case_dir(CASE2)
    heads = np.arange(15 * 25, dtype=float).reshape(15, 25)
    # x = 450 -> column 5 (index 4); y = 1250 -> row 15 - 12 = 3 (index 2)
    assert heads_at(grid, heads, np.array([[450.0, 1250.0]]))[0] == heads[2, 4]


# AI-generated test function.
def test_darcy_velocity_of_uniform_x_gradient():
    # Head falls 20 m over 500 m (along +x), K = 10 m/day: q = 10 * 0.04 = 0.4 m/day.
    grid = _open_strip(3, 6)
    heads = np.tile(np.linspace(100, 80, 6), (3, 1))
    vx, vy = darcy_velocity(grid, heads, np.array([10.0]))
    # Cells at the left and right edges have one no-flow face (zero flux), so they get half.
    assert np.allclose(vx[:, 1:5], 0.4) and np.allclose(vx[:, [0, 5]], 0.2)
    assert np.allclose(vy, 0.0)
    vx_pore, _ = darcy_velocity(grid, heads, np.array([10.0]), porosity=0.3)
    assert np.allclose(vx_pore[:, 1:5], 0.4 / 0.3)


# AI-generated test function.
def test_darcy_velocity_of_uniform_y_gradient_points_down_the_page():
    # Head is highest in the top row and falls going down (increasing row), so water flows to -y.
    grid = _open_strip(6, 3)
    heads = np.tile(np.linspace(100, 80, 6)[:, None], (1, 3))
    vx, vy = darcy_velocity(grid, heads, np.array([10.0]))
    assert np.allclose(vy[1:5, :], -0.4) and np.allclose(vy[[0, 5], :], -0.2)
    assert np.allclose(vx, 0.0)


# AI-generated test function.
def test_darcy_velocity_carries_a_conserved_flux_on_the_ayvaz_case():
    # All water that enters through the upper-left constant-head cells must cross every
    # vertical line between them and the well, so the flow summed over a column of cells is the
    # same for columns 4 to 10 and equals that inflow. A one-sided treatment of cells next to
    # inactive cells (full face flux instead of half) breaks this, e.g. in column 7 by about 5%.
    grid = AyvazGrid.from_case_dir(CASE2)
    K_zone = np.loadtxt(CASE2 / "Par.txt")[:, 4]
    heads = steady_heads(grid, K_zone)
    vx, _ = darcy_velocity(grid, heads, K_zone)

    upper = [i for i, h in enumerate(grid.chd_heads) if h == 100.0]
    upper_grid = replace(grid, chd_cells=[grid.chd_cells[i] for i in upper], chd_heads=grid.chd_heads[upper])
    upper_inflow = boundary_inflow(upper_grid, heads, K_zone)

    for col in range(4, 11):
        crossing_flow = vx[:, col].sum() * grid.thickness_m * grid.delc    # m3/day
        assert abs(crossing_flow / upper_inflow - 1) < 1e-6


# AI-generated test function.
def test_modflow_termination_check_accepts_normal_and_rejects_failed_runs():
    ok = SimpleNamespace(stdout=" Solving: ...\n  Normal termination of simulation\n")
    failed = SimpleNamespace(stdout=" *** Error: head file not written\n")
    ModflowCase2.check_normal_termination("unused_dir", ok)         # must not raise
    with pytest.raises(RuntimeError, match="Normal termination"):
        ModflowCase2.check_normal_termination("unused_dir", failed)
