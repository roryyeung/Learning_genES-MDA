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


# ------------------------------------------------------- Case 3: transport ----
import shutil

from paper_models.transport import Mt3dCase3, forward_case3, rate_matrix, unit_responses   # noqa: E402

CASE3 = Path(__file__).resolve().parents[1] / "Examples/Examples_paper_Todaro_et_al_2022/Case3"
K_CASE3 = np.array([34.56, 17.28, 8.64, 25.92, 60.48])          # m/day, from Case3/Model/Model.py (same zones as Case 2)
SOURCES_RC = [(3, 3), (3, 6)]                                   # S1_loc, S2_loc of Case3/Mod.py, 0-based (row, col)


def _case3_responses():
    """AI GENERATED FUNCTION - G (35, 8) for the true Case 3 set-up (the aquifer is read from the Case3 files)."""
    grid = AyvazGrid.from_case_dir(CASE3)
    obs = np.loadtxt(CASE3 / "Obs.txt")
    return unit_responses(grid, K_CASE3, SOURCES_RC, obs[:, [0, 1, 3]])


# AI-generated test function.
def test_case3_grid_has_no_well_and_the_flow_is_driven_by_the_heads():
    grid = AyvazGrid.from_case_dir(CASE3)
    assert grid.well_cell is None and grid.well_rate == 0.0
    heads = steady_heads(grid, K_CASE3)
    assert abs(boundary_inflow(grid, heads, K_CASE3)) < 1e-6      # nothing pumped: what comes in goes out
    assert np.nanmax(heads) == 100.0 and np.nanmin(heads) == 80.0


# AI-generated test function.
def test_unit_responses_are_nonnegative_and_not_all_zero():
    G = _case3_responses()
    assert G.shape == (35, 8)
    assert (G >= 0).all() and G.max() > 1e-5


# AI-generated test function.
def test_transport_conserves_mass_in_a_closed_box():
    grid = AyvazGrid.from_case_dir(CASE3)
    heads = steady_heads(grid, K_CASE3)
    # Closed box: same flow field, but the constant-head cells no longer carry solute out of the domain.
    A, cells = rate_matrix(grid, heads, K_CASE3, porosity=0.3, alpha_L=40, alpha_T=4, open_boundary=False)
    dt = 0.5 / np.abs(A.diagonal()).max()
    c = np.zeros(len(cells))
    c[cells.index((3, 3))] = 1.0                                   # 1 kg/m3 of solute in the first source cell
    mass_before = c.sum()                                          # every cell holds the same water volume
    for _ in range(400):
        c = c + dt * (A @ c)
    assert abs(c.sum() - mass_before) < 0.01 * mass_before
    assert c.min() >= -1e-12                                       # and the explicit scheme stays non-negative


# AI-generated test function.
def test_open_boundary_lets_mass_leave_through_the_outflow_cells_only():
    grid = AyvazGrid.from_case_dir(CASE3)
    heads = steady_heads(grid, K_CASE3)
    args = (grid, heads, K_CASE3)
    A_open, cells = rate_matrix(*args, porosity=0.3, alpha_L=40, alpha_T=4)
    A_closed, _ = rate_matrix(*args, porosity=0.3, alpha_L=40, alpha_T=4, open_boundary=False)
    for cell, should_leak in [((12, 22), True), ((3, 3), False)]:        # an 80 m constant-head cell, and a source cell
        c = np.zeros(len(cells))
        c[cells.index(cell)] = 1.0
        leak = (A_open @ c).sum() - (A_closed @ c).sum()
        assert (leak < 0) == should_leak
        assert abs((A_closed @ c).sum()) < 1e-12                        # the closed box loses nothing


# AI-generated test function.
def test_forward_case3_is_linear_in_the_fluxes():
    G = _case3_responses()
    rng = np.random.default_rng(0)
    f1, f2 = rng.uniform(1000, 9000, (8, 1)), rng.uniform(1000, 9000, (8, 1))
    both = forward_case3(G, f1 + f2)
    assert np.allclose(both, forward_case3(G, f1) + forward_case3(G, f2), rtol=0, atol=1e-10)
    assert forward_case3(G, np.hstack([f1, f2])).shape == (35, 2)


# AI-generated test function.
def test_true_fluxes_reproduce_the_modflow_mt3d_observations():
    G = _case3_responses()
    true_fluxes = np.loadtxt(CASE3 / "Par.txt")[:, 4]
    d_obs = np.loadtxt(CASE3 / "Obs.txt")[:, 4]
    predicted = G @ true_fluxes
    correlation = np.corrcoef(predicted, d_obs)[0, 1]
    print("correlation with Obs.txt:", correlation, " rmse:", np.sqrt(np.mean((predicted - d_obs) ** 2)))
    assert correlation > 0.9


# AI-generated test function.
def test_mt3d_termination_check_accepts_normal_and_rejects_failed_runs():
    ok = SimpleNamespace(stdout=" Transport Step: 2\n Program completed.   Total CPU time: 0.02 seconds\n")
    failed = SimpleNamespace(stdout=" *** Error: cannot open file mt3d_link.ftl\n")
    Mt3dCase3.check_normal_termination("unused_dir", ok)            # must not raise
    with pytest.raises(RuntimeError, match="Program completed"):
        Mt3dCase3.check_normal_termination("unused_dir", failed)


# AI-generated test function.
def test_mt3d_write_input_puts_each_flux_in_its_source_cell_and_period(tmp_path):
    model = Mt3dCase3.__new__(Mt3dCase3)                             # no executable needed to test the file writer
    model.sources_rc = SOURCES_RC
    model.write_input(tmp_path, np.arange(1.0, 9.0) * 1000)
    lines = (tmp_path / "Ayvaz_trans.ssm").read_text().splitlines()
    assert lines[2].startswith("         2") and "stress period 1" in lines[2]
    assert lines[3].split()[:4] == ["1", "4", "4", "1000.00"]      # S1, period 1: layer 1, row 4, col 4
    assert lines[4].split()[:4] == ["1", "4", "7", "5000.00"]      # S2, period 1
    assert lines[6].split()[3] == "2000.00"                        # S1, period 2
    assert lines[-1].split()[3] == "0.00"                          # zero release from period 5 on


# AI-generated test function.
@pytest.mark.skipif(shutil.which("wine") is None, reason="wine is not installed")
def test_real_mt3d_reproduces_obs_txt_with_the_true_fluxes(tmp_path):
    model = Mt3dCase3(CASE3, CASE3 / "Model" / "mt3d-usgs_1.1.0_64.exe", tmp_path, cmd_prefix=["wine"], n_workers=1, timeout_s=120)
    true_fluxes = np.loadtxt(CASE3 / "Par.txt")[:, 4]
    predicted = model(true_fluxes.reshape(-1, 1))[:, 0]
    assert np.allclose(predicted, np.loadtxt(CASE3 / "Obs.txt")[:, 4], atol=1e-3)


# AI-generated test function.
def test_committed_mt3d_unit_responses_fit_obs_txt_better_than_the_stand_in():
    from paper_models.transport import load_mt3d_unit_responses
    G_mt3d, obs_xyt, _ = load_mt3d_unit_responses()                  # needs no wine
    obs = np.loadtxt(CASE3 / "Obs.txt")
    assert G_mt3d.shape == (35, 8) and (G_mt3d >= 0).all()
    assert np.allclose(obs_xyt, obs[:, [0, 1, 3]])                   # same observation order as Obs.txt
    true_fluxes = np.loadtxt(CASE3 / "Par.txt")[:, 4]
    error_mt3d = np.sqrt(np.mean((G_mt3d @ true_fluxes - obs[:, 4]) ** 2))
    error_standin = np.sqrt(np.mean((_case3_responses() @ true_fluxes - obs[:, 4]) ** 2))
    assert np.corrcoef(G_mt3d @ true_fluxes, obs[:, 4])[0, 1] > 0.999
    assert error_mt3d < 0.2 * error_standin


# AI-generated test function.
def test_stored_mt3d_inversion_has_the_right_shapes_and_recovers_the_true_fluxes():
    from paper_models.transport import load_esmda_runs
    runs, provenance = load_esmda_runs()                              # needs no wine
    true_fluxes = np.loadtxt(CASE3 / "Par.txt")[:, 4]
    assert set(runs) == {"reused", "fresh"} and "MT3D" in provenance
    for run in runs.values():
        assert len(run.X_history) == 7 and run.X_history[0].shape == (8, 40)
        assert len(run.Y_history) == 6 and run.Y_history[0].shape == (35, 40)
        assert run.alphas.shape == (6,) and len(run.metrics["rmse_obs"]) == 6 and len(run.metrics["aes"]) == 6
        error = np.sqrt(np.mean((run.X_history[-1].mean(axis=1) - true_fluxes) ** 2))
        assert error < 50                                             # kg/day; the real runs give 22 (reused) and 31 (fresh)
    assert np.allclose(runs["reused"].X_history[0], np.loadtxt(CASE3 / "Ens.txt"))   # started from the repo's prior


# AI-generated test function.
def test_stored_reused_run_reproduces_table_3_of_the_paper():
    from paper_models.transport import load_esmda_runs
    runs, _ = load_esmda_runs()
    table_3 = np.array([   # Table 3 of the paper: median, 5th, 95th percentile (kg/day), S1 SP1-4 then S2 SP1-4
        (2090, 1948, 2242), (4878, 4527, 5168), (3738, 3293, 3986), (3009, 2886, 3214),
        (3026, 2994, 3050), (7764, 7560, 7967), (5612, 5215, 5957), (4027, 3798, 4332)])
    low, median, high = np.percentile(runs["reused"].X_history[-1], [5, 50, 95], axis=1)
    difference = np.abs(np.column_stack([median, low, high]) - table_3).max()
    assert difference < 1.0          # kg/day: the real largest difference is 0.5, the rounding of the printed table
