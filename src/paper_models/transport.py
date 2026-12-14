"""Stand-in for MT3DMS in Case 3 (two contaminant sources), Todaro et al. (2022) Sec. 4.3.

MT3DMS solves the advection-dispersion equation for a dissolved solute in the flow field computed by
MODFLOW. Here the flow field is the steady one of `groundwater.py`, and the equation is solved with an
explicit finite-volume scheme on the same 100 m cells:

    water volume * dc/dt = (solute carried in by the flow) - (solute carried out) + (dispersion) + (source).

* Advection is upwind-weighted: the solute crossing a face is the flow Q through it times a concentration
  that is 80% of the upstream cell's and 20% of the downstream cell's (DOWNWIND_WEIGHT = 0.2). Pure upwind
  (weight 0) smears a plume by a numerical dispersion of about |v| dx / 2, more than the physical dispersion
  here; the 20% share cuts that by 40%. 0.2 is the largest round weight that keeps every concentration
  non-negative on this aquifer (0.3 gives small negative values, see the closed-box test). It is still
  linear in c, which the linear forward model G needs.
* Dispersion is central: the solute crossing a face is D * porosity * area * (c_a - c_b) / distance, with
  D = (alpha_L u^2 + alpha_T w^2) / sqrt(u^2 + w^2) where u is the pore velocity across the face and w the
  transverse one. (The cross terms of the full dispersion tensor are left out.)
* The constant-head cells are open boundaries: water enters them with zero concentration and leaves with
  the cell's concentration.

Because the equation is linear in the sources, the concentration at an observation is a weighted sum
of the release fluxes: c = G @ fluxes. `unit_responses` computes G once, with one run per column.
Units: metres, days, kg, so a flux is in kg/day and a concentration in kg/m3 (= g/L).
"""
import shutil
from pathlib import Path

import numpy as np
from scipy.sparse import coo_matrix

from esmda_lib import EsmdaResult, ExternalProgramModel
from paper_models.groundwater import AyvazGrid, cell_of, darcy_velocity, face_flows, steady_heads

DOWNWIND_WEIGHT = 0.2     # share of the downstream cell in the face concentration (0 = pure upwind)


def rate_matrix(grid, heads, K_zone, porosity, alpha_L, alpha_T, open_boundary=True):
    """AI GENERATED FUNCTION - The matrix A in dc/dt = A c + (source), for every active cell.

    Returns (A, cells): A is a sparse (n, n) matrix in 1/day and cells the list of (row, col) of the n
    active cells, in the order of A's rows. A is built face by face; each face moves the same solute out of
    one cell and into the other, so without the open boundary the total solute is conserved exactly.
    open_boundary=False makes the constant-head cells closed (a closed-box variant, used to test mass conservation).
    """
    cells = [(int(r), int(c)) for r, c in zip(*np.nonzero(grid.active))]
    index = {cell: i for i, cell in enumerate(cells)}
    water_volume = porosity * grid.delr * grid.delc * grid.thickness_m          # m3 of water in one cell
    vx, vy = darcy_velocity(grid, heads, K_zone, porosity)                        # pore velocities, m/day

    rows, cols, values = [], [], []

    def add(row_cell, col_cell, rate):
        """AI GENERATED FUNCTION - Record one transfer of water between two cells as a matrix entry."""
        rows.append(index[row_cell]); cols.append(index[col_cell]); values.append(rate / water_volume)

    net_inflow = {cell: 0.0 for cell in cells}                                   # water in minus water out through faces
    for cell_a, cell_b, Q, axis in face_flows(grid, heads, K_zone):
        width, distance = (grid.delc, grid.delr) if axis == "x" else (grid.delr, grid.delc)
        # Advection: Q m3/day moves from "upstream" to "downstream", carrying the upstream concentration.
        upstream, downstream = (cell_a, cell_b) if Q > 0 else (cell_b, cell_a)
        add(upstream, upstream, -abs(Q) * (1 - DOWNWIND_WEIGHT))
        add(upstream, downstream, -abs(Q) * DOWNWIND_WEIGHT)
        add(downstream, upstream, +abs(Q) * (1 - DOWNWIND_WEIGHT))
        add(downstream, downstream, +abs(Q) * DOWNWIND_WEIGHT)
        net_inflow[downstream] += abs(Q)
        net_inflow[upstream] -= abs(Q)
        # Dispersion: u along the face normal, w across it (average of the two cells).
        u = Q / (width * grid.thickness_m) / porosity
        v_across = vy if axis == "x" else vx
        w = 0.5 * (v_across[cell_a] + v_across[cell_b])
        speed = np.hypot(u, w)
        D = 0.0 if speed == 0 else (alpha_L * u ** 2 + alpha_T * w ** 2) / speed
        conductance = D * porosity * width * grid.thickness_m / distance          # m3/day per unit concentration
        add(cell_a, cell_a, -conductance)
        add(cell_a, cell_b, +conductance)
        add(cell_b, cell_b, -conductance)
        add(cell_b, cell_a, +conductance)

    if open_boundary:
        for cell in grid.chd_cells:
            water_out_through_boundary = max(net_inflow[cell], 0.0)                # the cell receives more than it passes on
            add(cell, cell, -water_out_through_boundary)

    n = len(cells)
    return coo_matrix((values, (rows, cols)), shape=(n, n)).tocsr(), cells


def unit_responses(grid, K_true, sources_rc, obs_xyt, n_periods=10, period_days=180, porosity=0.3, alpha_L=40, alpha_T=4):
    """AI GENERATED FUNCTION - G (m, 8): concentration at each observation for a 1 kg/day release.

    sources_rc: the two source cells as (row, col), **0-based** (Mod.py gives them 1-based: S1_loc=[4,4,1] is (3, 3)); obs_xyt: (m, 3) of x (m), y (m) and time (days);
    every time must be a multiple of period_days. Column 4*s + p is the response to source s releasing during
    stress period p only (p = 0..3, the first four periods). The simulation lasts n_periods periods.
    The time step is the largest that keeps the explicit scheme stable: it must be smaller than the water's
    residence time in a cell (Courant limit) and than the dispersion time; both are in the diagonal of A,
    so one condition covers them. It is then shortened to divide a period exactly.
    """
    obs_xyt = np.asarray(obs_xyt, dtype=float)
    heads = steady_heads(grid, K_true)
    A, cells = rate_matrix(grid, heads, K_true, porosity, alpha_L, alpha_T)
    index = {cell: i for i, cell in enumerate(cells)}
    water_volume = porosity * grid.delr * grid.delc * grid.thickness_m

    steps_per_period = int(np.ceil(period_days * np.abs(A.diagonal()).max() / 0.9))
    dt = period_days / steps_per_period
    obs_step = obs_xyt[:, 2] / dt
    if not np.allclose(obs_step, np.round(obs_step)):
        raise ValueError(f"observation times must be multiples of the time step ({dt:.3f} days, a whole number of steps per {period_days}-day stress period)")
    obs_step = np.round(obs_step).astype(int)
    obs_index = [index[cell_of(grid, x, y)] for x, y, _ in obs_xyt]

    n_sources, n_release = 2, 4
    source_index = [index[tuple(cell)] for cell in sources_rc]
    C = np.zeros((len(cells), n_sources * n_release))                                # one column per (source, period)
    G = np.zeros((len(obs_xyt), n_sources * n_release))
    for step in range(1, n_periods * steps_per_period + 1):
        period = (step - 1) // steps_per_period                                      # the period this step lies in
        source_term = np.zeros_like(C)
        if period < n_release:
            for s in range(n_sources):
                source_term[source_index[s], n_release * s + period] = 1.0 / water_volume   # 1 kg/day
        C = C + dt * (A @ C + source_term)
        for k in np.nonzero(obs_step == step)[0]:
            G[k] = C[obs_index[k]]
    return G


def forward_case3(G, fluxes):
    """AI GENERATED FUNCTION - Concentrations (m, N_e) at the observations for release fluxes (8, N_e) in kg/day.

    The problem is linear by construction (the transport equation is linear in the sources), so the whole
    forward model is one matrix product. Superposition holds exactly: g(a + b) = g(a) + g(b).
    """
    return G @ fluxes


# -------------------------------------------------- optional: real MT3D ----
class Mt3dCase3:
    """AI GENERATED FUNCTION - The real MT3D-USGS model of Case 3, as a forward model X (8, N_e) -> concentrations (m, N_e).

    Needs the executable `exe` (Model/mt3d-usgs_1.1.0_64.exe is a Windows program: use cmd_prefix=["wine"] on Linux).
    The flow field is not recomputed: MT3D reads the shipped link file mt3d_link.ftl that MODFLOW wrote.
    Each member gets its own copy of the model files (ExternalProgramModel); write_input rewrites the
    source-sink (.ssm) file with the member's fluxes, MT3D runs, and read_output reads the binary
    concentration file (with flopy) at the observation cells and times. The Examples/ folder is never written to.
    """

    def __init__(self, case_dir, exe, work_root, cmd_prefix=None, n_workers=4, timeout_s=120):
        """AI GENERATED FUNCTION - Read the Case 3 grid, observation wells and sources, and set up the MT3D template."""
        self.grid = AyvazGrid.from_case_dir(case_dir)
        self.obs = np.loadtxt(Path(case_dir) / "Obs.txt")
        self.sources_rc = [(3, 3), (3, 6)]           # S1_loc, S2_loc of Case3/Mod.py ([row, col, layer], 1-based)
        template_dir = Path(work_root) / "template"
        template_dir.mkdir(parents=True, exist_ok=True)
        files = Path(case_dir) / "Model" / "ModelFiles"
        for name in ["Ayvaz_trans.nam", "Ayvaz_trans.btn", "Ayvaz_trans.adv", "Ayvaz_trans.dsp",
                     "Ayvaz_trans.gcg", "mt3d_link.ftl"]:
            shutil.copy(files / name, template_dir / name)
        shutil.copy(exe, template_dir / "mt3d.exe")
        self.model = ExternalProgramModel(
            template_dir, self.write_input, ["mt3d.exe", "Ayvaz_trans.nam"], self.read_output,
            work_root=Path(work_root) / "members", n_workers=n_workers, cmd_prefix=cmd_prefix, timeout_s=timeout_s,
            check=self.check_normal_termination, clear_before_run=["MT3D001.UCN", "MT3D001.MAS", "Ayvaz_trans.ssm"])

    def __call__(self, X):
        """AI GENERATED FUNCTION - Concentrations at the observations for every column of X."""
        return self.model(X)

    def write_input(self, member_dir, fluxes, n_periods=10):
        """AI GENERATED FUNCTION - Write member_dir/Ayvaz_trans.ssm: the 8 fluxes (kg/day) in periods 1-4, zero after."""
        fluxes = np.asarray(fluxes, dtype=float)
        lines = [" F F F F F F F F F F F F F F F F", "        15"]
        for period in range(n_periods):
            lines.append(f"         2         0 # stress period {period + 1}")
            for source, (row, col) in enumerate(self.sources_rc):
                flux = fluxes[4 * source + period] if period < 4 else 0.0
                # layer, row, column (1-based), mass loading kg/day, source type 15; fixed columns (3I10, F10.0, I10)
                lines.append(f"         1{row + 1:10d}{col + 1:10d}{flux:10.2f}{15:10d}")
        (Path(member_dir) / "Ayvaz_trans.ssm").write_text("\n".join(lines) + "\n")

    @staticmethod
    def check_normal_termination(member_dir, completed):
        """AI GENERATED FUNCTION - Raise if MT3D did not finish normally (it can exit 0 after an error)."""
        if "Program completed" not in completed.stdout:
            raise RuntimeError("MT3D did not report 'Program completed':\n" + completed.stdout[-500:])

    def read_output(self, member_dir):
        """AI GENERATED FUNCTION - Concentrations at the observation cells and times from member_dir/MT3D001.UCN."""
        import flopy.utils as flopy_utils
        concentration_file = flopy_utils.UcnFile(str(Path(member_dir) / "MT3D001.UCN"))
        times = np.array(concentration_file.get_times())
        concentration = concentration_file.get_alldata()          # (n_times, layers, rows, cols)
        concentration_file.close()
        values = []
        for x, y, _, t, _ in self.obs:
            row, col = cell_of(self.grid, x, y)
            saved = np.nonzero(times == t)[0]
            if len(saved) == 0:
                raise ValueError(f"MT3D saved no concentrations at the observation time {t:g} days (saved times: {times.tolist()})")
            values.append(concentration[saved[0], 0, row, col])
        return np.array(values)


# ------------------------- MT3D unit responses: a wine-free copy of the real model ----
G_MT3D_FILE = Path(__file__).parent / "data" / "case3_G_mt3d.npz"


def mt3d_unit_responses(mt3d):
    """AI GENERATED FUNCTION - G_mt3d (m, 8) from the real MT3D: one run per column, 1 kg/day from one source in one period.

    mt3d is a working Mt3dCase3. Column order is the same as `unit_responses` (S1 periods 1-4, then S2 periods 1-4).
    MT3D's TVD advection is not exactly linear, so G_mt3d @ fluxes only approximates a full MT3D run with those fluxes.
    """
    return mt3d(np.eye(8))


def save_mt3d_unit_responses(G_mt3d, obs_xyt, source_text, path=G_MT3D_FILE):
    """AI GENERATED FUNCTION - Save G_mt3d with the observation order (x, y, time) and a provenance note."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, G=G_mt3d, obs_xyt=np.asarray(obs_xyt, dtype=float), provenance=np.array(source_text))


def load_mt3d_unit_responses(path=G_MT3D_FILE):
    """AI GENERATED FUNCTION - (G_mt3d, obs_xyt, provenance) from the committed file; needs no wine."""
    with np.load(path) as saved:
        return saved["G"], saved["obs_xyt"], str(saved["provenance"])


# ----------------------- stored runs of the real MT3D inversion (the "store the runs" pattern) ----
ESMDA_RUN_FILE = Path(__file__).parent / "data" / "case3_mt3d_esmda_run.npz"


def save_esmda_runs(runs, provenance, path=ESMDA_RUN_FILE):
    """AI GENERATED FUNCTION - Save named EsmdaResult objects (X_history, Y_history, alphas, rmse_obs, aes) and a provenance note."""
    arrays = {"provenance": np.array(provenance)}
    for name, result in runs.items():
        arrays[f"{name}__X_history"] = np.array(result.X_history)
        arrays[f"{name}__Y_history"] = np.array(result.Y_history)
        arrays[f"{name}__alphas"] = np.asarray(result.alphas)
        arrays[f"{name}__rmse_obs"] = np.array(result.metrics["rmse_obs"])
        arrays[f"{name}__aes"] = np.array(result.metrics["aes"])
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, **arrays)


def load_esmda_runs(path=ESMDA_RUN_FILE):
    """AI GENERATED FUNCTION - ({name: EsmdaResult}, provenance) from the committed file; needs no wine."""
    runs = {}
    with np.load(path) as saved:
        for name in sorted({key.split("__")[0] for key in saved.files if "__" in key}):
            runs[name] = EsmdaResult(
                X_history=list(saved[f"{name}__X_history"]), Y_history=list(saved[f"{name}__Y_history"]),
                alphas=saved[f"{name}__alphas"],
                metrics={"rmse_obs": list(saved[f"{name}__rmse_obs"]), "aes": list(saved[f"{name}__aes"])})
        return runs, str(saved["provenance"])
