"""Stand-in for the MODFLOW model of Case 2 (five-zone hydraulic conductivity), Todaro et al. (2022) Sec. 4.2.

MODFLOW solves steady groundwater flow on a grid. For one layer of constant thickness the
equation is: for every active cell, the flow in from its four neighbours (plus any well) is zero,

    sum over neighbours of  C * (h_neighbour - h_cell)  +  Q_well = 0,

where C = K * thickness * (face width / distance between cell centres) is the conductance of the
cell-to-cell link. This module solves exactly that with a sparse matrix. The grid, the
constant-head cells and the well are read from the same MODFLOW text files that the real model uses,
so the stand-in and MODFLOW describe the same aquifer.

Grid convention (as MODFLOW and Case2/Mod.py): row 0 is the top (north) row, column 0 the left.
A cell at row r, column c has its centre at x = (c + 0.5) delr and y = (nrow - r - 0.5) delc.
Heads and conductivities are in metres and metres per day.
"""
import math
import shutil
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.sparse import lil_matrix
from scipy.sparse.linalg import spsolve

from esmda_lib import ExternalProgramModel


# ----------------------------------------------------------- reading files ----
def _data_lines(path):
    """AI GENERATED FUNCTION - The lines of a MODFLOW file with comments (# ...) and blanks removed."""
    lines = []
    for line in Path(path).read_text().splitlines():
        line = line.split("#")[0].strip()
        if line:
            lines.append(line)
    return lines


def _read_constant(path, name):
    """AI GENERATED FUNCTION - The number on the 'CONSTANT value #name' line of a .dis file."""
    for line in Path(path).read_text().splitlines():
        if line.startswith("CONSTANT") and f"#{name}" in line:
            return float(line.split()[1])
    raise ValueError(f"no CONSTANT line for {name} in {path}")


def _read_ibound(path, n_rows):
    """AI GENERATED FUNCTION - The ibound array (n_rows, n_cols) from a .bas file (FREE format, one layer)."""
    lines = Path(path).read_text().splitlines()
    start = next(i for i, line in enumerate(lines) if line.startswith("INTERNAL")) + 1
    return np.array([[int(v) for v in line.split()] for line in lines[start:start + n_rows]])


def _read_cell_list(path):
    """AI GENERATED FUNCTION - The rows of a .chd or .wel file: (layer, row, col, value[, value]), 1-based."""
    lines = _data_lines(path)           # lines[0]: max count, lines[1]: count of this stress period
    n_cells = int(lines[1].split()[0])
    return [[float(v) for v in line.split()] for line in lines[2:2 + n_cells]]


@dataclass
class AyvazGrid:
    """AI GENERATED FUNCTION - The Ayvaz (2010) aquifer: zones, cell size and boundary conditions.

    zone: (nrow, ncol) integer zone id of each cell, 0 = inactive cell.
    chd_cells: list of (row, col) constant-head cells, 0-based; chd_heads: their heads (m).
    well_cell: (row, col) of the pumping well; well_rate: m3/day, negative = extraction.
    Case 3 has no well (flow is driven by the constant heads alone): well_cell is None and well_rate 0.
    """
    zone: np.ndarray
    delr: float
    delc: float
    thickness_m: float
    chd_cells: list
    chd_heads: np.ndarray
    well_cell: tuple
    well_rate: float

    @property
    def active(self):
        """AI GENERATED FUNCTION - Boolean (nrow, ncol): True where the cell is part of the aquifer."""
        return self.zone > 0

    @classmethod
    def from_case_dir(cls, case_dir):
        """AI GENERATED FUNCTION - Read the grid from <case_dir>/Model (Kfield_indices.txt and ModelFiles/Ayvaz_flow.*), for Case 2 or Case 3."""
        model_dir = Path(case_dir) / "Model"
        files = model_dir / "ModelFiles"
        zone = np.loadtxt(model_dir / "Kfield_indices.txt", dtype=int)

        ibound = _read_ibound(files / "Ayvaz_flow.bas", zone.shape[0])
        if not np.array_equal(ibound > 0, zone > 0):
            raise ValueError("ibound in Ayvaz_flow.bas does not match the zeros in Kfield_indices.txt")

        chd = _read_cell_list(files / "Ayvaz_flow.chd")
        well_file = files / "Ayvaz_flow.wel"
        well = _read_cell_list(well_file)[0] if well_file.exists() else None
        return cls(zone=zone,
                   delr=_read_constant(files / "Ayvaz_flow.dis", "delr"),
                   delc=_read_constant(files / "Ayvaz_flow.dis", "delc"),
                   thickness_m=(_read_constant(files / "Ayvaz_flow.dis", "model_top")
                                - _read_constant(files / "Ayvaz_flow.dis", "botm layer 1")),
                   chd_cells=[(int(row) - 1, int(col) - 1) for _, row, col, _, _ in chd],
                   chd_heads=np.array([head_start for *_, head_start, _ in chd]),
                   well_cell=None if well is None else (int(well[1]) - 1, int(well[2]) - 1),
                   well_rate=0.0 if well is None else well[3])


# ------------------------------------------------------------------ solve ----
def _conductivity_field(grid, K_zone):
    """AI GENERATED FUNCTION - K of every cell (nrow, ncol) from the five zone values; 0 in inactive cells."""
    K_zone = np.asarray(K_zone, dtype=float)
    K_cell = np.zeros(grid.zone.shape)
    for zone_id, K in enumerate(K_zone, start=1):
        K_cell[grid.zone == zone_id] = K
    return K_cell


def _links(grid, K_cell):
    """AI GENERATED FUNCTION - Every link between two neighbouring active cells.

    Returns a list of (cell_a, cell_b, K_link, axis) with cells as (row, col), a above or left of b,
    axis "x" (a is left of b) or "y" (a is above b). K_link is the harmonic mean of the two K values
    (the right average for flow in series).
    """
    n_rows, n_cols = grid.zone.shape
    links = []
    for row in range(n_rows):
        for col in range(n_cols):
            if not grid.active[row, col]:
                continue
            for d_row, d_col, axis in [(0, 1, "x"), (1, 0, "y")]:
                row_b, col_b = row + d_row, col + d_col
                if row_b >= n_rows or col_b >= n_cols or not grid.active[row_b, col_b]:
                    continue
                K_a, K_b = K_cell[row, col], K_cell[row_b, col_b]
                links.append(((row, col), (row_b, col_b), 2 * K_a * K_b / (K_a + K_b), axis))
    return links


def _conductance(grid, K_link, axis, thickness_m):
    """AI GENERATED FUNCTION - C = K * thickness * (face width / distance between centres) for one link (m2/day)."""
    width, distance = (grid.delc, grid.delr) if axis == "x" else (grid.delr, grid.delc)
    return K_link * thickness_m * width / distance


def steady_heads(grid, K_zone, thickness_m=30.0):
    """AI GENERATED FUNCTION - Steady-state heads (nrow, ncol) in m for the five zone conductivities K_zone (m/day).

    One linear equation per free active cell (flow in = 0, with the well as an outflow);
    constant-head cells are known and move to the right-hand side. Inactive cells get NaN.
    """
    K_cell = _conductivity_field(grid, K_zone)
    known = dict(zip(grid.chd_cells, grid.chd_heads))
    free = [(row, col) for row, col in zip(*np.nonzero(grid.active)) if (row, col) not in known]
    index = {cell: i for i, cell in enumerate(free)}

    A = lil_matrix((len(free), len(free)))
    b = np.zeros(len(free))
    for cell_a, cell_b, K_link, axis in _links(grid, K_cell):
        C = _conductance(grid, K_link, axis, thickness_m)
        for me, other in [(cell_a, cell_b), (cell_b, cell_a)]:
            if me in known:
                continue
            # Cell equation: sum over links of C (h_other - h_me) + Q_well = 0, rearranged to A h = b.
            A[index[me], index[me]] += C
            if other in known:
                b[index[me]] += C * known[other]
            else:
                A[index[me], index[other]] -= C
    if grid.well_cell in index:
        b[index[grid.well_cell]] += grid.well_rate   # Q < 0 (pumping) lowers the right-hand side, so lowers the head

    heads = np.full(grid.zone.shape, np.nan)
    heads[tuple(zip(*free))] = spsolve(A.tocsr(), b)
    for cell, head in known.items():
        heads[cell] = head
    return heads


def cell_of(grid, x, y):
    """AI GENERATED FUNCTION - (row, col), 0-based, of the cell containing the point (x, y) m, as in Mod.py.

    column = ceil(x / delr), row = nrow - floor(y / delc), both 1-based as in MODFLOW.
    """
    # Note: x = 0 or y = 0 would give index -1 (same mapping as Mod.py; fine for the shipped points).
    n_rows = grid.zone.shape[0]
    return n_rows - math.floor(y / grid.delc) - 1, math.ceil(x / grid.delr) - 1


def heads_at(grid, heads, xy):
    """AI GENERATED FUNCTION - Heads (m) at points xy (m, 2) of (x, y) in metres, using the cell mapping of Case2/Mod.py.

    column = ceil(x / delr), row = nrow - floor(y / delc), both 1-based as in MODFLOW.
    """
    return np.array([heads[cell_of(grid, x, y)] for x, y in xy])


def boundary_inflow(grid, heads, K_zone, thickness_m=30.0):
    """AI GENERATED FUNCTION - Net flow (m3/day) into the aquifer through the constant-head cells.

    In steady state this equals the pumping rate (the water the well removes must enter somewhere).
    """
    K_cell = _conductivity_field(grid, K_zone)
    boundary = set(grid.chd_cells)
    inflow = 0.0
    for cell_a, cell_b, K_link, axis in _links(grid, K_cell):
        C = _conductance(grid, K_link, axis, thickness_m)
        if cell_a in boundary:
            inflow += C * (heads[cell_a] - heads[cell_b])
        if cell_b in boundary:
            inflow += C * (heads[cell_b] - heads[cell_a])
    return inflow


def face_flows(grid, heads, K_zone):
    """AI GENERATED FUNCTION - Water flow (m3/day) across every face between two active cells.

    Returns a list of (cell_a, cell_b, Q, axis): the cells as (row, col), axis "x" (a is left of b)
    or "y" (a is above b), and Q > 0 when the water goes from a to b. A solute scheme needs these
    face values, not the cell averages of `darcy_velocity`.
    """
    K_cell = _conductivity_field(grid, K_zone)
    flows = []
    for cell_a, cell_b, K_link, axis in _links(grid, K_cell):
        Q = _conductance(grid, K_link, axis, grid.thickness_m) * (heads[cell_a] - heads[cell_b])
        flows.append((cell_a, cell_b, Q, axis))
    return flows


def darcy_velocity(grid, heads, K_zone, porosity=None):
    """AI GENERATED FUNCTION - Cell-centred flow velocity (vx, vy), two (nrow, ncol) arrays in m/day.

    Sign convention: vx is positive towards +x (east, increasing column), vy positive towards +y
    (north, up the page, decreasing row).
    Darcy's law across each cell face gives q = K_link * (head drop) / distance. A cell's velocity on
    one axis is the mean of its two face fluxes (the cell-centred convention of MODFLOW post-processing
    and MT3D). A face on the domain edge or next to an inactive cell is a no-flow face and counts as
    zero flux, so a cell against a wall gets half of its one open face's flux. Inactive cells get 0.
    With porosity=None this is the Darcy flux q; with a porosity it is the pore-water velocity
    q / porosity, which is what moves a solute.
    """
    K_cell = _conductivity_field(grid, K_zone)
    face_flux_sum = {"x": np.zeros(grid.zone.shape), "y": np.zeros(grid.zone.shape)}
    for (row_a, col_a), (row_b, col_b), K_link, axis in _links(grid, K_cell):
        drop = heads[row_a, col_a] - heads[row_b, col_b]       # a is left of / above b
        if axis == "x":
            q = K_link * drop / grid.delr                      # towards +x when a is higher
        else:
            q = -K_link * drop / grid.delc                     # +y is up, a is above b
        for row, col in [(row_a, col_a), (row_b, col_b)]:
            face_flux_sum[axis][row, col] += q
    vx = face_flux_sum["x"] / 2
    vy = face_flux_sum["y"] / 2
    if porosity is not None:
        vx, vy = vx / porosity, vy / porosity
    return vx, vy


# ------------------------------------------------- optional: real MODFLOW ----
class ModflowCase2:
    """AI GENERATED FUNCTION - The real MODFLOW-2005 model of Case 2, as a forward model X (5, N_e) -> heads (11, N_e).

    Needs the executable `exe` (Model/mf2005dbl.exe is a Windows program: use cmd_prefix=["wine"] on Linux).
    A template folder is made once under work_root from Model/ModelFiles; each ensemble member then
    gets its own copy (ExternalProgramModel), so parallel runs never share files. Per member, write_input
    rewrites the hydraulic-conductivity block of the .lpf file, MODFLOW runs, and read_output
    reads the binary head file (with flopy) at the observation cells. The Examples/ folder is never written to.
    """

    def __init__(self, case_dir, exe, work_root, cmd_prefix=None, n_workers=4, timeout_s=None):
        """AI GENERATED FUNCTION - Read the Case 2 grid and observation points and set up the MODFLOW template."""
        self.grid = AyvazGrid.from_case_dir(case_dir)
        self.obs_xy = np.loadtxt(Path(case_dir) / "Obs.txt")[:, :2]
        template_dir = Path(work_root) / "template"
        template_dir.mkdir(parents=True, exist_ok=True)
        for source in (Path(case_dir) / "Model" / "ModelFiles").glob("Ayvaz_flow.*"):
            if source.suffix not in (".hds", ".list", ".chk"):
                shutil.copy(source, template_dir / source.name)
        shutil.copy(exe, template_dir / "mf2005dbl.exe")
        self.model = ExternalProgramModel(
            template_dir, self.write_input, ["mf2005dbl.exe", "Ayvaz_flow.nam"], self.read_output,
            work_root=Path(work_root) / "members", n_workers=n_workers, cmd_prefix=cmd_prefix, timeout_s=timeout_s,
            check=self.check_normal_termination, clear_before_run=["Ayvaz_flow.hds", "Ayvaz_flow.list"])

    def __call__(self, X):
        """AI GENERATED FUNCTION - Heads at the 11 observation cells for every column of X."""
        return self.model(X)

    def write_input(self, member_dir, K_zone):
        """AI GENERATED FUNCTION - Replace the hk array in member_dir/Ayvaz_flow.lpf by the zone values K_zone."""
        lpf_path = Path(member_dir) / "Ayvaz_flow.lpf"
        lines = lpf_path.read_text().splitlines()
        first = next(i for i, line in enumerate(lines) if line.startswith("INTERNAL")) + 1
        K_cell = _conductivity_field(self.grid, K_zone)
        rows = ["".join(f"{K:15.6E}" for K in row) for row in K_cell]
        lpf_path.write_text("\n".join(lines[:first] + rows + lines[first + len(rows):]) + "\n")

    @staticmethod
    def check_normal_termination(member_dir, completed):
        """AI GENERATED FUNCTION - Raise if MODFLOW did not finish normally (it can exit 0 after an error)."""
        if "Normal termination" not in completed.stdout:
            raise RuntimeError("MODFLOW did not report 'Normal termination':\n" + completed.stdout[-500:])

    def read_output(self, member_dir):
        """AI GENERATED FUNCTION - Heads at the observation points from member_dir/Ayvaz_flow.hds."""
        import flopy.utils as flopy_utils
        head_file = flopy_utils.HeadFile(str(Path(member_dir) / "Ayvaz_flow.hds"))
        heads = head_file.get_data()[0]
        head_file.close()
        return heads_at(self.grid, heads, self.obs_xy)
