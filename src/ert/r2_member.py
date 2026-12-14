"""R2 as the forward model: one R2 run per ensemble member (MeshR2; BoxR2 is the buried-box case).

Each member runs in its own folder work_root/members/member_{j:04d} (ExternalProgramModel), so
parallel runs never share files. Per member:

    write_input   u (5,) -> box drawn on the 100 ohm.m forward model -> res.dat
    R2.e          reads R2.in (which names res.dat) and protocol.dat, writes R2_forward.dat
    check_r2_run  R2 exits with status 0 even after a FATAL error, so R2.out must say
                  "R2 ended normally" and R2_forward.dat must hold every measurement
    read_output   ln(rho_a) on the 1034 valid cells (surrogate.data_vector_from_r2)

The template folder holds R2.e, protocol.dat and R2.in, set up as the generator set up each
training sample (R2_library/box_model.py lines 330-356). One run on the Run 10 survey takes
about 1-2 minutes on a laptop core.
"""
import shutil
from pathlib import Path

import numpy as np

from esmda_lib import ExternalProgramModel
from ert import mesh
from ert.box import render_box
from ert.surrogate import data_vector_from_r2, read_r2_table, valid_mask

R2_END_TEXT = "R2 ended normally"
R2_OUTPUT_FILES = ["R2.out", "R2_forward.dat", "forward_model.dat", "forward_model.vtk",
                   "electrodes.dat", "electrodes.vtk"]


def prepare_template(template_dir, survey):
    """AI GENERATED FUNCTION - Write R2.e, protocol.dat and R2.in (reading res.dat) into template_dir.

    Returns the number of measurements (1035 for Run 10).
    """
    template_dir = Path(template_dir)
    template_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy(mesh.R2_EXE, template_dir / "R2.e")
    n_measurements = mesh.write_protocol(template_dir, survey)
    r2_mesh = mesh.make_mesh(survey)
    r2_mesh.import_res_file("res.dat")
    mesh.write_r2_in(template_dir, r2_mesh)
    return n_measurements


def check_r2_run(member_dir, completed, n_measurements):
    """AI GENERATED FUNCTION - Raise RuntimeError unless the R2 run in member_dir finished normally.

    completed: the subprocess.CompletedProcess of the run. Checks that "FATAL" is in neither
    the console output nor R2.out, that R2.out contains "R2 ended normally", and that
    R2_forward.dat declares and holds n_measurements rows.
    """
    member_dir = Path(member_dir)
    out_path = member_dir / "R2.out"
    log = out_path.read_text(errors="replace") if out_path.exists() else ""
    if "FATAL" in (completed.stdout or "") or "FATAL" in log:
        raise RuntimeError(f"R2 reported a FATAL error in {member_dir}:\n{log[-500:]}")
    if R2_END_TEXT not in log:
        raise RuntimeError(f"R2.out in {member_dir} does not say '{R2_END_TEXT}':\n{log[-500:]}")
    forward_path = member_dir / "R2_forward.dat"
    lines = forward_path.read_text().split("\n") if forward_path.exists() else []
    lines = [line for line in lines if line.strip()]
    declared = int(lines[0].split()[0]) if lines else 0
    if not (declared == len(lines) - 1 == n_measurements):
        raise RuntimeError(f"R2_forward.dat in {member_dir} declares {declared} measurements and holds "
                           f"{max(len(lines) - 1, 0)}; expected {n_measurements}")


def ln_apparent_resistivity(member_dir):
    """AI GENERATED FUNCTION - ln(rho_a) of every measurement of a run, in protocol order (R2-only surveys)."""
    return np.log(read_r2_table(member_dir)[:, 2].astype(np.float64))


class MeshR2(ExternalProgramModel):
    """AI GENERATED FUNCTION - R2 forward model of any parameterisation: params (N_p, N_e) -> data (m, N_e).

    survey: run12_config.Survey (SURVEY for the surrogate's mesh, SMALL_SURVEY for the 50 m case).
    render_fn(background, params): the member's forward-model table (DataFrame as read_forward_model),
    e.g. the box, lens or pixel map drawn on the background. read_data(member_dir): the data vector
    of a finished run; the default is ln(rho_a) of every measurement in protocol order.
    work_root: a scratch folder (template/ and members/ go in it). n_workers: parallel R2 runs
    (one core each). timeout_s: per run, in seconds (also for the background run). cache_dir: where
    the uniform-background run is cached. cmd_prefix is put before ./R2.e for the member runs
    only; R2.e is a Linux binary, so it is normally None.
    """

    def __init__(self, survey, render_fn, work_root, read_data=None, n_workers=4, cmd_prefix=None,
                 timeout_s=1800, cache_dir=mesh.CACHE_DIR):
        """AI GENERATED FUNCTION - Store the survey, the renderer that writes R2 inputs, and the run settings."""
        self.survey = survey
        self.render_fn = render_fn
        self.read_data = read_data or ln_apparent_resistivity
        template_dir = Path(work_root) / "template"
        self.n_measurements = prepare_template(template_dir, survey)
        self.background = mesh.read_forward_model(
            mesh.background_dir(survey, cache_dir, timeout_s) / "forward_model.dat")
        r2_mesh = mesh.make_mesh(survey)
        self.electrode_x = np.array([r2_mesh.x_coords[column - 1] for _, column, _ in r2_mesh.electrodes])
        super().__init__(template_dir, self.write_input, ["./R2.e"], self.read_output,
                         work_root=Path(work_root) / "members", n_workers=n_workers, cmd_prefix=cmd_prefix,
                         check=self.check, timeout_s=timeout_s, clear_before_run=R2_OUTPUT_FILES + ["res.dat"])

    def write_input(self, member_dir, params):
        """AI GENERATED FUNCTION - Write member_dir/res.dat: the member's model drawn on the background."""
        mesh.write_res_dat(Path(member_dir) / "res.dat", self.render_fn(self.background, params))

    def check(self, member_dir, completed):
        """AI GENERATED FUNCTION - check_r2_run with this survey's number of measurements."""
        check_r2_run(member_dir, completed, self.n_measurements)

    def read_output(self, member_dir):
        """AI GENERATED FUNCTION - The data vector of the member's run."""
        return self.read_data(member_dir)

    def observation_positions(self):
        """AI GENERATED FUNCTION - (n_measurements, 2): pseudosection midpoint x (m) and pseudo-depth z (m, negative).

        Pole-pole: the midpoint of electrodes N and A, and minus 0.35 times the distance between them
        (the median depth of investigation), for each row of protocol.dat (the default data order).
        """
        protocol = np.loadtxt(Path(self.template_dir) / "protocol.dat", skiprows=1, dtype=int)
        x_n, x_a = self.electrode_x[protocol[:, 2] - 1], self.electrode_x[protocol[:, 3] - 1]
        return np.column_stack([(x_n + x_a) / 2, -0.35 * np.abs(x_a - x_n)])


class BoxR2(MeshR2):
    """AI GENERATED FUNCTION - R2 forward model of the box case: u (5, N_e) -> ln rho_a (1034, N_e).

    A MeshR2 on the Run 10 mesh, with the box drawn by render_box and the data read as the
    training targets were (surrogate.data_vector_from_r2). cfg: run12_config.Run12Config. See
    MeshR2 for work_root, n_workers, cmd_prefix, timeout_s and cache_dir.
    """

    def __init__(self, cfg, work_root, n_workers=4, cmd_prefix=None, timeout_s=1800, cache_dir=mesh.CACHE_DIR):
        """AI GENERATED FUNCTION - Set up the R2 box-case forward model from the box configuration."""
        self.mask = valid_mask(cfg)
        super().__init__(cfg.survey, lambda background, u: render_box(background, u, cfg.survey), work_root,
                         read_data=lambda member_dir: data_vector_from_r2(member_dir, self.mask),
                         n_workers=n_workers, cmd_prefix=cmd_prefix, timeout_s=timeout_s, cache_dir=cache_dir)
