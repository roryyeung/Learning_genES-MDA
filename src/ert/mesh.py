"""The R2 mesh of the Run 10 training data, and its 100 ohm.m forward model.

The surrogate learned R2's response on one particular mesh, so R2 must run on that same mesh.
The local R2_library (copied from ML_for_ERT_R2's main branch) builds a slightly different mesh
from the one the Run 10 generator used in November 2026. Two things changed later in that repo:

1. Electrode columns. Run 10 put inner electrode k (k = 0 ... 45) on mesh column
   14 + 18 k. Electrode 2 (k = 0, column 14) sits on the innermost left padding node, x = -2.0 m;
   electrodes 3-46 sit at x = 4.25 ... 197.75 m, every 4.5 m; only electrode 47 (k = 45, column
   824) is in the right padding, at x = 969.75 m. The remotes (electrodes 1 and 48) are at
   x = -2030 and 2229.75 m. main changed this on 2026-12-07 (commit
   de58a55). run10_electrode_columns gives the Run 10 columns.
2. Bottom padding. Run 10's 8 padding nodes were at 24.75 + (0.25 * 8 * i)**2 m; the
   formula changed on 2026-11-25 (commit 388f08c). run10_z_nodes gives the Run 10 nodes.

Both are confirmed by the data: with them, the cell centres of R2's forward_model.dat equal
Run 12's mesh_positions.npy, and R2 reproduces the stored test pseudosections to about 3e-7
in ln(rho_a) (tests/test_ert_box.py).

R2 echoes its resistivity model into forward_model.dat. The 100 ohm.m run gives the cell
centres (x, z) in R2's element order; every member's res.dat is this table with its box drawn
in, exactly as the generator did. That run takes 1-2 minutes, so it is cached under
<repo>/.cache/ert, in a folder named by a hash of its R2.in and protocol.dat.
"""
import contextlib
import hashlib
import io
import shutil
import tempfile
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from R2_library.generators import create_protocol_file, generate2DSurvey
from R2_library.utilities import run_r2

REPO_ROOT = Path(__file__).resolve().parents[2]
R2_EXE = REPO_ROOT / "solver_binaries" / "R2" / "R2.e"
CACHE_DIR = REPO_ROOT / ".cache" / "ert"
X_PADDING_NODES = 14
Z_PADDING_NODES = 8


def run10_electrode_columns(survey):
    """AI GENERATED FUNCTION - Electrode mesh columns (1-based, padded mesh) as in the Run 10 data.

    Pole-pole: electrode 1 and the last electrode (the remotes) sit on the outermost columns.
    Inner electrode k sits on column 14 + k * round((n_nodes - 1) / (n_electrodes - 3)), the
    arithmetic of _generate_electrode_sequence in ML_for_ERT_R2 at Run 10 time.
    For Run 10: [1, 14, 32, ..., 824, 828].
    """
    spacing = round((survey.length_nodes - 1) / (survey.n_electrodes - 3))
    inner = [X_PADDING_NODES + k * spacing for k in range(survey.n_electrodes - 2)]
    return [1] + inner + [survey.length_nodes + 2 * X_PADDING_NODES]


def run10_z_nodes(survey):
    """AI GENERATED FUNCTION - Mesh node depths (m, positive down) as in the Run 10 data.

    The survey nodes every cell_m from 0 m, then 8 padding nodes at deepest + (cell_m * 8 i)**2,
    i = 1 ... 8. For Run 10: 0, 0.25, ..., 24.75, 28.75, ..., 280.75 (108 nodes).
    """
    nodes = [i * survey.cell_m for i in range(survey.depth_nodes)]
    deepest = nodes[-1]
    for i in range(1, Z_PADDING_NODES + 1):
        nodes.append(float(round(deepest + (survey.cell_m * i * 8) ** 2, 3)))
    return nodes


def make_mesh(survey):
    """AI GENERATED FUNCTION - R2_library mesh (Survey2dStructuredMesh) of the survey.

    survey.run10_mesh (the default): laid out as Run 10, which the surrogate needs.
    Otherwise: R2_library's default layout (14 + 14 padding columns, 8 padding rows, evenly
    spaced electrodes from the first survey node, remotes at the mesh ends).
    """
    if not survey.run10_mesh:
        return generate2DSurvey(survey_length_nodes=survey.length_nodes, survey_depth_nodes=survey.depth_nodes,
                                num_electrodes=survey.n_electrodes, cell_width=survey.cell_m,
                                cell_depth=survey.cell_m, electrode_sequence="plpl")
    r2_mesh = generate2DSurvey(survey_length_nodes=survey.length_nodes, survey_depth_nodes=survey.depth_nodes,
                               num_electrodes=survey.n_electrodes, cell_width=survey.cell_m,
                               cell_depth=survey.cell_m, electrode_sequence=run10_electrode_columns(survey))
    r2_mesh.set_z_coords(run10_z_nodes(survey))
    return r2_mesh


def write_r2_in(directory, r2_mesh):
    """AI GENERATED FUNCTION - Write R2.in for r2_mesh into directory.

    R2_library warns that singularity removal is on. It is valid here (flat surface,
    half-space) and is the setting the training data used, so the warning is silenced.
    """
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        r2_mesh.write_to_file(str(directory))


def write_protocol(directory, survey):
    """AI GENERATED FUNCTION - Write protocol.dat as the generator does; return the number of measurements.

    Pole-pole, all N-A pairs: 1035 measurements for 48 electrodes.
    """
    with contextlib.redirect_stdout(io.StringIO()):          # create_protocol_file prints its lists
        protocol = create_protocol_file(survey.n_electrodes, mode=survey.sequence)
    path = Path(directory) / "protocol.dat"
    with open(path, "w", encoding="utf-8") as file:
        file.write(f"{protocol.shape[0]}\n")
    protocol.to_csv(path, index=True, header=False, mode="a", sep=" ")
    return protocol.shape[0]


def read_forward_model(path):
    """AI GENERATED FUNCTION - forward_model.dat or res.dat -> DataFrame x, z (m), resis (ohm.m), log10(resis)."""
    return pd.read_csv(path, header=None, sep=r"\s+", names=["x", "z", "resis", "log10(resis)"])


def write_res_dat(path, forward_model):
    """AI GENERATED FUNCTION - Write res.dat in the generator's exact format (box_model.py line 423).

    One line per mesh cell, in R2's element order: "   x   z   resis   log10(resis)", each as
    {:.5E}. The same text as the generator's row-by-row loop, written in one go.
    """
    lines = [f"   {x:.5E}   {z:.5E}   {resis:.5E}   {log10_resis:.5E}\n"
             for x, z, resis, log10_resis in zip(forward_model["x"], forward_model["z"],
                                                  forward_model["resis"], forward_model["log10(resis)"])]
    Path(path).write_text("".join(lines))


def background_inputs(directory, survey):
    """AI GENERATED FUNCTION - Write R2.e, protocol.dat and R2.in of the uniform-background run."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    shutil.copy(R2_EXE, directory / "R2.e")
    write_protocol(directory, survey)
    r2_mesh = make_mesh(survey)
    r2_mesh.create_region(1, (r2_mesh.numnp_x - 1) * (r2_mesh.numnp_z - 1), survey.background_ohm_m)
    write_r2_in(directory, r2_mesh)


def background_dir(survey, cache_dir=CACHE_DIR, timeout_s=1800):
    """AI GENERATED FUNCTION - Folder of the cached uniform-background R2 run; runs R2 once if it is missing.

    The folder name holds a hash of R2.in and protocol.dat, so a changed survey or mesh never
    reuses an old run. R2 runs in a temporary folder that is renamed only after run_r2 has
    checked the run (R2.out says "ended normally", every measurement present).
    """
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix="background_staging_", dir=cache_dir))   # private to this process
    try:
        background_inputs(staging, survey)
        key = hashlib.sha1((staging / "R2.in").read_bytes() + (staging / "protocol.dat").read_bytes()).hexdigest()[:12]
        final = cache_dir / f"background_{key}"
        if final.exists():
            return final
        n_measurements = int((staging / "protocol.dat").read_text().split()[0])
        run_r2(staging, expected_measurements=n_measurements, timeout_s=timeout_s)
        try:
            staging.rename(final)
        except OSError:                    # another process finished the same run first
            if not final.exists():
                raise
        return final
    finally:
        shutil.rmtree(staging, ignore_errors=True)


def with_resistivity(forward_model, resistivity):
    """AI GENERATED FUNCTION - Copy of the forward-model table with resis = resistivity (ohm.m, one per cell)."""
    result = forward_model.copy()
    result["resis"] = resistivity
    result["log10(resis)"] = np.log10(resistivity)
    return result


def background_forward_model(survey, cache_dir=CACHE_DIR):
    """AI GENERATED FUNCTION - DataFrame of the uniform-background forward_model.dat (88489 cells for Run 10).

    Columns x, z (m, cell centres, z negative down), resis (ohm.m), log10(resis).
    """
    return read_forward_model(background_dir(survey, cache_dir) / "forward_model.dat")
