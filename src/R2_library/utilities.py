import shutil
import os
import subprocess
import tempfile
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import warnings

def clear_box_R2_filepath(working_folder,storage_folder,difference_model=False):
    """
    Clears the R2 filepath of any existing files and folders and creates new Input_data and Output_data folders.
    """

    # Clear the working_dir folder
    shutil.rmtree(working_folder)
    os.mkdir(working_folder)
    os.mkdir(os.path.join(working_folder, "Input_data"))
    os.mkdir(os.path.join(working_folder, "Output_data"))

    #Copy the required R2 files to the working directory
    shutil.copy(os.path.join(storage_folder,"R2.e"), working_folder)

    #Handle Difference Modelling Folders
    if difference_model is True:
        os.mkdir(os.path.join(working_folder, "Input_data", "Model1"))
        os.mkdir(os.path.join(working_folder, "Input_data", "Model2"))
        os.mkdir(os.path.join(working_folder, "Output_data", "Model1"))
        os.mkdir(os.path.join(working_folder, "Output_data", "Model2"))

    return working_folder

def copy_r2_solver(source_directory: str, destination_directory: str) -> str:
    """AI GENERATED FUNCTION - Copy the R2 solver folder to destination_directory, safely under concurrency.

    Intended for parallel Slurm segments that all need <working_directory>/r2_storage. The copy is made
    into a temporary sibling folder and then renamed into place, so no process ever sees a half-copied
    R2.e. If destination_directory already exists (including when another process wins the rename),
    it is left untouched. File modes are preserved, so R2.e stays executable.

    Inputs:
    - source_directory: Folder holding the solver files (e.g. <repo>/solver_binaries/R2). Must exist.
    - destination_directory: Folder to create (e.g. <working_directory>/r2_storage). Its parent is
        created if needed. Must be on the same filesystem as its parent for the rename to be atomic.

    Returns:
    - destination_directory

    Raises:
    - FileNotFoundError if source_directory is not a directory.
    """
    if not os.path.isdir(source_directory):
        raise FileNotFoundError(f"R2 solver source folder not found: {source_directory}")
    if os.path.exists(destination_directory):
        return destination_directory

    parent_directory = os.path.dirname(os.path.abspath(destination_directory))
    os.makedirs(parent_directory, exist_ok=True)
    temporary_directory = tempfile.mkdtemp(prefix=".r2_storage_tmp_", dir=parent_directory)
    try:
        shutil.copytree(source_directory, temporary_directory, dirs_exist_ok=True)
        try:
            os.rename(temporary_directory, destination_directory)
        except OSError:
            # Another process renamed its copy into place first; keep theirs.
            if not os.path.isdir(destination_directory):
                raise
    finally:
        shutil.rmtree(temporary_directory, ignore_errors=True)
    return destination_directory

def plot_forward_model(file,xrange=None,zrange=None):
    """
    Plots the forward model from the R2 forward_model.dat file.

    This is intended to be used for troubleshooting forward models
    and verifying that they were created correctly - particularly 
    w.s.t. the boundary cells.

    Inputs:
    file: str
        Path to the forward model file (forward_model.dat).
    xrange: tuple, optional
        Range for the x-axis (min, max). If None, the full range will be used.
    zrange: tuple, optional
        Range for the z-axis (min, max). If None, the full range will be used.  
    
    Outputs:
    Displays a scatter plot of the forward model resistivity distribution.
    """

    # Load the forward model data
    data = pd.read_csv(file, header=None, 
                     #   delim_whitespace=True,
                    #    sep=r"[ ]{2,}"
                        sep=r"[ ]{1,}",
                       names=["X", "Z", "Resistivity","Log10_Resistivity"])
    
    # Plot the forward model
    plt.figure(figsize=(10, 6))
    plt.scatter(data["X"], data["Z"], c=data["Resistivity"], cmap='viridis')
    plt.colorbar(label='Resistivity (Ohm.m)')
    plt.xlabel('X Position (m)')
    plt.ylabel('Z Position (m)')
    plt.title('Forward Model Resistivity Distribution')
    if xrange is not None:
        plt.xlim(xrange)
    if zrange is not None:
        plt.ylim(zrange)
    plt.gca()
    plt.show()

def read_pseudosection_from_file(file_path,mode,x_coords=None,x_idx=None,plot=True):
    """
    Reads the R2 output file and plots the pseudosection based on the specified mode.

    Optionally displays a scatter plot of the pseudosection with color representing the apparent resistivity.

    Inputs:
    file_path: str
        Path to the R2 output file.
    mode: str
        Mode for plotting ("plpl" or "pole-pole").
    x_coords: list, optional
        X coordinates for the x-axis. If None, indexes will be used.
    x_idx: list, optional
        X indices for the x-axis. If None, even spacing will be assumed.
    plot: bool, optional
        Whether to display the plot.

    Outputs:
    data: pandas.DataFrame
        The pseudosection data.
        Columns include (See R2 Documentaton, pg 27 for details): 
        - `j` - the measurement number.
        - `elec(1,k)` - the x position index for the "M" (P+) electrode.
        - `elec(2,k)` - the x position index for the "N" (P-) electrode.
        - `elec(3,k)` - the x position index for the "A" (C+) electrode.
        - `elec(4,k)` - the x position index for the "B" (C-) electrode.
        - `transfer_resistance` - the transfer resistance (Ohm).
        - `calc_apparent_res` - the calculated apparent resistivity by R2 (Ohm.m).
        - `midpoint_x_idx` - the x position index corresponding with "a":
            - for pole pole: the midpoint between the "N" and "A" electrodes.
        - `depth_index` - the depth index for the measurement corresponding with "x": (negative)
            - for pole pole: calculated as the distance between the "N" and "A" electrodes.

    """
    if mode == "plpl" or mode == "pole-pole":
        data = pd.read_csv(file_path, skiprows=1, header=None,
                            sep=r"[ ]{2,}",
                           names=["j", "elec(1,k)", "elec(2,k)", "elec(3,k)", "elec(4,k)", "transfer_resistance", "calc_apparent_res"],
                           index_col="j",
                           engine='python')
                           
        data["midpoint_x_idx"] = (data["elec(2,k)"] + data["elec(3,k)"]) / 2
        data["depth_index"] = data["elec(2,k)"] - data["elec(3,k)"]

    # Plot the pseudosection if requested
    if plot:
        # - With x_coords, x is the exact midpoint (x_N + x_A) / 2 in m of the two non-remote electrodes.
        # - y is the separation level n = |N - A| (unitless), increasing downwards, not the negative depth index.
        if x_coords is not None:
            x_coords = np.asarray(x_coords, dtype=float)
            max_electrode = int(data[["elec(2,k)", "elec(3,k)"]].to_numpy().max())
            if x_coords.ndim != 1 or x_coords.size < max_electrode:
                raise ValueError(f"x_coords must be 1D with at least {max_electrode} entries (one per electrode), "
                                 f"got shape {x_coords.shape}")
            plot_x = (x_coords[data["elec(2,k)"].to_numpy() - 1] + x_coords[data["elec(3,k)"].to_numpy() - 1]) / 2
        else:
            plot_x = data["midpoint_x_idx"]
        plt.scatter(plot_x, data["depth_index"].abs(), c=data["calc_apparent_res"], cmap="viridis")
        plt.colorbar(label="Apparent Resistivity (Ohm.m)")
        if x_coords is None and x_idx is None:
            plt.xlabel("Midpoint Electrode Number (-)")
        elif x_coords is None and x_idx is not None:
            plt.xlabel("Midpoint X Index")
        else:
            plt.xlabel("Midpoint Position (m)")
        plt.ylabel("Separation level n (-)")
        plt.gca().invert_yaxis()
        plt.show()

    return data

def read_electrode_x_m(electrodes_dat_path):
    """AI GENERATED FUNCTION - Read electrode x positions (m) from an R2 ``electrodes.dat`` output file.

    R2 writes ``electrodes.dat`` with three columns: x, z, y (y is a dummy 0.0; see the R2 manual).
    Only x is returned. This is read-only and does not change any solver file.

    Parameters
    ----------
    electrodes_dat_path : str or path-like
        Path to ``electrodes.dat`` (e.g. ``data/<run>/cache/electrodes.dat``).

    Returns
    -------
    np.ndarray
        Shape (n_electrodes,), float, in m. Entry j-1 is electrode number j (as used in protocol.dat).
    """
    values = np.loadtxt(electrodes_dat_path, ndmin=2)
    if values.shape[1] != 3:
        raise ValueError(f"Expected 3 columns (x, z, y) in {electrodes_dat_path}, got {values.shape[1]} columns")
    x_m = values[:, 0]
    if not np.all(np.isfinite(x_m)):
        raise ValueError(f"Non-finite electrode x positions in {electrodes_dat_path}")
    return x_m


def nominal_electrode_layout(electrode_x_m, remote_electrodes=(1, -1), tol_m=1e-6):
    """AI GENERATED FUNCTION - Fit a regular electrode layout x_nom(j) = origin_m + spacing_m * j.

    Used to convert pseudosection grid columns (midpoint electrode numbers) to metres.
    The pole-pole remote electrodes are excluded. The spacing is the median gap between the
    remaining (active) electrodes, and the origin is the median of x_j - spacing * j, so a
    single misplaced electrode does not shift the layout.

    Parameters
    ----------
    electrode_x_m : array-like
        Shape (n_electrodes,), electrode x positions in m; entry j-1 is electrode j.
    remote_electrodes : tuple of int, optional
        1-based electrode numbers of the remote electrodes; -1 means the last electrode.
        Default (1, -1), matching create_protocol_file's pole-pole layout.
    tol_m : float, optional
        Deviation (m) from the nominal layout above which a UserWarning is issued.

    Returns
    -------
    spacing_m : float
        Nominal electrode spacing a (m).
    origin_m : float
        Nominal x position (m) of "electrode 0", so x_nom(j) = origin_m + spacing_m * j.
    deviations_m : np.ndarray
        Shape (n_electrodes,), x_j - x_nom(j) in m; NaN for the remote electrodes.
    """
    x_m = np.asarray(electrode_x_m, dtype=float)
    if x_m.ndim != 1:
        raise ValueError(f"electrode_x_m must be 1D, got shape {x_m.shape}")
    n_electrodes = x_m.size
    remotes = {n_electrodes if r == -1 else int(r) for r in remote_electrodes}
    if not all(1 <= r <= n_electrodes for r in remotes):
        raise ValueError(f"remote_electrodes {remote_electrodes} out of range for {n_electrodes} electrodes")

    numbers = np.arange(1, n_electrodes + 1)
    active = np.array([j not in remotes for j in numbers])
    if active.sum() < 2:
        raise ValueError("Need at least two active (non-remote) electrodes to fit a layout")
    active_x = x_m[active]
    if np.any(np.diff(active_x) <= 0):
        raise ValueError("Active electrode positions must be strictly increasing")

    spacing_m = float(np.median(np.diff(active_x)))
    origin_m = float(np.median(active_x - spacing_m * numbers[active]))

    deviations_m = np.full(n_electrodes, np.nan)
    deviations_m[active] = active_x - (origin_m + spacing_m * numbers[active])
    off = [int(j) for j in numbers[active][np.abs(deviations_m[active]) > tol_m]]
    if off:
        details = ", ".join(f"electrode {j}: {deviations_m[j - 1]:+.3f} m" for j in off)
        warnings.warn(f"Electrodes deviate from the nominal layout (spacing {spacing_m:g} m): {details}. "
                      "Positions derived from the nominal layout are approximate for these electrodes.",
                      UserWarning, stacklevel=2)
    return spacing_m, origin_m, deviations_m


def interpolate_surface_nodes(electrodes_positions, nodes_per_electrode):
    """
    Interpolates the surface nodes based on the electrode positions and the number of nodes to create between each electrode node.

    Parameters:
    electrodes_positions (pd.DataFrame): DataFrame containing the x, y, z coordinates of the electrodes.
    nodes_per_electrode (int): Number of nodes to create between each electrode node.

    Returns:
    surface_nodes (pd.DataFrame): DataFrame containing the inferred surface nodes with their label, x, y, z coordinates.
    """
    surface_nodes = pd.DataFrame(columns=["index","label",'x',"y",'z']).set_index("index")
    counter = 1
    for i,row in electrodes_positions.iterrows():
        # Create the the location for the electrode node
        surface_nodes.loc[counter] = {'label': row['label'], 'x': row['x'], 'y': row['y'], 'z': row['z']}
        counter += 1
        # Create the nodes between the electrode nodes based on even spacing between the electrode nodes. The number of nodes is
        # determined by the variable
        if i < len(electrodes_positions) - 1:  # Ensure we don't go out of bounds
            electrode_interval_label = 1/(nodes_per_electrode + 1)
            electrode_interval_x = (electrodes_positions.loc[i+1,'x'] - row['x'])/(nodes_per_electrode + 1)
            electrode_interval_y = (electrodes_positions.loc[i+1,'y'] - row['y'])/(nodes_per_electrode + 1)
            electrode_interval_z = (electrodes_positions.loc[i+1,'z'] - row['z'])/(nodes_per_electrode + 1)
            for j in range(1, nodes_per_electrode + 1):  
                surface_nodes.loc[counter] = {"label": row['label'] + (j * electrode_interval_label),
                                            'x': row['x']+(j * electrode_interval_x),
                                            'y': row['y']+(j * electrode_interval_y),
                                            'z': row['z']+(j * electrode_interval_z)}
                counter += 1

    return surface_nodes


# REVIEW: Everything below this line is new and AI generated (run_r2 solver runner). Please review.

class R2Error(RuntimeError):
    """AI GENERATED FUNCTION - Raised when an R2 run does not finish normally.

    R2.e (v5.00) returns exit code 0 on most fatal input errors, such as a missing
    protocol.dat or an invalid electrode in a measurement. A zero exit code is
    therefore not evidence of success. See run_r2.
    """


def _count_r2_forward_rows(forward_path):
    """AI GENERATED FUNCTION - Read the declared and actual measurement counts in R2_forward.dat.

    Per the R2 manual, R2_forward.dat has the same format as protocol.dat: line 1 holds
    num_ind_meas, then one line per measurement (plus two extra columns).

    Returns:
    - (declared_count, actual_count): tuple of ints
    """
    with open(forward_path) as f:
        lines = [line for line in f.read().splitlines() if line.strip()]
    if not lines:
        return 0, 0
    declared = int(lines[0].split()[0])
    return declared, len(lines) - 1


def run_r2(working_directory, executable="R2.e", expected_measurements=None,
           check_forward_output=True, clear_previous_outputs=True, timeout_s=None, verbose=False):
    """AI GENERATED FUNCTION - Run the R2 solver in a directory and verify that it finished normally.

    R2 reads R2.in and protocol.dat (and res.dat / mesh.dat if referenced) from its
    working directory and writes R2.out, R2_forward.dat, forward_model.dat, etc. there.

    A run is treated as successful only if ALL of the following hold:
    - the process exit code is 0 (Fortran read errors give a non-zero code);
    - the text "FATAL" does not appear in the console output or R2.out
      (R2 returns exit code 0 on fatal input errors);
    - R2.out exists and contains "R2 ended normally";
    - if check_forward_output: R2_forward.dat exists, its row count matches the count on
      its first line, and (if given) matches expected_measurements.

    Parameters:
    - working_directory: Directory containing the R2 executable and input files.
    - executable: File name of the R2 executable inside working_directory (default "R2.e").
    - expected_measurements: Expected number of measurements in R2_forward.dat
        (usually the number of rows in protocol.dat). None skips this check.
    - check_forward_output: Check R2_forward.dat (forward runs). Set False for inverse runs.
    - clear_previous_outputs: Delete R2.out and R2_forward.dat before running, so stale
        files from an earlier run cannot be mistaken for new output.
    - timeout_s: Optional timeout in seconds passed to subprocess.run.
    - verbose: Print R2's console output.

    Returns:
    - subprocess.CompletedProcess with captured stdout/stderr.

    Raises:
    - R2Error if any check fails. The message includes the tail of R2's console output.
    """
    working_directory = os.fspath(working_directory)
    executable_path = os.path.join(working_directory, executable)
    if not os.path.isfile(executable_path):
        raise R2Error(f"R2 executable not found: {executable_path}")

    out_path = os.path.join(working_directory, "R2.out")
    forward_path = os.path.join(working_directory, "R2_forward.dat")
    if clear_previous_outputs:
        for path in (out_path, forward_path):
            if os.path.exists(path):
                os.remove(path)

    result = subprocess.run([os.path.abspath(executable_path)], cwd=working_directory,
                            capture_output=True, text=True, timeout=timeout_s)
    console = (result.stdout or "") + (result.stderr or "")
    if verbose:
        print(console)

    def fail(reason):
        tail = console.strip()[-1500:]
        raise R2Error(f"R2 run failed in {working_directory}: {reason}\n--- R2 console output (tail) ---\n{tail}")

    if result.returncode != 0:
        fail(f"exit code {result.returncode}")
    log = ""
    if os.path.exists(out_path):
        with open(out_path, errors="replace") as f:
            log = f.read()
    if "FATAL" in console or "FATAL" in log:
        fail("R2 reported a FATAL error")
    if not log:
        fail("R2.out was not written")
    if "ended normally" not in log:
        fail("R2.out does not contain 'R2 ended normally'")

    if check_forward_output:
        if not os.path.exists(forward_path):
            fail("R2_forward.dat was not written")
        declared, actual = _count_r2_forward_rows(forward_path)
        if declared != actual:
            fail(f"R2_forward.dat declares {declared} measurements but has {actual} rows")
        if expected_measurements is not None and actual != expected_measurements:
            fail(f"R2_forward.dat has {actual} measurements, expected {expected_measurements}")

    return result
