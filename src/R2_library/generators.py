#Generic Imports
import pandas as pd
from decimal import Decimal

#Handle Module Relative Imports
import os
import sys
repo_root = os.path.abspath(os.path.join(os.getcwd(), ".."))
src_path = os.path.join(repo_root, "src")
if src_path not in sys.path:
    sys.path.insert(0, src_path)

#Local Imports
from R2_library.helpers import _generate_x_coords, _pad_x_coords, _generate_electrode_sequence
from R2_library.helpers import _electrode_x_m_to_indices, _pad_electrode_x_indices  # REVIEW: AI generated
from R2_library.surveys import Survey2dStructuredMesh

def generate2DSurvey(survey_length_nodes, survey_depth_nodes, num_electrodes, cell_width=0.25,
                    x_coords=None, z_coords=None,
                    cell_depth=0.25, title="Test", topography=None,
                    job_type="forward", electrode_sequence=None,
                    num_x_boundary_nodes=14, num_z_boundary_nodes=8,
                    verbose=False,
                    electrode_x_m=None, electrode_x_indices=None, electrode_tolerance_m=1e-3):
    # REVIEW: added electrode_x_m, electrode_x_indices and electrode_tolerance_m (AI generated).
    # They are keyword arguments at the end so existing positional calls are unchanged.

    """
    Generates an irregular 2D survey on a structured mesh with the given parameters and returns
    a Irregular2dQuadrilateralSurvey object. Uses a set of coordinates provided to it.
    
    Note that this survey will add an additional 14 cells of increasing width at either
    end of the survey and an additional 8 cells of increasing depth at the bottom of
    the survey to help with boundary effects.

    The width additional cells are designed to max out at 10x survey legnth, to act as
    "infinity" electrodes for the pole-pole survey, should this be selected.

    Parameters:
    - survey_length_nodes: Number of nodes in the survey in the x-direction (horizontal)
        note that this is before adding extra boundrary cells
    - survey_depth_nodes: Number of nodes in the survey in the z-direction (vertical)
        note that this is before adding extra boundrary cells
    - cell_width: Width of each cell in the x-direction (default: 0.25). Used to generate x coordinates if x_coords is not provided.
    - cell_depth: Depth of each cell in the z-direction (default: 0.25). Used to generate z coordinates if z_coords is not provided.
    - x_coords: List of x coordinates for the survey (length should be equal to survey_length_nodes,
        excluding boundary nodes, which are added automatically. Default: None, which sets
        x coordinates to be evenly spaced using cell_width)
    - z_coords: List of z coordinates (depths) for the survey (length should be equal to survey_depth_nodes,
        excluding boundary nodes, which are added automatically and grow from the last provided
        cell depth. Default: None, which sets z coordinates to be evenly spaced using cell_depth)
    - title: Title for the survey (R2 Line 1)
    - topography: List of topography values (length should be equal to survey_length_nodes,
        default: None, which sets topography to 0). Note that we will
        automatically select the topography of the 14 cells on either side via
        the first and last value of the topography list.
    - job_type: Type of job ("forward" or "inverse", default: "forward")
    - electrode_sequence: Generated electrode positions (synthetic surveys). Despite the name, this sets
        electrode *positions*, not the measurement sequence (which belongs in protocol.dat).
        - "pole-pole" or "plpl": evenly spaced electrodes, apart from the first and last electrodes,
        which are set at "infinity" - actually the edge of the boundary cells
        - a list of electrode positions as 1-based column indices of the FULL (padded) mesh,
        checked to be between 1 and survey_length_nodes + 2 * num_x_boundary_nodes inclusive
        - default: None. Then electrode_x_m or electrode_x_indices must be given.
    - num_x_boundary_nodes: Number of boundary nodes to add on each side (default: 14)
    - num_z_boundary_nodes: Number of boundary nodes to add at the bottom (default: 8)
    - electrode_x_m: Electrode x positions in metres (real surveys), length num_electrodes. Entry j-1 is
        electrode number j, which is the number used in protocol.dat. Same coordinate system as x_coords.
        Each position must lie within electrode_tolerance_m of a main survey node. The padding
        offset is added here, so the caller never needs padded indices.
    - electrode_x_indices: Alternative to electrode_x_m. 1-based node indices into the main survey
        nodes (i.e. into x_coords as passed, excluding padding), length num_electrodes.
    - electrode_tolerance_m: Maximum distance (m) between an electrode_x_m entry and its node (default 1 mm).

    Exactly one of electrode_sequence, electrode_x_m and electrode_x_indices must be given.
    All electrodes are placed on the surface (mesh row 1). R2.in Line 29: j, column, row.

    Returns:
    - survey: Survey2dStructuredMesh object with the generated survey
    """

    # Calculate the number of nodes in the x and z directions
    numnp_x = survey_length_nodes + 2 * num_x_boundary_nodes # Add 2 * num_x_boundary_nodes for the extra boundary nodes (num_x_boundary_nodes on each side)
    numnp_z = survey_depth_nodes + num_z_boundary_nodes   # Add num_z_boundary_nodes for the extra boundary nodes at the bottom
    
    if verbose:
        print(f"Number of nodes in x-direction: {numnp_x}")
        print(f"Number of nodes in z-direction: {numnp_z}")

    # Create the survey object
    survey = Survey2dStructuredMesh(numnp_x, numnp_z, num_electrodes, title=title,
                                          job_type=job_type)
    

    ### Set X Coordinates

    if x_coords is None:
        # Generate evenly spaced x coordinates, including boundary nodes
        x_coords = _generate_x_coords(cell_width, survey_length_nodes, num_boundary_nodes=num_x_boundary_nodes)
    elif len(x_coords) == survey_length_nodes:
        # Use the provided x coordinates and add boundary nodes on either side
        x_coords = _pad_x_coords(x_coords, num_boundary_nodes=num_x_boundary_nodes, verbose=verbose)
    else:
        raise ValueError(f"Length of x_coords should be {survey_length_nodes} (excluding boundary nodes). Length: {len(x_coords)}")

    if verbose:
        print(f"Total x coordinates: {x_coords}")
        print(f"Total number of x coordinates: {len(x_coords)}")

    survey.set_x_coords(x_coords)

    ### Set Z Coordinates

    if z_coords is None:
        # Generate evenly spaced z coordinates for the main survey cells
        z_coords = [i * cell_depth for i in range(survey_depth_nodes)]
    elif len(z_coords) == survey_depth_nodes:
        # Use the provided z coordinates. Padding grows from the last provided cell depth.
        z_coords = [float(z) for z in z_coords]
        cell_depth = z_coords[-1] - z_coords[-2]
    else:
        raise ValueError(f"Length of z_coords should be {survey_depth_nodes} (excluding boundary nodes). Length: {len(z_coords)}")

    if verbose:
        print(f"Main survey cells: {z_coords}")
    max_depth = z_coords[-1]
    if verbose:
        print(f"Max depth of main survey cells: {max_depth}")
    # Add extra boundary cells at the bottom with increasing depth
    for i in range(1, num_z_boundary_nodes + 1, 1):
        z_coords.append(float(round(max_depth + cell_depth * 8 * i ** 2, 3)))
    if verbose:
        print(f"Extra boundary cells at the bottom: {z_coords[survey_depth_nodes:]}")
        print(f"Total z coordinates: {z_coords}")
        print(f"Total number of z coordinates: {len(z_coords)}")

    # Add z coordinates to the survey
    survey.set_z_coords(z_coords)

    ### Set topography
    # Note - this uses the column numbers, not distance

    if topography is None:
        topography = [0 for _ in range(len(x_coords))]
    elif len(topography) != survey_length_nodes:
        raise ValueError(f"Length of topography should be {survey_length_nodes}.")
    else:
        # Convert to a list of floats so that "+" concatenates (a numpy array would add element-wise)
        topography = [float(t) for t in topography]
        # Add the topography of the extra boundary cells on either side
        left_topo = [topography[0] for _ in range(num_x_boundary_nodes)]
        right_topo = [topography[-1] for _ in range(num_x_boundary_nodes)]
        full_topo = left_topo + topography + right_topo
        survey.set_topography(full_topo)

    ### Set electrode positions
    # Note - this uses the column numbers, not distance
    # Note - this actually also accepts a custom electrode sequence, which is a list of electrode positions (x indices) for the survey.
    # If None, it generates a regular sequence. If "pole-pole", it generates a pole-pole sequence.

    # REVIEW: electrode location handling below changed (AI generated).
    # - New: electrode_x_m (metres) or electrode_x_indices (unpadded node indices) for real surveys.
    #   The padding offset (num_x_boundary_nodes) is added here.
    # - Now raises if no electrode positions are given. Previously electrode_sequence=None added no
    #   electrodes while R2.in still declared num_electrodes, so R2 could not read the file.
    # - The unfinished DataFrame branch is removed. It read a non-existent 'electrode_position' column.
    #   The measurement sequence (A, B, M, N) belongs in protocol.dat, not R2.in.
    # - "plpl" / "pole-pole" and a list of padded columns behave exactly as before.
    location_inputs = {"electrode_sequence": electrode_sequence,
                       "electrode_x_m": electrode_x_m,
                       "electrode_x_indices": electrode_x_indices}
    given = [name for name, value in location_inputs.items() if value is not None]
    if len(given) == 0:
        raise ValueError("No electrode positions given. Pass electrode_x_m (metres, real surveys), "
                         "electrode_x_indices (1-based survey node indices, excluding padding) "
                         "or electrode_sequence='plpl' (generated pole-pole layout).")
    if len(given) > 1:
        raise ValueError(f"Give only one of electrode_sequence, electrode_x_m and electrode_x_indices. Given: {given}")

    if electrode_x_m is not None:
        # Main (unpadded) survey nodes sit between the left and right padding
        survey_x_coords = survey.x_coords[num_x_boundary_nodes:num_x_boundary_nodes + survey_length_nodes]
        electrode_x_indices = _electrode_x_m_to_indices(electrode_x_m, survey_x_coords,
                                                        tolerance_m=electrode_tolerance_m)

    if electrode_x_indices is not None:
        survey.electrode_sequence = _pad_electrode_x_indices(electrode_x_indices, survey_length_nodes,
                                                             num_electrodes, num_x_boundary_nodes)
        if verbose:
            print(f"Electrode survey node indices (unpadded): {list(electrode_x_indices)}")
            print(f"Electrode mesh columns (padded): {survey.electrode_sequence}")

    elif type(electrode_sequence) == str and electrode_sequence.lower() in ["pole-pole", "plpl"]:
        # This block handles cases where the user has requested us to generate a sequence.
        if verbose:
            print(f"Electrode sequence: {electrode_sequence}")
            print(f"Electrode sequence length: {len(electrode_sequence)}")
        survey.electrode_sequence = _generate_electrode_sequence(electrode_sequence,
                                                            survey_length_nodes,
                                                            num_electrodes,
                                                            boundary_nodes=num_x_boundary_nodes,
                                                            verbose=verbose)
    elif type(electrode_sequence) == list:
        # This block handles cases where the user has provided a custom electrode sequence.
        if verbose:
            print(f"Electrode sequence: {electrode_sequence}")
            print(f"Electrode sequence length: {len(electrode_sequence)}")
        survey.electrode_sequence = _generate_electrode_sequence(electrode_sequence,
                                                            survey_length_nodes,
                                                            num_electrodes,
                                                            boundary_nodes=num_x_boundary_nodes,
                                                            verbose=verbose)

    elif type(electrode_sequence) == pd.DataFrame:
        raise TypeError("electrode_sequence does not accept a DataFrame. The measurement sequence (A, B, M, N) "
                        "goes in protocol.dat. Pass the electrode locations with electrode_x_m or electrode_x_indices.")
    else:
        raise ValueError(f"Invalid electrode_sequence: {electrode_sequence!r}. "
                         "Must be 'plpl', 'pole-pole' or a list of padded mesh column indices.")

    # Add electrodes to the survey
    for i, pos in enumerate(survey.electrode_sequence, start=1):
        survey.add_electrode(i, pos, 1)
    
    return survey

def create_protocol_file(num_electrodes, mode=None):
    if mode == "pole-pole" or mode == "plpl":
        protocol = pd.DataFrame(columns=["N", "M", "A", "B"])
        N = 1
        B = num_electrodes
        M = [i for i in range(2, num_electrodes-1)]
        print(M)
        A = [i for i in range(3, num_electrodes)] 
        print(A)
        for idx,m in enumerate(M):
            for a in A[idx:]:
                protocol = pd.concat([protocol, pd.DataFrame({"N": N, "M": m, "A": a, "B": B}, index=[1])], ignore_index=True)
    return protocol   