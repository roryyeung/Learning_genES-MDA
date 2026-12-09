import numpy as np
from decimal import Decimal
import warnings

def _boundary_offsets(inf_distance, num_boundary_nodes):
    """
    Cumulative distances of the boundary (padding) nodes from the edge of the main survey.
    Each spacing grows with i**2, so the outermost node is roughly inf_distance away
    for the default 14 boundary nodes.
    Parameters:
    - inf_distance: Approximate distance of the outermost boundary node ("infinity")
    - num_boundary_nodes: Number of boundary nodes on one side
    """
    spacing_sequence = [(inf_distance / 1000) * (i ** 2) for i in range(1, num_boundary_nodes + 1)]
    return [sum(spacing_sequence[:i]) for i in range(1, num_boundary_nodes + 1)]

def _pad_x_coords(x_coords, num_boundary_nodes=14, inf_distance=None, verbose=False):
    """
    Adds boundary nodes of increasing width to the left and right of the main survey x coordinates.
    Parameters:
    - x_coords: x coordinates of the main survey nodes, in ascending order, excluding boundary nodes
    - num_boundary_nodes: Number of boundary nodes to add on each side (default is 14)
    - inf_distance: Approximate distance of the outermost boundary node from the survey edge
        (default: None, which uses 10x the survey length)
    Returns:
    - List of x coordinates of length len(x_coords) + 2 * num_boundary_nodes
    """
    x_coords = [float(x) for x in x_coords]
    if inf_distance is None:
        inf_distance = (x_coords[-1] - x_coords[0]) * 10
    offsets = _boundary_offsets(inf_distance, num_boundary_nodes)

    left = [float(round(x_coords[0] - off, 3)) for off in reversed(offsets)]
    right = [float(round(x_coords[-1] + off, 3)) for off in offsets]
    if verbose:
        print(f"Left boundary nodes: {left}")
        print(f"Right boundary nodes: {right}")
    return left + x_coords + right

def _generate_x_coords(cell_width, survey_length_nodes, num_boundary_nodes=14,verbose=False):
    """
    Generates x coordinates for a regular 2D quadrilateral survey with boundary cells.
    Parameters:
    - cell_width: Width of each cell in the main survey area
    - survey_length_nodes: Number of nodes in the survey in the x-direction (horizontal), excluding boundary cells
    - num_boundary_nodes: Number of boundary nodes to add on each side (default is 14)
    """
    # Add the main survey nodes
    main_x_coords = [float(round(i * cell_width, 3)) for i in range(survey_length_nodes)]
    if verbose:
        print(f"Main survey nodes: {main_x_coords}")

    # Add extra boundary nodes on either side with increasing width
    inf_distance = cell_width * survey_length_nodes * 10
    x_coords = _pad_x_coords(main_x_coords, num_boundary_nodes, inf_distance=inf_distance, verbose=verbose)

    if verbose:
        print(f"Total x coordinates: {x_coords}")
        print(f"Total number of x coordinates: {len(x_coords)}")

    return x_coords

def _generate_electrode_sequence(electrode_sequence, survey_length_nodes, num_electrodes, boundary_nodes=14,verbose=False):
    """
    Helper function to generate the electrode sequence based on the provided parameters. If electrode_sequence is None, it generates a regular sequence. If electrode_sequence is "pole-pole", it generates a pole-pole sequence. If electrode_sequence is provided, it checks for validity.
    Parameters:
    - electrode_sequence:
        -   List of electrode positions (if predetermined)
        -   or None - for evenly spaced arrays other than pole-pole
        -   or "pole-pole" or "plpl" - for pole pole mode. Electrodes 1 and num_electrodes are the
            remotes, on the outermost padding columns (1 and survey_length_nodes + 2 * boundary_nodes).
            Electrodes 2 ... num_electrodes-1 sit on the main survey nodes, starting at the first survey
            node (column boundary_nodes + 1, x = 0 for generated x coordinates), every
            (survey_length_nodes - 1) // (num_electrodes - 3) nodes. Returned values are 1-based
            columns of the padded mesh (R2.in Line 29).
    - survey_length_nodes: Number of nodes in the survey in the x-direction (horizontal), excluding boundary cells
    - num_electrodes: Total number of electrodes in the survey
    - boundary_nodes: Number of boundary nodes on each side of the survey
    Returns:
    - electrode_sequence: List of electrode positions (x indices) for the survey
    """
    if electrode_sequence is None:
        # Considers evenly spaced arrays other than pole-pole
        electode_spacing = round((survey_length_nodes-1)/(num_electrodes-1))
        if electode_spacing < 4:
            warnings.warn(f"generateRegular2dQuadrilateralSurvey: Only {electode_spacing} cells between electrodes - should be at least 4. Consider reducing number of electrodes or survey length to ensure valid pole-pole array. May be acceptable if R2 has sigularity activated.")
        electrode_sequence = [1 + i * electode_spacing for i in range(0,num_electrodes)] #TODO - check
        if verbose:
            print(f"Electrode sequence: {electrode_sequence}")
            print(f"Electrode sequence length: {len(electrode_sequence)}")

    elif electrode_sequence == "pole-pole" or electrode_sequence == "plpl":
        #### Considers a pole-pole array
        
        electode_spacing = (survey_length_nodes-1)//(num_electrodes-3)
        if electode_spacing < 1:
            raise ValueError(f"Cannot place {num_electrodes - 2} inner pole-pole electrodes on separate survey nodes: "
                             f"only {survey_length_nodes} survey nodes. Reduce num_electrodes or increase survey_length_nodes.")
        # add error check if not at least spacing of 4 cells between electrodes, to ensure that the pole-pole array is valid
        if electode_spacing < 4:
            warnings.warn(f"generateRegular2dQuadrilateralSurvey: Only {electode_spacing} cells between electrodes - should be at least 4. Consider reducing number of electrodes or survey length to ensure valid pole-pole array. May be acceptable if R2 has sigularity activated.")
        # Generate the main electrode sequence, excluding the first and last electrodes which will be set at the edges of the boundary cells
        electrode_sequence = []
        for i in range(0,num_electrodes-2):
            electrode_sequence.append((i  * electode_spacing) + (boundary_nodes) + 1) 
        first_survey_col, last_survey_col = boundary_nodes + 1, boundary_nodes + survey_length_nodes
        if not all(first_survey_col <= c <= last_survey_col for c in electrode_sequence):
            raise ValueError(f"Inner pole-pole electrodes {electrode_sequence} fall outside the survey nodes "
                             f"(mesh columns {first_survey_col} to {last_survey_col}).")
        if verbose:
            print(f"Electrode sequence before infinite electrodes: {electrode_sequence}")
            print(f"Len Electode Sequence before infinite electrodes: {len(electrode_sequence)}")
        # Set First electrode at the left edge of the boundary cells
        electrode_sequence.insert(0,1) # Inserts the first x position at start
        # Set last electrode at the right edge of the boundary cells
        electrode_sequence.append(survey_length_nodes + boundary_nodes*2) # Appends the last x position at end
        if verbose:
            print(f"Electrode sequence: {electrode_sequence}")
            print(f"Electrode sequence length: {len(electrode_sequence)}")

    #### This Block Considers if the user has provided a custom set of electrode positions, but not a full protocol dataframe.

    elif type(electrode_sequence) == list and len(electrode_sequence) != num_electrodes:
        # Consders error if electrode sequence is provided but has incorrect number of electrodes
        raise ValueError(f"Length of electrode_sequence should be {num_electrodes}. Legnth: {len(electrode_sequence)}")
    elif type(electrode_sequence) == list:
        # Considers the case where electrode sequence is provided by the user
        # Check that electrode positions are valid
        for pos in electrode_sequence:
            if pos < 1 or pos > survey_length_nodes + boundary_nodes * 2:
                raise ValueError(f"Electrode positions should be between 1 and {survey_length_nodes + boundary_nodes * 2} inclusive. Invalid position: {pos}")

    #### This Block handles unreconised inputs

    else:
        raise ValueError(f"Invalid electrode_sequence: {electrode_sequence}. Must be None, 'pole-pole', or a list of electrode positions.")

    return electrode_sequence

# REVIEW: Everything below this line is new and AI generated (electrode locations for real surveys).

def _electrode_x_m_to_indices(electrode_x_m, survey_x_coords, tolerance_m=1e-3):
    """AI GENERATED FUNCTION - Convert electrode x positions (m) to 1-based survey node indices.

    Each electrode is matched to the nearest node of the main (unpadded) survey. The match
    must be within tolerance_m, because R2 can only place an electrode on a mesh node
    (R2 manual, R2.in Line 29). No silent snapping beyond the tolerance is done.

    Parameters:
    - electrode_x_m: sequence of float, length num_electrodes. Electrode x positions in metres,
        in the same coordinate system as survey_x_coords. Entry j-1 is electrode number j.
    - survey_x_coords: sequence of float, length survey_length_nodes. x coordinates (m) of the
        main survey nodes, excluding boundary (padding) nodes.
    - tolerance_m: maximum allowed distance (m) between an electrode and its node (default 1 mm).

    Returns:
    - list of int, length num_electrodes. 1-based indices into survey_x_coords (unpadded).

    Raises:
    - ValueError if a position is not finite or no node lies within tolerance_m.
    """
    nodes_m = np.asarray(survey_x_coords, dtype=float)
    positions_m = np.asarray(electrode_x_m, dtype=float).ravel()
    if not np.all(np.isfinite(positions_m)):
        raise ValueError("electrode_x_m contains NaN or infinite values.")
    indices = []
    for electrode_num, x_m in enumerate(positions_m, start=1):
        nearest = int(np.argmin(np.abs(nodes_m - x_m)))
        distance_m = abs(nodes_m[nearest] - x_m)
        if distance_m > tolerance_m:
            raise ValueError(
                f"Electrode {electrode_num} at x = {x_m} m is {distance_m:.4g} m from the nearest survey node "
                f"(x = {nodes_m[nearest]} m), which is more than tolerance_m = {tolerance_m} m. "
                "Electrodes must lie on mesh nodes: include the electrode positions in x_coords.")
        indices.append(nearest + 1)
    return indices


def _pad_electrode_x_indices(electrode_x_indices, survey_length_nodes, num_electrodes, num_boundary_nodes):
    """AI GENERATED FUNCTION - Shift 1-based survey node indices to R2 mesh column indices.

    The user-facing indices count only the main survey nodes. R2.in Line 29 needs the column
    in the full mesh, which has num_boundary_nodes padding columns on the left, so the
    padded column is index + num_boundary_nodes.

    Parameters:
    - electrode_x_indices: sequence of int, length num_electrodes. 1-based indices into the main
        (unpadded) survey nodes. Entry j-1 is electrode number j.
    - survey_length_nodes: number of main survey nodes in x, excluding padding.
    - num_electrodes: number of electrodes declared in R2.in.
    - num_boundary_nodes: number of padding nodes on each side in x.

    Returns:
    - list of int, length num_electrodes. 1-based column indices into the padded mesh,
        each in [num_boundary_nodes + 1, num_boundary_nodes + survey_length_nodes].

    Raises:
    - ValueError if the length is wrong, an index is not an integer, is out of range or is repeated.
    """
    indices = list(electrode_x_indices)
    if len(indices) != num_electrodes:
        raise ValueError(f"Length of electrode_x_indices should be num_electrodes = {num_electrodes}. Length: {len(indices)}")
    for electrode_num, idx in enumerate(indices, start=1):
        if isinstance(idx, bool) or not float(idx).is_integer():
            raise ValueError(f"Electrode {electrode_num}: index {idx} is not an integer.")
        if not 1 <= idx <= survey_length_nodes:
            raise ValueError(f"Electrode {electrode_num}: index {idx} is outside the survey nodes "
                             f"(1 to {survey_length_nodes} inclusive, excluding padding).")
    if len(set(int(i) for i in indices)) != len(indices):
        raise ValueError("Two or more electrodes are on the same node. Each electrode needs its own node.")
    return [int(idx) + num_boundary_nodes for idx in indices]
