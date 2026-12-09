#Generic Imports
import os
import shutil
import random
import math
import numpy as np
import pandas as pd

#Handle Module Relative Imports
import sys
repo_root = os.path.abspath(os.path.join(os.getcwd(), ".."))
src_path = os.path.join(repo_root, "src")
if src_path not in sys.path:
    sys.path.insert(0, src_path)

#Local Imports
from R2_library.generators import create_protocol_file 
from R2_library.generators import generate2DSurvey
from R2_library.utilities import run_r2  # REVIEW: added for run_r2 (AI generated)


def create_buried_box(forward_model,x_start,x_end,z_start,z_end,box_resistivity,background_resistivity=100):
    """
    Creates a buried box in the forward model by modifying the resistivity values within the specified x and z ranges.
    Inputs:
    - forward_model: DataFrame containing the forward model data with columns ["x", "z", "resis", "log10(resis)"]
    - x_start: Starting x-coordinate of the box (in meters) (inclusive)
    - x_end: Ending x-coordinate of the box (in meters) (inclusive)
    - z_start: Starting z-coordinate of the box (in meters) (inclusive) (must be negative)
    - z_end: Ending z-coordinate of the box (in meters) (inclusive) (must be negative)
    - box_resistivity: Resistivity value to assign to the box region (in ohm.m)

    Returns:
    - forward_model: Modified DataFrame with the resistivity and log10(resistivity) values updated for the specified box region
    
    Notes:
    Depth must be negative.
    z_start must be less than z_end (i.e., z_start is shallower than z_end).
    """

    # Validate inputs
    if z_start < z_end:
        raise ValueError("z_start must be greater than z_end (i.e., z_start is shallower than z_end).")
    if z_start >= 0 or z_end >= 0:
        raise ValueError("Depth values (z_start and z_end) must be negative.")
    if x_start >= x_end:
        raise ValueError("x_start must be less than x_end.")

    # Restore the resistivity values in the specified box region to the background resistivity (default: 100 ohm.m) before creating the box

    #TODO ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
    forward_model.loc[forward_model["x"].between(x_start, x_end) & forward_model["z"].between(z_start, z_end), "resis"] = background_resistivity
    forward_model.loc[forward_model["x"].between(x_start, x_end) & forward_model["z"].between(z_start, z_end), "log10(resis)"] = np.log10(background_resistivity)

    # Update the resistivity values in the specified box region
    forward_model.loc[forward_model["x"].between(x_start, x_end) & forward_model["z"].between(z_end,z_start), "resis"] = box_resistivity
    forward_model.loc[forward_model["x"].between(x_start, x_end) & forward_model["z"].between(z_end,z_start), "log10(resis)"] = np.log10(box_resistivity)
    
    # Return the modified forward model
    return forward_model

def create_buried_box_training_data(working_directory,
                                    box_min_width_m, box_max_width_m,
                                    box_min_height_m, box_max_height_m,
                                    box_min_depth_m, box_max_depth_m,
                                    survey_length_m, survey_depth_m,
                                    box_min_resistivity, box_max_resistivity,
                                    num_electrodes=25, electrode_sequence= "plpl",
                                    resistivity_mode="log-uniform",
                                    cell_width = 0.25, cell_depth = 0.25,
                                    background_resistivity=100,
                                    noise=0.05, num_samples=1000,
                                    verbose=False,
                                    start_index=1, end_index=None,
                                    seed=None, segment_tag=None):

    """
    Creates a training dataset for a buried box model with the specified parameters.

    This is generated using a uniform random distribution of box sizes, depths, and resistivities within the
    specified ranges. The training dataset is saved to disk in the specified directory.

    Inputs:
    - working_directory: Directory to store the files for the training dataset
        Subfolders:
        - cashe: directory to tempoarily store files
        - r2_storage_directory: directory containing the R2 executable
        - training_data : Directory to store the final training dataset
    - box_min_width: Minimum width of the buried box - actual dimension of the box (in meters)
    - box_max_width: Maximum width of the buried box - actual dimension of the box (in meters)
    - box_min_height: Minimum height of the buried box - actual dimension of the box (in meters)
    - box_max_height: Maximum height of the buried box - actual dimension of the box (in meters)
    - box_min_depth: Minimum depth to which the buried box will be placed (in meters, negative value) - defined as the depth to the top of the box
    - box_max_depth: Maximum depth to which the buried box will be placed (in meters, negative value) - defined as the depth to the bottom of the box
    - survey_length: Length of the survey area (in meters) - must be a multiple of cell_width
    - survey_depth: Depth of the survey area (in meters, negative value) - must be a multiple of cell_depth
    - box_min_resistivity: Minimum resistivity of the buried box (in ohm.m)
    - box_max_resistivity: Maximum resistivity of the buried box (in ohm.m)
    - resistivity_mode: Mode for distributing resistivity values ("linear-uniform" or "log-uniform")
    - cell_width: Width of each cell in the x-direction (default: 0.25)
    - cell_depth: Depth of each cell in the z-direction (default: 0.25)
    - background_resistivity: Resistivity of the background (in ohm.m, default: 100)
    - noise: Noise level to add to the apparent resistivity measurements (unitless, not percentage) (default: 0.05)
    - num_samples: Total number of training samples (default: 1000)
    - start_index, end_index: Inclusive range of sample indices to generate (default: 1..num_samples).
    - seed: If not None, sample i is drawn from random.Random(f"{seed}-{i}"), so a sample is identical
        regardless of how the index range is split into segments. If None, the global `random` module is
        used (unseeded, original behaviour).
    - segment_tag: If None (default) the function runs serially and owns the whole working directory
        (it wipes cache/, cache_isotropic/ and training_data/ and writes box_parameters.csv).
        If a string, the function runs as one segment of a parallel generation: it uses private
        cache_<tag>/, cache_isotropic_<tag>/ and protocol_<tag>.dat, does NOT wipe training_data/, writes
        box_parameters_<tag>.csv, and removes its private directories on completion. Merge the segment CSVs
        afterwards with merge_box_parameter_csvs(). The segment with start_index == 1 also copies its
        protocol to r2_storage/protocol.dat; this identifies the segment containing sample 1, not the
        segment that Slurm necessarily starts first.
    Outputs:
    - Creates a training dataset with the specified parameters and saves it to disk
        - Each sample consists of a buried box with random size, depth, and resistivity
        within the specified ranges
        - Each sample is saved as a pair of separate R2 forward_model.dat and R2_foward.dat files
        with the corresponding box parameters and iteration number in the filename
    - returns an error code if there is an error in the process
        0 - Success
        1 - Error in creating the training dataset  
    """

    # ~~~~~~~~~~ Input Validation ~~~~~~~~~~
    if verbose:
        print("Validating input parameters...")

    ### Validate that the survey dimensions are multiples of the cell dimensions
    if survey_length_m % cell_width != 0:
        raise ValueError(f"survey_length_m must be a multiple of cell_width. survey_length_m: {survey_length_m}, cell_width: {cell_width}")
    if survey_depth_m % cell_depth != 0:
        raise ValueError(f"survey_depth_m must be a multiple of cell_depth. survey_depth_m: {survey_depth_m}, cell_depth: {cell_depth}")

    ### Validate that the box is entirely within the survey area - i.e. that the box dimensions are valid given the survey dimensions
    if survey_length_m < box_max_width_m:
        raise ValueError(f"survey_length_m must be greater than or equal to box_max_width_m. survey_length_m: {survey_length_m}, box_max_width_m: {box_max_width_m}")
    if - survey_depth_m < - (box_max_depth_m - box_max_height_m):
        raise ValueError(f"survey_depth_m must be greater (more negative) than or equal to box_max_depth_m - box_max_height_m. survey_depth_m: {survey_depth_m}, box_max_depth_m: {box_max_depth_m}, box_max_height_m: {box_max_height_m}")
    
    ### Validate that the min and max values for the box dimensions depth and resistivity are valid
    if box_max_width_m < box_min_width_m:
        raise ValueError(f"box_max_width_m must be greater than or equal to box_min_width_m. box_max_width_m: {box_max_width_m}, box_min_width_m: {box_min_width_m}")
    if box_max_height_m < box_min_height_m:
        raise ValueError(f"box_max_height_m must be greater than or equal to box_min_height_m. box_max_height_m: {box_max_height_m}, box_min_height_m: {box_min_height_m}")
    if -box_max_depth_m < -box_min_depth_m:
        raise ValueError(f"box_max_depth_m must be greater (more negative) than or equal to box_min_depth_m. box_max_depth_m: {box_max_depth_m}, box_min_depth_m: {box_min_depth_m}")
    if box_max_resistivity < box_min_resistivity:
        raise ValueError(f"box_max_resistivity must be greater than or equal to box_min_resistivity. box_max_resistivity: {box_max_resistivity}, box_min_resistivity: {box_min_resistivity}")
    
    ### Validate that the number of samples is a positive integer
    if not isinstance(num_samples, int) or num_samples <= 0:
        raise ValueError(f"num_samples must be a positive integer. num_samples: {num_samples}")
    if end_index is None:
        end_index = num_samples
    if not (1 <= start_index <= end_index <= num_samples):
        raise ValueError(f"Require 1 <= start_index <= end_index <= num_samples. start_index: {start_index}, end_index: {end_index}, num_samples: {num_samples}")
    parallel_segment = segment_tag is not None
    suffix = f"_{segment_tag}" if parallel_segment else ""
    
    ### Validate that the working directory and storage directory exist
    if not os.path.exists(working_directory):
        raise ValueError(f"working_directory does not exist. working_directory: {working_directory}")
    if not os.path.exists(os.path.join(working_directory, "r2_storage")):
        raise ValueError(f"r2_storage directory does not exist inside the working_directory. working_directory: {working_directory}")
    if not os.path.exists(os.path.join(working_directory, "r2_storage","R2.e")):
        raise ValueError(f"R2 executable does not exist inside the r2_storage directory. working_directory: {working_directory}")
    

    ### Validate that the depth values are negative
    if box_min_depth_m >= 0 or box_max_depth_m >= 0:
        raise ValueError(f"box_min_depth_m and box_max_depth_m must be negative. box_min_depth_m: {box_min_depth_m}, box_max_depth_m: {box_max_depth_m}")
    if survey_depth_m >= 0:
        raise ValueError(f"survey_depth_m must be negative. survey_depth_m: {survey_depth_m}")
    
    ### Validate that the resitivity values are positive and the resistivity_mode is valid
    if box_min_resistivity <= 0 or box_max_resistivity <= 0:
        raise ValueError(f"box_min_resistivity and box_max_resistivity must be positive. box_min_resistivity: {box_min_resistivity}, box_max_resistivity: {box_max_resistivity}")
    if resistivity_mode not in ["linear-uniform", "log-uniform"]:
        raise ValueError(f"resistivity_mode must be either 'linear-uniform' or 'log-uniform'. resistivity_mode: {resistivity_mode}")

    if verbose:
        print("Input parameters validated successfully.")

    if verbose:
        print(f"Working directory: {working_directory}")
        print(f"Box width range: {box_min_width_m} - {box_max_width_m} m")
        print(f"Box height range: {box_min_height_m} - {box_max_height_m} m")
        print(f"Box depth range: {box_min_depth_m} - {box_max_depth_m} m")
        print(f"Survey length: {survey_length_m} m")
        print(f"Survey depth: {survey_depth_m} m")
        print(f"Cell width: {cell_width} m")
        print(f"Cell depth: {cell_depth} m")
        print(f"Background resistivity: {background_resistivity} ohm.m")
        print(f"Noise level: {noise}")
        print(f"Number of samples: {num_samples}")

    # ~~~~~~~~~~ Prepare Variables ~~~~~~~~~~

    # Set the parameters for the training data
    survey_length_nodes = int(survey_length_m / cell_width)
    survey_depth_nodes = - int(survey_depth_m / cell_depth)
    if verbose:
        print("Calculating survey length and depth in nodes...")
        print(f"Survey length in nodes: {survey_length_nodes}")
        print(f"Survey depth in nodes: {survey_depth_nodes}")

    # Clear the existing cache data directory
    cache_directory = os.path.join(working_directory, f"cache{suffix}")
    if os.path.exists(cache_directory):
        if verbose:
            print(f"Clearing existing cache directory: {cache_directory}")
        shutil.rmtree(cache_directory)
    os.makedirs(cache_directory)

    # Clear the existing cache_isotropic data directory
    cache_isotropic_directory = os.path.join(working_directory, f"cache_isotropic{suffix}")
    if os.path.exists(cache_isotropic_directory):
        if verbose:
            print(f"Clearing existing cache_isotropic directory: {cache_isotropic_directory}")
        shutil.rmtree(cache_isotropic_directory)
    os.makedirs(cache_isotropic_directory)


    # Clear the existing training data directory
    training_data_directory = os.path.join(working_directory, "training_data")
    # Segments share training_data/, so they must never wipe it
    if os.path.exists(training_data_directory) and not parallel_segment:
        if verbose:
            print(f"Clearing existing training data directory: {training_data_directory}")
        shutil.rmtree(training_data_directory)
    os.makedirs(training_data_directory, exist_ok=parallel_segment)
    training_data_input_directory = os.path.join(training_data_directory,"input_data")
    os.makedirs(training_data_input_directory, exist_ok=parallel_segment)
    training_data_output_directory = os.path.join(training_data_directory,"output_data")
    os.makedirs(training_data_output_directory, exist_ok=parallel_segment)

    r2_storage_directory = os.path.join(working_directory, "r2_storage")
    if verbose:
        print(f"Using r2_storage directory: {r2_storage_directory}")
    if not os.path.exists(r2_storage_directory):
        raise ValueError(f"r2_storage directory does not exist inside the working_directory. working_directory: {working_directory}")

    # Create the Protocol file for the survey
    if verbose:
        print(f"Creating protocol file for {num_electrodes} electrodes with electrode sequence: {electrode_sequence}")
    protocol_path = os.path.join(r2_storage_directory,f"protocol{suffix}.dat")
    if os.path.exists(protocol_path):
        os.remove(protocol_path)
    protocol = create_protocol_file(num_electrodes,mode=electrode_sequence)
    if verbose:
        print(f"Protocol file created with {protocol.shape[0]} measurements.")
        print("Protocol head:")
        print(protocol.head(10))
    with open(protocol_path, "w", encoding="utf-8") as f:
        f.write(f"{protocol.shape[0]}\n")
    protocol.to_csv(protocol_path, index=True, header=False, mode="a", sep=" ")
    if verbose:
        print(f"Protocol file saved to: {protocol_path}")
    # Preserve the protocol from the segment containing sample 1 for later use.
    if parallel_segment and start_index == 1:
        r2_storage_protocol_path = os.path.join(r2_storage_directory, "protocol.dat")
        shutil.copy(protocol_path, r2_storage_protocol_path)

    # ~~~~~~~~~~ 0th Survey (No Box) ~~~~~~~~~~

    # Copy files pror to the 0th survey to the cashe directory
    ### Copy the R2 executable to the cache directory
    r2_path = os.path.join(cache_directory, "R2.e")
    shutil.copy(os.path.join(r2_storage_directory, "R2.e"), r2_path)
    ### Copy the protocol file to the cache directory
    shutil.copy(protocol_path, os.path.join(cache_directory, "protocol.dat"))

    # Create the 0th survey (No box) and write it to the cache directory
    if verbose:
        print("Creating 0th survey (No box) to generate the blank forward model.")
    survey = generate2DSurvey(survey_length_nodes=survey_length_nodes,
                                survey_depth_nodes=survey_depth_nodes,cell_width=cell_width,
                                cell_depth=cell_depth, num_electrodes=num_electrodes,
                                electrode_sequence=electrode_sequence,
                                verbose=verbose)
    
    # Set the background resistivity
    if verbose:
        print(f"Setting background resistivity to {background_resistivity} ohm.m")
    ## Calculate survey area in cells for creating regions
    survey_area_cells = (survey.numnp_x-1) * (survey.numnp_z-1)
    ## Create the region with the background resistivity
    survey.create_region(1,  survey_area_cells, background_resistivity)

    # Write the survey to an R2 input file
    if verbose:
        print(f"Writing the R2.in 0th survey (No box) to cache directory: {cache_directory}")
    survey.write_to_file(cache_directory)
        
    #Call R2 on the 0th survey (No box)
    if verbose:
        print("Running 0th survey (No box) to generate the blank forward model.")
    # REVIEW: replaced subprocess.run + print-on-error with run_r2 (AI generated). R2 returns exit code 0
    # on FATAL input errors, so the old check=True did not detect them. run_r2 raises R2Error instead of
    # printing and continuing. R2 console output is now only printed when verbose=True.
    if verbose:
        print(f"Running R2 forward model with command: ./R2.e (cwd={cache_directory})")
    run_r2(cache_directory, expected_measurements=protocol.shape[0], verbose=verbose)

    #Copy the 0th survey forward model to the cache_isotropic directory
    if verbose:
        print(f"Copying the 0th survey forward model to cache_isotropic directory: {cache_isotropic_directory}")
    shutil.copy(os.path.join(cache_directory, "forward_model.dat"), os.path.join(cache_isotropic_directory, "forward_model.dat"))
    shutil.copy(os.path.join(cache_directory, "R2_forward.dat"), os.path.join(cache_isotropic_directory, "R2_forward.dat"))

    # ~~~~~~~~~~ Main Training Data Generation Loop ~~~~~~~~~~

    # Run the box model in a loop, until the desired number of samples is reached
    for i in range(start_index, end_index+1):
        # Per-sample RNG: sample i is independent of the segmentation
        rng = random.Random(f"{seed}-{i}") if seed is not None else random
        if verbose:
            print(f"Generating training sample {i}/{num_samples}...")

        # Clear the existing cache data directory
        if verbose:
            print(f"Clearing existing cache directory: {cache_directory}")
        shutil.rmtree(cache_directory)
        os.makedirs(cache_directory)

        # Copy the R2 executable to the cache directory
        if verbose:
            print(f"Copying R2 executable to cache directory: {cache_directory}")
        shutil.copy(os.path.join(r2_storage_directory, "R2.e"), r2_path)
        
        # Copy the protocol file to the cache directory
        if verbose:
            print(f"Copying protocol file to cache directory: {cache_directory}")
        shutil.copy(protocol_path, os.path.join(cache_directory, "protocol.dat"))

        # Create the survey for the current iteration
        if verbose:
            print(f"Creating survey for training sample {i}/{num_samples}...")
        survey = generate2DSurvey(survey_length_nodes=survey_length_nodes,
                                survey_depth_nodes=survey_depth_nodes,cell_width=cell_width,
                                cell_depth=cell_depth, num_electrodes=num_electrodes,
                                electrode_sequence=electrode_sequence,
                                verbose=verbose)
        # Import our box_resistivity forward model as a res.dat file
        if verbose:
            print(f"Importing the forward model with buried box as res.dat file for training sample {i}/{num_samples}...")
        file_name = 'res.dat'
        survey.import_res_file(file_name)
        # Write the survey to an R2 input file
        if verbose:
            print(f"Writing the R2.in survey for training sample {i}/{num_samples} to cache directory: {cache_directory}")
        survey.write_to_file(cache_directory)

        # Randomly generate the parameters for the buried box
        box_width_m = rng.uniform(box_min_width_m, box_max_width_m)
        box_height_m = rng.uniform(box_min_height_m, box_max_height_m)
        if verbose:
            print(f"Resistivity mode: {resistivity_mode}")
        if resistivity_mode == "log-uniform":
            ### Consider log10 distribution for resistivity to avoid bias towards higher resistivity values
            box_min_log_resistivity = math.log10(box_min_resistivity)
            box_max_log_resistivity = math.log10(box_max_resistivity)
            box_log_resistivity = rng.uniform(box_min_log_resistivity, box_max_log_resistivity)
            box_resistivity = 10 ** box_log_resistivity
        elif resistivity_mode == "linear-uniform":
            box_resistivity = rng.uniform(box_min_resistivity, box_max_resistivity)
            box_log_resistivity = math.log10(box_resistivity)
        else:
            raise ValueError(f"Invalid resistivity_mode: {resistivity_mode}. Must be 'log-uniform' or 'linear-uniform'.")

        if verbose:
            print(f"Randomly generated box parameters:")
            print(f"Box width: {box_width_m:.2f} m")
            print(f"Box height: {box_height_m:.2f} m")
            print(f"Box log10 resistivity: {box_log_resistivity:.2f} log10(ohm.m)")
            print(f"Box resistivity: {box_resistivity:.2f} ohm.m")
            #TODO - Add background resistivity to the box parameters CSV file for each iteration

        # Randomly generate the x and z coordinates for the buried box, ensuring that the box is entirely within the survey area
        x_start = rng.uniform(0, survey_length_m - box_width_m)
        x_end = x_start + box_width_m
        z_start = rng.uniform(box_min_depth_m, box_max_depth_m - box_height_m)
        z_end = z_start - box_height_m

        if verbose:
            print(f"Randomly generated box coordinates:")
            print(f"x_start: {x_start:.2f} m, x_end: {x_end:.2f} m")
            print(f"z_start: {z_start:.2f} m, z_end: {z_end:.2f} m")

        # Read the forward model from the R2 forward_model.dat file
        if verbose:
            print(f"Reading isotropic forward model from R2 forward_model.dat file in cache_isotropic directory: {cache_isotropic_directory}")
            print("This is used to find all coordinates for the survey and to create the buried box in the forward model.")
        file_path = os.path.join(cache_isotropic_directory,"forward_model.dat")
        forward_model = pd.read_csv(file_path, header=None,
                                    # delim_whitespace=True,
                                    # sep=r"[ ]{2,}",
                                    sep=r"[ ]{1,}",
                                    names=["x", "z", "resis","log10(resis)"])
        
        # Create the buried box in the forward model
        if verbose:
            print("Creating buried box for the forward model...")
        #TODO - Optional - add background resistivity to the create buried_box function?
        forward_model = create_buried_box(forward_model,x_start,x_end,
                        z_start,z_end,box_resistivity,
                        background_resistivity=background_resistivity)
        
        # Copy and override the izotropic forward model to the cache directory as res.dat for the R2 forward model to use
        file_path = os.path.join(cache_directory, 'res.dat')
        # Copy the isotropic forward model
        shutil.copy(os.path.join(cache_isotropic_directory, "forward_model.dat"), file_path) #Recall that we are using the output foward model as the base of our new input resoloution.
        # Clear existing lines in the res.dat file
        with open(file_path, "w") as f:
            f.write(f"")
        # Write the modified forward model to the res.dat file
        for index, line in forward_model.iterrows():
            with open(file_path, "a") as f:
                f.write(f"   {line.x:.5E}   {line.z:.5E}   {line.resis:.5E}   {line['log10(resis)']:.5E}\n")

        # Run the foward model with the buried box and generate the apparent resistivity measurements
        if verbose:
            print(f"Running the foward model for the {i}th survey.")
        # REVIEW: replaced subprocess.run + print-on-error with run_r2 (AI generated). See the 0th survey above.
        if verbose:
            print(f"Running R2 forward model with command: ./R2.e (cwd={cache_directory})")
        run_r2(cache_directory, expected_measurements=protocol.shape[0], verbose=verbose)

        # Copy the forward model and apparent resistivity measurements to the training data directory with the iteration number in the filename
        if verbose:
            print(f"Copying the forward model and apparent resistivity measurements to the training data directory: {training_data_directory}")
        shutil.copy(os.path.join(cache_directory, "forward_model.dat"), os.path.join(training_data_input_directory, f"forward_model_{i}.dat"))
        shutil.copy(os.path.join(cache_directory, "R2_forward.dat"), os.path.join(training_data_output_directory, f"R2_forward_{i}.dat"))

        # Copy the box parameters to a CSV file in the training data directory with the iteration number in the filename
        if verbose:
            print(f"Appending the box parameters to a CSV file in the training data directory: {training_data_directory}")
        box_params_df = pd.DataFrame({
            "iteration": [i],
            "box_width_m": [box_width_m],
            "box_height_m": [box_height_m],
            "survey_length_m": [survey_length_m],
            "survey_depth_m": [survey_depth_m],
            "survey_cell_width_m": [cell_width],
            "survey_cell_depth_m": [cell_depth],
            "survey_num_electrodes": [num_electrodes],
            "log10_box_resistivity": [box_log_resistivity],
            "box_resistivity": [box_resistivity],
            "x_start": [x_start],
            "x_end": [x_end],
            "z_start": [z_start],
            "z_end": [z_end]
        })
        box_params_file_path = os.path.join(training_data_directory, f"box_parameters{suffix}.csv")
        if not os.path.exists(box_params_file_path):
            box_params_df.to_csv(box_params_file_path, index=False, mode="w")
        else:
            box_params_df.to_csv(box_params_file_path, index=False, mode="a", header=False)


        #TODO - Run foward model (output supressed unless verbose=True)
        #TODO - Each Verbose line should specify the function it is in
        #TODO - Add noise to the apparent resistivity measurements? (possibly not) OR DELETE NOISE INPUT (Add instead to inverse?)
        #TODO - modify protcol generator to make start index=1?

    # Remove private scratch space of a parallel segment
    if parallel_segment:
        shutil.rmtree(cache_directory, ignore_errors=True)
        shutil.rmtree(cache_isotropic_directory, ignore_errors=True)
        if os.path.exists(protocol_path):
            os.remove(protocol_path)
    return 0


def merge_box_parameter_csvs(working_directory, expected_num_samples=None):
    """
    Merges training_data/box_parameters_<tag>.csv segment files into training_data/box_parameters.csv,
    sorted by 'iteration'. Segment files are left in place.

    Raises ValueError if no segment files exist, if iterations are duplicated, or if
    expected_num_samples is given and the iterations are not exactly 1..expected_num_samples.
    """
    import glob
    training_data_directory = os.path.join(working_directory, "training_data")
    segment_files = sorted(glob.glob(os.path.join(training_data_directory, "box_parameters_*.csv")))
    if not segment_files:
        raise ValueError(f"No box_parameters_<tag>.csv files found in {training_data_directory}")
    merged = pd.concat([pd.read_csv(f) for f in segment_files], ignore_index=True)
    # Segment CSVs are written in append mode, so a re-run segment leaves exact repeat rows. With per-sample
    # seeding these are identical and safe to drop; same iteration with different values is a real conflict.
    merged = merged.drop_duplicates().sort_values("iteration")
    if merged["iteration"].duplicated().any():
        raise ValueError("Conflicting rows with the same iteration found across segment files.")
    if expected_num_samples is not None and list(merged["iteration"]) != list(range(1, expected_num_samples + 1)):
        raise ValueError(f"Iterations are not exactly 1..{expected_num_samples}; a segment may have failed.")
    merged.to_csv(os.path.join(training_data_directory, "box_parameters.csv"), index=False)
    return merged