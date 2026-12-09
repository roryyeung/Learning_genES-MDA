import pandas as pd


def read_BGS_PRIME_survey_data(file_path):
    """
    Reads the BGS PRIME survey data from a .tab file and returns a DataFrame.

    Parameters:
    file_path (str): Path to the .tab file containing the survey data.

    Returns:
    pd.DataFrame: DataFrame containing the survey data.
    """
    # Read the .tab file into a DataFrame
    survey_data = pd.read_csv(file_path, sep='\t', header=0, skiprows=26)  # Adjust skiprows based on the actual file format
    survey_data = survey_data[['pt_line_number:', 'pt_calc_res:', "pt_calc_res_error:", 'pt_c1_no:', 'pt_c2_no:', 'pt_p1_no:', 'pt_p2_no:', 'pt_meas_voltage_mean:', 'pt_meas_voltage_error:']]
    survey_data.rename(columns={
        'pt_line_number:': 'pt_line_number',   
        'pt_calc_res:': 'pt_calc_res',
        'pt_calc_res_error:': 'pt_calc_res_error',
        'pt_c1_no:': 'pt_c1_no',
        'pt_c2_no:': 'pt_c2_no',
        'pt_p1_no:': 'pt_p1_no',
        'pt_p2_no:': 'pt_p2_no',
        'pt_meas_voltage_mean:': 'pt_meas_voltage_mean',
        'pt_meas_voltage_error:': 'pt_meas_voltage_error'
    }, inplace=True)
    survey_data.set_index('pt_line_number', inplace=True)  # Assuming 'Survey Point' is the column to set as index

    return survey_data