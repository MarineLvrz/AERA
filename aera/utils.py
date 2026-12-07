"""
Utility functions.

Contains the following important functions:
- validate_df : Used to check if an end-user given pandas.DataFrame
    contains all the necessary data and is correctly formatted.
- _load_dat_df: Allows to read and assign prescribed input data.
- get_base_df : A helper function that facilitates the creation of
    the pandas.DataFrame instance which is needed by
    `aera.core.get_adaptive_emissions`.
"""

from pathlib import Path

import numpy as np
import pandas as pd

import aera


# First year of the dataframe returned by get_base_df.
MIN_YEAR = 1751
# Last year until which the prescribed land use and non-CO2 emissions must
# be available (see validate_df). The dataframe returned by get_base_df
# extends further, until LAST_YEAR_BASE_DF. # UHE
MAX_YEAR = 2300
LAST_YEAR_BASE_DF = 2499


def validate_df(df, year_x, model_start_year, observed_columns=()): # ML
    """
    Validate whether all necessary data is contained in `df`.
    Args:
        df (pandas.DataFrame): Template dataframe which can be
            filled with data and then used for the call to
            `aera.get_adaptive_emissions`.
        year_x (int): Year of the stocktake
        model_start_year (int): Year in which the historical
            simulation (pre-cursor for the adaptive scenario
            simulation) was started.
        observed_columns (iterable of str): Columns diagnosed from the
            model that the chosen target needs, e.g. ('temperature',)
            or ('omega_arag', 'atmc_content'). They must be available
            from model_start_year until year_x. The columns of the other
            targets are not checked, because they are expected to be
            empty. # UHE
    """

    model_start_year = max(1850, model_start_year)
    if model_start_year >= 1900:
        raise ValueError(
            'The historical run is too short for this algorithm.')

    col_years_dict = {
        'ff_emission': np.arange(model_start_year, year_x+1),
        'lu_emission': np.arange(model_start_year, MAX_YEAR+1),
        'non_co2_emission': np.arange(model_start_year, MAX_YEAR+1),
        }
    # Model output (temperature, omega_arag, atmospheric carbon content)
    # is not a prescribed scenario, so it can only be available up to the
    # year of the stocktake. # UHE
    for col_name in observed_columns:
        col_years_dict[col_name] = np.arange(model_start_year, year_x+1)
    for col_name, years in col_years_dict.items():
        col = df[col_name].dropna()
        if not np.all(np.isin(years, col.index.values)):
            missing_years_idx = np.argwhere(~np.isin(years, col.index.values))
            missing_years = years[missing_years_idx].flatten()
            raise ValueError(
                f'Necessary data in column {col_name} is missing.\n'
                'Data for the following years is missing but must be'
                f' available:\n {missing_years}.')


def _load_dat_df(f, column_names):
    """
    Read a prescribed input time series.

    The files have two whitespace-separated columns, year and value. Years
    are stored as mid-year (e.g. 1750.5) and truncated to the integer year.
    Missing years are filled by linear interpolation. The values are read
    exactly (round-trip parsing): the default parser of pandas before 3.1
    rounds some of them wrongly in the last digit, so results would depend
    on the pandas version. # UHE

    Args:
        f (str or pathlib.Path): File containing the time series.
        column_names (list[str]): Name of the value column.
    Returns:
        df (pandas.DataFrame): Time series indexed by integer year.
    """
    df = pd.read_table(
        f, header=None, index_col=0, sep=r"\s+", float_precision='round_trip') # ML
    df.columns = column_names
    df.index.name = 'year'
    df.index = [int(x) for x in df.index.values]
    # The reindex must include the last year of the file, otherwise the
    # final data point of every input file is silently dropped. # UHE
    df = df.reindex(
        np.arange(df.index.min(), df.index.max()+1)).interpolate()
    return df


def get_base_df(
        ):
    """
    Return dataframe which is used by get_adaptive_emissions.

    The dataframe is prefilled with the following data, contained in
    the `data` directory of the `aera` package (see data/README.md):
    - non_co2_emission: SSP1-2.6 non-CO2 emissions in CO2-fe
      (nonco2_emis_ssp126_v3.dat), in Pg C / yr.
    - lu_emission: Bern3D land use emissions, smoothed and scaled to
      the Global Carbon Project 2025 update
      (co2_luc_bern3d_smooth_scaled_to_GCP_update_20260921.dat), in
      Pg C / yr.
    - ff_emission: historical fossil fuel emissions of the Global
      Carbon Project 2025 update until 2025
      (co2_ff_GCP_update_20260921.dat), in Pg C / yr.
    - atmc_content: atmospheric carbon content derived from the
      historical ensemble members, 1861-2025
      (atmos_C_content_202600708.dat), in Pg C.
    The dataframe covers the years MIN_YEAR to LAST_YEAR_BASE_DF.

    Note: The returned pandas.DataFrame cannot be passed to
    `aera.core.get_adaptive_emissions` directly!
    The following steps are still necessary before calling
    `get_adaptive_emissions`:
    - For the temperature target: fill "temperature" column with
      temperature data from the model (in K).
    - For the omega_arag target: fill "omega_arag" column with
      aragonite saturation state data from the model, and the
      "atmc_content" column with the atmospheric carbon
      content diagnosed from the model (in Pg C), from the
      model start year until the year of the stocktake. The
      prefilled data is only the pre-AERA historical estimate
      and must be overwritten with the running model's own
      values at every stocktake. # UHE
    - Fill "ff_emission" column with CO2 emission data from
      year 2026 on.
    - If model-specific data is available for "lu_emission",
      and "non_co2_emission" columns, please overwrite the
      prefilled 'standard' data

    Returns:
        df (pandas.DataFrame): Template dataframe which can be
            filled with data and then used for the call to
            `aera.get_adaptive_emissions`.
    """
    # Data directory of the installed aera package
    data_dir = Path(aera.__file__).parent / 'data'
    non_co2_emission_file = data_dir / 'nonco2_emis_ssp126_v3.dat'
    lu_emission_file = data_dir / 'co2_luc_bern3d_smooth_scaled_to_GCP_update_20260921.dat' # ML 21.09.2026, Update GCP2025
    ff_emission_file = data_dir / 'co2_ff_GCP_update_20260921.dat' # ML 21.09.2026, Update GCP2025
    atmos_c_content_file = data_dir / 'atmos_C_content_202600708.dat' # UHE: Derived atmospheric C content in PgC from historical ensemble members (1861-2025)

    print(f'Use the following non-CO2 emission file: {non_co2_emission_file}')
    print(f'Use the following land use emission file: {lu_emission_file}')
    print(f'Use the following historical fossil fuel CO2 emission '
          f'file: {ff_emission_file}')
    print(f'Use the following historical atmospheric carbon content '
          f'file: {atmos_c_content_file}')

    df_list = []
    
    # Read and assign prescribed input data
    df_non_co2_emission = _load_dat_df(
        non_co2_emission_file, ['non_co2_emission'])
    df_list.append(df_non_co2_emission)

    df_ff_emission = _load_dat_df(
        ff_emission_file, ['ff_emission'])
    df_list.append(df_ff_emission)

    df_lu_emission = _load_dat_df(
        lu_emission_file, ['lu_emission'])
    df_list.append(df_lu_emission)
    
    df_c_content = _load_dat_df(
        atmos_c_content_file, ['atmc_content'])
    df_list.append(df_c_content)

    df = pd.concat(df_list, axis=1)

    # Take into account timesteps that are not assigned to any prescribed input data
    df['temperature'] = np.nan                     # ML
    df['omega_arag'] = np.nan                      # ML
    df.loc[2026:, 'ff_emission'] = np.nan      # ML
    df.loc[:1849, 'lu_emission'] = np.nan      # ML
    df.loc[:1849, 'non_co2_emission'] = np.nan # ML
    df.index.name = 'year'
    # Reorder columns
    df = df[['non_co2_emission', 'lu_emission', 'ff_emission',
             'temperature', 'atmc_content', 'omega_arag']] # ML

    return df.loc[MIN_YEAR:LAST_YEAR_BASE_DF]
