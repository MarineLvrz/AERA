"""Definition of meta data storage functions."""

from pathlib import Path

import pandas as pd
import xarray as xr

from aera.emission_curve import EmissionCurve

# ML 30.11.2026, Refactoring, we need same columns for both targets to ensure smooth creation of the combined meta data file.
TIMESERIES_COLUMNS = [
    # Emissions
    'ff_emission', 'total_co2_emission', 'total_ghg_emission',
    # Temperature
    'temperature_anth', 'temperature_anth_rel',
    # Ocean acidification
    'omega_arag_anth', 'omega_arag_anth_rel',
    # Atmospheric carbon
    'atmc_growth', 'atmc_anth'
]
# ML 30.11.2026, Refactoring, emission curve for the temperature and acidification target do not represent the same quantities. We store them separately in the scalar file.
SCALAR_COLUMNS = [
    # Targets
    'temperature_target_abs', 'omega_arag_target_abs',
    # Budgets
    'ff_emission_budget', 'ff_emission_budget_5yrs', 'total_co2_emission_budget', 'total_ghg_emission_budget',
    # Emission curve: temperature target
    'ec_a_temp', 'ec_b_temp', 'ec_c_temp', 'ec_d_temp', 'ec_slope_t1_temp', 'ec_slope_change_temp', 'ec_curvature_temp', 'ec_target_year_rel_temp', 'ec_overshoot_temp', 'ec_overshoot_integral_temp', 'reb_temp', 'ec_reb_diff_temp', 'ec_cost_temp',
    # Emission curve: ocean acidification target
    'ec_a_oa', 'ec_b_oa', 'ec_c_oa', 'ec_d_oa', 'ec_slope_t1_oa', 'ec_slope_change_oa', 'ec_curvature_oa', 'ec_target_year_rel_oa', 'ec_overshoot_oa', 'ec_overshoot_integral_oa', 'reb_oa', 'ec_reb_diff_oa', 'ec_cost_oa',
    # Carbon cycle
    'land_sink', 'ocean_sink', 'atmc_sensitivity', 'atmc_threshold', 'budget_closure_residual'
]
STRING_COLUMNS = ['aera_target_variable'] # ML 07.05.2026

# The emission curve coefficients are stored at full precision, all other
# scalars are rounded to three decimals.
UNROUNDED_SCALAR_COLUMNS = ['ec_a_temp', 'ec_b_temp', 'ec_c_temp', 'ec_d_temp',
                            'ec_a_oa', 'ec_b_oa', 'ec_c_oa', 'ec_d_oa']

# How the CSV files of the meta data are read and written. The two target
# branches used different settings before they were merged, and the values
# read back from the CSV feed the previous slope of the next stocktake, so
# each target keeps its own setting to reproduce its earlier runs exactly.
# To be replaced by a single binary format, see the phase 1 review. # UHE
#   - 'temperature_branch': pandas defaults, missing scalars written as 'nan'
#   - 'omega_arag_branch': round-trip float parsing, '%.17g' float format,
#     missing scalars written as empty fields
META_CSV_FORMATS = ('temperature_branch', 'omega_arag_branch')


# Variables of the combined meta file that are taken from the target that
# was not selected, by selected target. All other variables come from the
# selected target. Taken over from combine_meta_data_file.py. # ML
COMBINED_FIELDS_FROM_OTHER_TARGET = {
    'temperature': [
        'omega_arag_anth', 'omega_arag_anth_rel', 'atmc_growth', 'atmc_anth',
        'omega_arag_target_abs',
        'ec_a_oa', 'ec_b_oa', 'ec_c_oa', 'ec_d_oa', 'ec_slope_t1_oa',
        'ec_slope_change_oa', 'ec_curvature_oa', 'ec_target_year_rel_oa',
        'ec_overshoot_oa', 'ec_overshoot_integral_oa', 'reb_oa',
        'ec_reb_diff_oa', 'ec_cost_oa',
        'land_sink', 'ocean_sink', 'atmc_sensitivity', 'atmc_threshold',
        'budget_closure_residual'],
    'omega_arag': [
        'temperature_anth', 'temperature_anth_rel', 'temperature_target_abs',
        'ec_a_temp', 'ec_b_temp', 'ec_c_temp', 'ec_d_temp', 'ec_slope_t1_temp',
        'ec_slope_change_temp', 'ec_curvature_temp', 'ec_target_year_rel_temp',
        'ec_overshoot_temp', 'ec_overshoot_integral_temp', 'reb_temp',
        'ec_reb_diff_temp', 'ec_cost_temp'],
}


def calculate_ff_emission_budget_5yrs(s_ff_emission: pd.Series,
                                      year_x: int) -> float:
    """Cumulative fossil fuel emissions (Pg C) from the start of the series
    until five years after the stocktake year. # ML 18.06.2026"""
    return s_ff_emission.loc[:year_x+5].sum()


def store_combined_metadata(combined_meta_file: str | Path,
                            meta_files: dict[str, str | Path], year_x: int,
                            selected_target: str) -> None:
    """Append the stocktake year_x to the combined meta file.

    The combined meta file has one entry per stocktake with the variables
    of the target that was selected, plus the target-specific variables of
    the other target (COMBINED_FIELDS_FROM_OTHER_TARGET), and the name of
    the selected target in `aera_target_variable`. It has the layout of the
    file written by combine_meta_data_file.py. If the file already holds
    year_x, that entry is replaced.

    Args:
        combined_meta_file: Path to the combined meta data netCDF file.
        meta_files: Meta file of each target, {'temperature': ...,
            'omega_arag': ...}, as written by store_metadata for year_x.
        year_x: Year of the stocktake.
        selected_target: 'temperature' or 'omega_arag'.
    """
    meta_data_by_target = {}
    for target_name, meta_file in meta_files.items():
        with xr.open_dataset(meta_file, engine='netcdf4') as ds:
            meta_data_by_target[target_name] = ds.load()
    other_target = next(name for name in meta_files if name != selected_target)

    # Lists keep the year_stocktake dimension
    meta_data_year_x = meta_data_by_target[selected_target].sel(
        year_stocktake=[year_x])
    for key in COMBINED_FIELDS_FROM_OTHER_TARGET[selected_target]:
        meta_data_year_x[key] = meta_data_by_target[other_target][key].sel(
            year_stocktake=[year_x])
    meta_data_year_x['aera_target_variable'] = ('year_stocktake', [selected_target])

    combined_meta_file = Path(combined_meta_file)
    if combined_meta_file.exists():
        with xr.open_dataset(combined_meta_file, engine='netcdf4') as ds:
            meta_data_combined = ds.load()
        meta_data_combined = meta_data_combined.drop_sel(
            year_stocktake=[year_x], errors='ignore')
        meta_data_year_x = xr.concat(
            [meta_data_combined, meta_data_year_x], dim='year_stocktake',
            data_vars='all', join='outer')
    # A string variable loaded from the file keeps the width of its longest
    # entry so far as encoding (e.g. <U10 for 'omega_arag'); writing with that
    # encoding would cut longer new entries ('temperature' -> 'temperatur',
    # '1056.387' -> '1056.38'). Write the strings with their full length. # UHE
    for variable in meta_data_year_x.variables.values():
        if variable.dtype.kind in 'UO':
            variable.encoding.pop('dtype', None)
    meta_data_year_x.to_netcdf(combined_meta_file)


def store_metadata(meta_file: str | Path, year_x: int, target_suffix: str,
                   s_ff_emission: pd.Series, s_total_co2_emission: pd.Series,
                   s_total_ghg_emission: pd.Series, emission_curve: EmissionCurve,
                   scalars_target: dict[str, float],
                   scalars_carbon_cycle: dict[str, float],
                   timeseries_target: list[tuple[str, pd.Series]],
                   meta_csv_format: str) -> None:
    """Store metadata from emission calculations to files.

    Args:
        meta_file: Path to the metadata netCDF file. The CSV files
            `<meta_file>.scalar.csv` and `<meta_file>.timeseries.csv` are
            written next to it and read back at the next stocktake.
        year_x: Year of the stocktake
        target_suffix: Suffix of the emission curve columns of the target,
            'temp' or 'oa'. # UHE
        s_ff_emission: Fossil fuel emission time series (Pg C / yr)
        s_total_co2_emission: CO2 emission time series, ff + lu (Pg C / yr)
        s_total_ghg_emission: Total greenhouse gas emission time series,
            ff + lu + non-CO2 (Pg C / yr, CO2-fe)
        emission_curve: Emission curve object with calculated parameters.
            For the omega_arag target its parameters (a, b, c, d) and its
            `reb` describe the atmospheric carbon growth rate and the
            remaining *atmospheric* carbon budget, not the emissions. # UHE
        scalars_target: Target value(s) to store, e.g.
            {'temperature_target_abs': ...}. # UHE
        scalars_carbon_cycle: Carbon cycle diagnostics to store (land and
            ocean sink, sensitivity, threshold, budget closure residual).
            Empty for the temperature target. # UHE
        timeseries_target: (column, series) pairs of target-specific time
            series, stored from the start of the series until the target
            year. # UHE
        meta_csv_format: One of META_CSV_FORMATS, see there. # UHE

    Returns:
        None
    """
    if meta_csv_format not in META_CSV_FORMATS:
        raise ValueError(f'meta_csv_format must be one of {META_CSV_FORMATS}, '
                         f'got {meta_csv_format!r}')
    omega_arag_csv = meta_csv_format == 'omega_arag_branch'
    read_kwargs = {'float_precision': 'round_trip'} if omega_arag_csv else {}
    write_kwargs = {'float_format': '%.17g'} if omega_arag_csv else {}

    meta_file = Path(meta_file)
    timeseries_csv = Path(str(meta_file) + '.timeseries.csv')
    scalar_csv = Path(str(meta_file) + '.scalar.csv')
    string_csv = Path(str(meta_file) + '.string.csv') # ML 07.05.2026

    try:
        df_timeseries = pd.read_csv(timeseries_csv, index_col=[0, 1], header=0, **read_kwargs)
    except FileNotFoundError:
        df_timeseries = pd.DataFrame(
            columns=TIMESERIES_COLUMNS+['year_stocktake', 'year'])
        df_timeseries = df_timeseries.set_index(['year_stocktake', 'year'])
    df_timeseries = df_timeseries.reindex(columns=TIMESERIES_COLUMNS)

    try:
        df_scalar = pd.read_csv(scalar_csv, index_col=0, header=0, **read_kwargs)
    except FileNotFoundError:
        df_scalar = pd.DataFrame(
            columns=SCALAR_COLUMNS+['year_stocktake'])
        df_scalar = df_scalar.set_index(['year_stocktake'])
    df_scalar = df_scalar.reindex(columns=SCALAR_COLUMNS)

    # Targets
    for col, value in scalars_target.items():
        df_scalar.loc[year_x, col] = value

    # Year
    target_year_abs = emission_curve.target_year_rel + year_x

    # Budgets
    df_scalar.loc[year_x, 'ff_emission_budget'] = (
        s_ff_emission.loc[:target_year_abs].sum())
    df_scalar.loc[year_x, 'ff_emission_budget_5yrs'] = (
        calculate_ff_emission_budget_5yrs(s_ff_emission, year_x))
    df_scalar.loc[year_x, 'total_co2_emission_budget'] = (
        s_total_co2_emission.loc[:target_year_abs].sum())
    df_scalar.loc[year_x, 'total_ghg_emission_budget'] = (
        s_total_ghg_emission.loc[:target_year_abs].sum()) # ML 13.05.26, we want to output the total ghg emission budget for both targets

    # Emission curve
    suffix = f'_{target_suffix}'
    for col in [x for x in SCALAR_COLUMNS if x.startswith('ec_') and x.endswith(suffix)]:
        attribute = col[3:-len(suffix)]
        df_scalar.loc[year_x, col] = getattr(emission_curve, attribute)
    df_scalar.loc[year_x, f'reb{suffix}'] = emission_curve.reb

    # Carbon cycle
    for col, value in scalars_carbon_cycle.items():
        df_scalar.loc[year_x, col] = value

    # round all values except the emission curve coefficients (a, b, c, d).
    for col in df_scalar.columns:
        if col in UNROUNDED_SCALAR_COLUMNS:
            continue
        if omega_arag_csv:
            df_scalar[col] = df_scalar[col].map(lambda x: '%.3f' % x if pd.notna(x) else '')
        else:
            df_scalar[col] = df_scalar[col].map(lambda x: '%.3f' % x)

    df_scalar.to_csv(scalar_csv, **write_kwargs)

    # ML 07.05.2026, add empty column to store the string indicating which target we have chosen based on their REB
    try:
        df_string = pd.read_csv(string_csv, index_col=0, header=0)
    except FileNotFoundError:
        df_string = pd.DataFrame(
            columns=STRING_COLUMNS+['year_stocktake'])
        df_string = df_string.set_index(['year_stocktake'])

    # Emissions. The first loop creates the rows of this stocktake, from
    # the start of the emission series until the target year.
    timeseries = [
        ('ff_emission', s_ff_emission),
        ('total_co2_emission', s_total_co2_emission),
        ('total_ghg_emission', s_total_ghg_emission), # ML 12.05.26, we want both targets to return the 3 emission time series
    ] + list(timeseries_target)
    for col, series in timeseries:
        for year in series.loc[:target_year_abs].index.values:
            df_timeseries.loc[(year_x, year), col] = series.loc[year]

    df_timeseries.to_csv(timeseries_csv, **write_kwargs)

    ds_timeseries = df_timeseries.to_xarray()
    ds_scalar = df_scalar.to_xarray()
    ds_string = df_string.to_xarray() # ML 07.05.2026

    ds = xr.merge([ds_timeseries, ds_scalar, ds_string], join='outer') # ML 07.05.2026, remove FutureWarning
    ds.to_netcdf(meta_file) # type: ignore
