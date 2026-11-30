"""Definition of meta data storage functions."""

from pathlib import Path

import pandas as pd
from build.lib.aera import emission_curve
import xarray as xr


def store_metadata(meta_file, year_x,
                   s_ff_emission, s_total_co2_emission, s_total_ghg_emission, ec_emission_curve,
                   s_temperature_anth, temperature_target_abs, temperature_target_rel
            ):
    
    meta_file = Path(meta_file)
    timeseries_csv = Path(str(meta_file) + '.timeseries.csv')
    scalar_csv = Path(str(meta_file) + '.scalar.csv')
    string_csv = Path(str(meta_file) + '.string.csv') # ML 07.05.2026

    # total_ghg_emission accounts for ff + luc + nonco2 emissions
    # total_co2_emission accounts for ff + luc emissions
    # ML 30.11.2026, Refactoring, we need same columns for both targets to ensure smooth creation of the combined meta data file.
    timeseries_columns = [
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
    scalar_columns = [
                        # Targets
                        'temperature_target_abs', 'omega_arag_target_abs',
                        # Budgets
                        'ff_emission_budget', 'ff_emission_budget_5yrs', 'total_co2_emission_budget', 'total_ghg_emission_budget',
                        # Emission curve: temperature target
                        'ec_a_temp', 'ec_b_temp', 'ec_c_temp', 'ec_d_temp', 'ec_slope_t1_temp', 'ec_slope_change_temp', 'ec_curvature_temp', 'ec_target_year_rel_temp', 'ec_overshoot_temp', 'ec_overshoot_integral_temp', 'reb_temp', 'ec_reb_diff_temp', 'ec_cost_temp',
                        # Emission curve: ocean acidification target
                        'ec_a_oa', 'ec_b_oa', 'ec_c_oa', 'ec_d_oa', 'ec_slope_t1_oa', 'ec_slope_change_oa', 'ec_curvature_oa', 'ec_target_year_rel_oa', 'ec_overshoot_oa', 'ec_overshoot_integral_oa','reb_oa', 'ec_reb_diff_oa', 'ec_cost_oa',
                        # Carbon cycle
                        'land_sink', 'ocean_sink', 'atmc_sensitivity', 'atmc_threshold', 'budget_closure_residual'
                     ]
    
    string_column = ['aera_target_variable'] # ML 07.05.2026

    try:
        df_timeseries = pd.read_csv(timeseries_csv, index_col=[0, 1], header=0, float_precision='round_trip')
    except FileNotFoundError:
        df_timeseries = pd.DataFrame(
            columns=timeseries_columns+['year_stocktake', 'year'])
        df_timeseries = df_timeseries.set_index(['year_stocktake', 'year'])
    df_timeseries = df_timeseries.reindex(columns=timeseries_columns)

    try:
        df_scalar = pd.read_csv(scalar_csv, index_col=0, header=0, float_precision='round_trip')
    except FileNotFoundError:
        df_scalar = pd.DataFrame(
            columns=scalar_columns+['year_stocktake'])
        df_scalar = df_scalar.set_index(['year_stocktake'])
    df_scalar = df_scalar.reindex(columns=scalar_columns)

    # Targets
    df_scalar.loc[year_x, 'temperature_target_abs'] = temperature_target_abs 

    # Year
    target_year_abs = ec_emission_curve.target_year_rel + year_x

    # Budgets
    df_scalar.loc[year_x, 'ff_emission_budget'] = (
            s_ff_emission.loc[:target_year_abs].sum())
    df_scalar.loc[year_x, 'ff_emission_budget_5yrs'] = (
            s_ff_emission.loc[:year_x+5].sum()) # ML 18.06.2026, cumulative ff-emissions until 5 years after the stocktake year
    df_scalar.loc[year_x, 'total_co2_emission_budget'] = ( 
        s_total_co2_emission.loc[:target_year_abs].sum()) # ML 13.05.26, we want to output the total ghg emission budget for both targets
    df_scalar.loc[year_x, 'total_ghg_emission_budget'] = ( 
        s_total_ghg_emission.loc[:target_year_abs].sum())

    # Emission curve
    for col in [x for x in scalar_columns if x.startswith('ec_') and x.endswith('_temp')]:
        attribute = col[3:-5]
        df_scalar.loc[year_x, col] = getattr(ec_emission_curve, attribute)
    df_scalar.loc[year_x, 'reb_temp'] = ec_emission_curve.reb


    # round all values except the emission curve coefficients (a, b, c, d).
    for col in df_scalar.columns:
        if col in ['ec_a_temp', 'ec_b_temp', 'ec_c_temp', 'ec_d_temp', 'ec_a_oa', 'ec_b_oa', 'ec_c_oa', 'ec_d_oa']:
            continue
        df_scalar[col] = df_scalar[col].map(lambda x: '%.3f' % x if pd.notna(x) else '')
    
    df_scalar.to_csv(scalar_csv, float_format='%.17g')

    # ML 07.05.2026, add emtpy column to store the string indicating which target we have chosen based on their REB
    try:
        df_string = pd.read_csv(string_csv, index_col=0, header=0)
    except FileNotFoundError:
        df_string = pd.DataFrame(
            columns=string_column+['year_stocktake'])
        df_string = df_string.set_index(['year_stocktake'])

    # Emission
    for year in s_ff_emission.loc[:target_year_abs].index.values:
        df_timeseries.loc[
            (year_x, year), 'ff_emission'] = s_ff_emission.loc[year]
    for year in s_total_co2_emission.loc[:target_year_abs].index.values:
        df_timeseries.loc[
            (year_x, year), 'total_co2_emission'] = s_total_co2_emission.loc[year]
    for year in s_total_ghg_emission.loc[:target_year_abs].index.values:
        df_timeseries.loc[
            (year_x, year), 'total_ghg_emission'] = s_total_ghg_emission.loc[year]

    # Temperature
    for year in s_temperature_anth.loc[:target_year_abs].index.values:
        df_timeseries.loc[
            (year_x, year), 'temperature_anth'] = s_temperature_anth.loc[year]
        df_timeseries.loc[
            (year_x, year), 'temperature_anth_rel'] = (
                  s_temperature_anth.loc[year] - temperature_target_abs + temperature_target_rel)

    df_timeseries.to_csv(timeseries_csv, float_format='%.17g')

    ds_timeseries = df_timeseries.to_xarray()
    ds_scalar = df_scalar.to_xarray()
    ds_string = df_string.to_xarray() # ML 07.05.2026

    ds = xr.merge([ds_timeseries, ds_scalar, ds_string], join='outer') # ML 07.05.2026, remove FutureWarning
    ds.to_netcdf(meta_file)