"""Definition of meta data storage functions."""

from pathlib import Path

import pandas as pd
import xarray as xr

from aera.emission_curve import EmissionCurve

def store_metadata(meta_file: str | Path, year_x: int,
                   s_ff_emission: pd.Series, s_total_co2_emission: pd.Series, s_total_ghg_emission: pd.Series, emission_curve: EmissionCurve,
                   land_sink: float, ocean_sink: float, s_atmc_growth: pd.Series, s_atmc_anth: pd.Series, budget_closure_residual: float,
                   atmc_sensitivity: float, atmc_threshold: float,
                   s_omega_arag_anth: pd.Series, omega_arag_target_abs: float, omega_arag_target_rel: float
                ) -> None:

    """Store metadata from emission calculations to files.

    Args:
        meta_file: Path to the metadata netCDF file
        year_x: Year of the stocktake
        s_ff_emission: Fossil fuel emission time series
        s_total_co2_emission: CO2 emission time series
        s_total_ghg_emission: Total greenhouse gas emission time series
        emission_curve: Emission curve object with calculated parameters.
            Note that its parameters (a, b, c, d) and its `reb` describe the
            atmospheric carbon growth rate and the remaining *atmospheric*
            carbon budget, not the emissions. The stored `reb_oa` column
            therefore changed units with respect to older, emission-based
            versions of the AERA. # UHE
        land_sink: Land carbon sink in Pg C / yr # UHE
        ocean_sink: Ocean carbon sink in Pg C / yr # UHE
        s_atmc_growth: Atmospheric carbon growth rate time series
            (in Pg C / yr), i.e. the quantity the curve was fitted on # UHE
        s_atmc_anth: Anthropogenic atmospheric carbon content time series
            (in Pg C) # UHE
        budget_closure_residual: How well the carbon budget of the model
            closes in year X, in Pg C / yr: the observed growth of the
            atmospheric carbon content minus the growth implied by the
            emissions and the diagnosed sinks. Independent of the d_mode
            of get_adaptive_emissions, and should stay close to zero # UHE
        atmc_sensitivity: Sensitivity of the aragonite saturation state to
            atmospheric carbon, in Pg C per unit of Omega # UHE
        atmc_threshold: Atmospheric carbon content at which the target is
            reached, in Pg C # UHE
        s_omega_arag_anth: Anthropogenic aragonite saturation state time series
        omega_arag_target_abs: Absolute aragonite saturation state target
        omega_arag_target_rel: Relative aragonite saturation state target

    Returns:
        None
    """

    meta_file = Path(meta_file)
    timeseries_csv = Path(str(meta_file) + '.timeseries.csv')
    scalar_csv = Path(str(meta_file) + '.scalar.csv')
    string_csv = Path(str(meta_file) + '.string.csv') # ML 07.05.2026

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
            columns=timeseries_columns+['year_stocktake', 'year']
            )
        df_timeseries = df_timeseries.set_index(['year_stocktake', 'year'])
    df_timeseries = df_timeseries.reindex(columns=timeseries_columns)

    try:
        df_scalar = pd.read_csv(scalar_csv, index_col=0, header=0, float_precision='round_trip')
    except FileNotFoundError:
        df_scalar = pd.DataFrame(
            columns=scalar_columns+['year_stocktake']
            )
        df_scalar = df_scalar.set_index(['year_stocktake'])
    df_scalar = df_scalar.reindex(columns=scalar_columns)

    # ML 30.11.2026, Refactoring
    # Targets
    df_scalar.loc[year_x, 'omega_arag_target_abs'] = omega_arag_target_abs

    # Year
    target_year_abs = emission_curve.target_year_rel + year_x

    # Budgets
    df_scalar.loc[year_x, 'ff_emission_budget'] = (
        s_ff_emission.loc[:target_year_abs].sum())
    df_scalar.loc[year_x, 'ff_emission_budget_5yrs'] = (
        s_ff_emission.loc[:year_x+5].sum()) # ML 18.06.2026, cumulative ff-emissions until 5 years after the stocktake year
    df_scalar.loc[year_x, 'total_co2_emission_budget'] = (
        s_total_co2_emission.loc[:target_year_abs].sum())
    df_scalar.loc[year_x, 'total_ghg_emission_budget'] = (
        s_total_ghg_emission.loc[:target_year_abs].sum()) # ML 13.05.26, we want to output the total ghg emission budget for both targets

    # Emission curve
    for col in [x for x in scalar_columns if x.startswith('ec_') and x.endswith('_oa')]:
        attribute = col[3:-3]
        df_scalar.loc[year_x, col] = getattr(emission_curve, attribute)
    df_scalar.loc[year_x, 'reb_oa'] = emission_curve.reb

    # Carbon cycle
    df_scalar.loc[year_x, 'land_sink'] = land_sink
    df_scalar.loc[year_x, 'ocean_sink'] = ocean_sink
    df_scalar.loc[year_x, 'atmc_sensitivity'] = atmc_sensitivity
    df_scalar.loc[year_x, 'atmc_threshold'] = atmc_threshold
    df_scalar.loc[year_x, 'budget_closure_residual'] = budget_closure_residual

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
    
    # Emissions
    for year in s_ff_emission.loc[:target_year_abs].index.values:
        df_timeseries.loc[
            (year_x, year), 'ff_emission'] = s_ff_emission.loc[year]
    for year in s_total_co2_emission.loc[:target_year_abs].index.values:
        df_timeseries.loc[
            (year_x, year), 'total_co2_emission'] = s_total_co2_emission.loc[year]
    for year in s_total_ghg_emission.loc[:target_year_abs].index.values:
        df_timeseries.loc[
            (year_x, year), 'total_ghg_emission'] = s_total_ghg_emission.loc[year] # ML 12.05.26, we want both targets to return the 3 emission time series
    
    # Ocean acidification
    for year in s_omega_arag_anth.loc[:target_year_abs].index.values:
        df_timeseries.loc[
            (year_x, year), 'omega_arag_anth'] = s_omega_arag_anth.loc[year]
    for year in s_omega_arag_anth.loc[:target_year_abs].index.values:
        df_timeseries.loc[
            (year_x, year), 'omega_arag_anth_rel'] = (
                  s_omega_arag_anth.loc[year] - omega_arag_target_abs + omega_arag_target_rel)
    
    # Atmospheric carbon
    for year in s_atmc_growth.loc[:target_year_abs].index.values:
        df_timeseries.loc[
            (year_x, year), 'atmc_growth'] = s_atmc_growth.loc[year]
    for year in s_atmc_anth.loc[:target_year_abs].index.values:
        df_timeseries.loc[
            (year_x, year), 'atmc_anth'] = s_atmc_anth.loc[year]
    
    df_timeseries.to_csv(timeseries_csv, float_format='%.17g')

    ds_timeseries = df_timeseries.to_xarray()
    ds_scalar = df_scalar.to_xarray()
    ds_string = df_string.to_xarray() # ML 07.05.2026

    ds = xr.merge([ds_timeseries, ds_scalar, ds_string], join='outer') # ML 07.05.2026, remove FutureWarning
    ds.to_netcdf(meta_file) # type: ignore
