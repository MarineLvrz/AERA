"""Definition of meta data storage functions."""

from pathlib import Path

import pandas as pd
import xarray as xr

from aera.emission_curve import EmissionCurve


def store_metadata(meta_file: str | Path, omega_arag_target_rel: float, omega_arag_target_abs: float,
                   year_x: int, s_omega_arag_anth: pd.Series,
                   s_total_ghg_emission: pd.Series, s_total_co2_emission: pd.Series, s_ff_emission: pd.Series,
                   emission_curve: EmissionCurve,
                   s_atmc_anth: pd.Series, s_atmc_growth: pd.Series,
                   land_sink: float, ocean_sink: float,
                   atmc_sensitivity: float, atmc_threshold: float,
                   budget_closure_residual: float) -> None:
    """Store metadata from emission calculations to files.

    Args:
        meta_file: Path to the metadata netCDF file
        omega_arag_target_rel: Relative aragonite saturation state target
        omega_arag_target_abs: Absolute aragonite saturation state target
        year_x: Year of the stocktake
        s_omega_arag_anth: Anthropogenic aragonite saturation state time series
        s_total_ghg_emission: Total greenhouse gas emission time series
        s_total_co2_emission: CO2 emission time series
        s_ff_emission: Fossil fuel emission time series
        emission_curve: Emission curve object with calculated parameters.
            Note that its parameters (a, b, c, d) and its `reb` describe the
            atmospheric carbon growth rate and the remaining *atmospheric*
            carbon budget, not the emissions. The stored `reb` column
            therefore changed units with respect to older, emission-based
            versions of the AERA. # UHE
        s_atmc_anth: Anthropogenic atmospheric carbon content time series
            (in Pg C) # UHE
        s_atmc_growth: Atmospheric carbon growth rate time series
            (in Pg C / yr), i.e. the quantity the curve was fitted on # UHE
        land_sink: Land carbon sink in Pg C / yr # UHE
        ocean_sink: Ocean carbon sink in Pg C / yr # UHE
        atmc_sensitivity: Sensitivity of the aragonite saturation state to
            atmospheric carbon, in Pg C per unit of Omega # UHE
        atmc_threshold: Atmospheric carbon content at which the target is
            reached, in Pg C # UHE
        budget_closure_residual: How well the carbon budget of the model
            closes in year X, in Pg C / yr: the observed growth of the
            atmospheric carbon content minus the growth implied by the
            emissions and the diagnosed sinks. Independent of the d_mode
            of get_adaptive_emissions, and should stay close to zero # UHE

    Returns:
        None
    """

    meta_file = Path(meta_file)
    timeseries_csv = Path(str(meta_file) + '.timeseries.csv')
    scalar_csv = Path(str(meta_file) + '.scalar.csv')

    timeseries_columns = ['total_emission', 'ff_emission', 'omega_arag_anth', 'omega_arag_anth_rel',
                          'atmc_anth', 'atmc_growth']
    scalar_columns = [
        'omega_arag_target_abs', 'total_emission_budget', 'ff_emission_budget',
        'reb', 'ec_cost', 'ec_reb_diff', 'ec_overshoot_integral', 'ec_slope_t1',
        'ec_slope_change', 'ec_overshoot','ec_curvature', 'ec_target_year_rel',
        'ec_a', 'ec_b', 'ec_c', 'ec_d',
        'land_sink', 'ocean_sink', 'atmc_sensitivity', 'atmc_threshold',
        'budget_closure_residual',
        ]

    try:
        df_timeseries = pd.read_csv(timeseries_csv, index_col=[0, 1], header=0, float_precision='round_trip')
    except FileNotFoundError:
        df_timeseries = pd.DataFrame(
            columns=timeseries_columns+['year_stocktake', 'year']
            )
        df_timeseries = df_timeseries.set_index(['year_stocktake', 'year'])

    try:
        df_scalar = pd.read_csv(scalar_csv, index_col=0, header=0, float_precision='round_trip')
    except FileNotFoundError:
        df_scalar = pd.DataFrame(
            columns=scalar_columns+['year_stocktake']
            )
        df_scalar = df_scalar.set_index(['year_stocktake'])

    df_scalar.loc[year_x, 'omega_arag_target_abs'] = omega_arag_target_abs
    target_year_abs = emission_curve.target_year_rel + year_x
    df_scalar.loc[year_x, 'total_ghg_emission_budget'] = (
    s_total_ghg_emission.loc[:target_year_abs].sum()) # ML 13.05.26, we want to output the total ghg emission budget for both targets
    df_scalar.loc[year_x, 'total_co2_emission_budget'] = (
        s_total_co2_emission.loc[:target_year_abs].sum())
    df_scalar.loc[year_x, 'ff_emission_budget'] = (
        s_ff_emission.loc[:target_year_abs].sum())
    df_scalar.loc[year_x, 'ff_emission_budget_5yrs'] = (
        s_ff_emission.loc[:year_x+5].sum()) # ML 18.06.2026, cumulative ff-emissions until 5 years after the stocktake year
    df_scalar.loc[year_x, 'reb'] = emission_curve.reb
    df_scalar.loc[year_x, 'land_sink'] = land_sink
    df_scalar.loc[year_x, 'ocean_sink'] = ocean_sink
    df_scalar.loc[year_x, 'atmc_sensitivity'] = atmc_sensitivity
    df_scalar.loc[year_x, 'atmc_threshold'] = atmc_threshold
    df_scalar.loc[year_x, 'budget_closure_residual'] = budget_closure_residual
    for col in [x for x in scalar_columns if x.startswith('ec_')]:
        attribute = col[3:]
        df_scalar.loc[year_x, col] = getattr(emission_curve, attribute)

    # round all values except ec_a, ec_b, ec_c and ec_d
    for col in df_scalar.columns:
        if col in ['ec_a', 'ec_b', 'ec_c', 'ec_d']:
            continue
        df_scalar[col] = df_scalar[col].map(lambda x: '%.3f' % x)
    df_scalar.to_csv(scalar_csv, float_format='%.17g')

    for year in s_ff_emission.loc[:target_year_abs].index.values:
        df_timeseries.loc[
            (year_x, year), 'ff_emission'] = s_ff_emission.loc[year]
    for year in s_total_co2_emission.loc[:target_year_abs].index.values:
        df_timeseries.loc[
            (year_x, year), 'total_co2_emission'] = s_total_co2_emission.loc[year]
    for year in s_total_ghg_emission.loc[:target_year_abs].index.values:
        df_timeseries.loc[
            (year_x, year), 'total_ghg_emission'] = s_total_ghg_emission.loc[year] # ML 12.05.26, we want both targets to return the 3 emission time series
    for year in s_omega_arag_anth.loc[:target_year_abs].index.values:
        df_timeseries.loc[
            (year_x, year), 'omega_arag_anth_rel'] = (
                  s_omega_arag_anth.loc[year] - omega_arag_target_abs + omega_arag_target_rel)
    for year in s_atmc_anth.loc[:target_year_abs].index.values:
        df_timeseries.loc[
            (year_x, year), 'atmc_anth'] = s_atmc_anth.loc[year]
    for year in s_atmc_growth.loc[:target_year_abs].index.values:
        df_timeseries.loc[
            (year_x, year), 'atmc_growth'] = s_atmc_growth.loc[year]
    df_timeseries.to_csv(timeseries_csv, float_format='%.17g')

    ds_timeseries = df_timeseries.to_xarray()
    ds_scalar = df_scalar.to_xarray()

    ds = xr.merge([ds_timeseries, ds_scalar])
    ds.to_netcdf(meta_file) # type: ignore
