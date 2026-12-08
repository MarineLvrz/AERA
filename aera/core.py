"""
Core functions of the AERA algorithm.

Contains the following functions:

- get_adaptive_emissions : MAIN FUNCTION. Calculate "optimal" near-future
    CO2 emissions for a temperature or an aragonite saturation state
    target. Keeps the keyword arguments of the two target branches it
    was merged from.
- get_adaptive_emissions_most_stringent : Run the stocktake for both
    targets and select the emissions of the most stringent one.
- run_stocktake : The stocktake itself, for any target defined in
    `aera.targets`.
- _calculate_previous_emission_slope : Calculate the slope at year X by
    using the emission curve from the previous stocktake.

The target-specific calculations (anthropogenic signal, remaining budget,
conversion of the curve into emissions) live in `aera.targets`. The
names they had in the target branches are re-exported here.
"""

from pathlib import Path
from typing import Callable, NamedTuple

import numpy as np
import pandas as pd
import xarray as xr

from aera import emission_curve, io, utils
from aera.targets import ( # noqa: F401 (re-exported for backward compatibility)
    WINLEN_ANTH, WINLEN_D, WINLEN_GROWTH, OmegaAragTarget, TemperatureTarget,
    _resolve_custom_func, calculate_absolute_target_temperature,
    calculate_relative_target_omega_aragonite, calculate_remaining_atmc_budget,
    calculate_remaining_budget, calculate_remaining_emission_budget,
    extrapolated_runmean, extrapolated_runmean_anth,
    extrapolated_runmean_anth_omega_arag, extrapolated_runmean_anth_temp, runmean)

# Number of years the curve is extended beyond the target year, in case
# models need emissions from the year ahead to calculate monthly emissions
# in the 2nd half of the year (arbitrary number).
ADDITIONAL_YEARS = 5


def _calculate_previous_emission_slope(year_x: int, meta_file: str | Path,
                                       target_suffix: str) -> float | None: # ML
    """
    Calculate the slope at Year X by using the emission
    curve from the previous stocktake.

    To make the emission curve as smooth as possible the
    AERA algorithm has to use the previously calculated
    emission curve parameters (i.e. a, b, and c).

    Args:
        year_x (int): Current year in which the emissions for the next
            five years should be calculated.
        meta_file (str or pathlib.Path): File for temporary data which
            should be transferred from one run of the AERA algorithm
            to the next.
        target_suffix (str): Suffix of the emission curve columns of the
            target, 'temp' or 'oa'. Each target continues its own curve,
            because the curves of the two targets describe different
            quantities. # UHE

    Returns:
        Slope of the previous curve at year X (Pg C / yr2), or None if
        there is no meta file or no stocktake five years before year X.

    Raises:
        ValueError: If the curve parameters of the previous stocktake are
            NaN, e.g. because the meta file of the other target was given.
    """
    meta_file = Path(meta_file)
    if not meta_file.exists():
        return None
    with xr.open_dataset(meta_file) as ds:
        if year_x - 5 not in ds.year_stocktake.values:
            print(f'year_stocktake = {year_x - 5} not found in the meta file. '
                  'Cannot calculate previous emission slope.')
            return None
        try:
            a = ds[f'ec_a_{target_suffix}'].sel(year_stocktake=year_x-5)
            b = ds[f'ec_b_{target_suffix}'].sel(year_stocktake=year_x-5)
            c = ds[f'ec_c_{target_suffix}'].sel(year_stocktake=year_x-5)
        except KeyError:
            # The stocktake exists but not the columns of this target: the
            # meta file was written in an older format (e.g. ec_a instead of
            # ec_a_oa). # UHE
            print(f'WARNING: emission curve parameters ec_*_{target_suffix} '
                  f'not found for year_stocktake = {year_x - 5}. The meta file '
                  'may be in an older format. The previous slope is not used.')
            return None
        a, b, c = float(a), float(b), float(c)
    t = 5
    slope = 3 * a * t**2 + 2 * b * t + c
    # Each meta file holds the curve columns of both targets, so missing
    # parameters show up as NaN, not as KeyError. # ML 04.12.2026
    if np.isnan(slope):
        raise ValueError(
            f'Emission curve parameters ec_*_{target_suffix} for year_stocktake '
            f'= {year_x - 5} are NaN in {meta_file} (a={a}, b={b}, c={c}). '
            'Is this the meta file of the right target?')
    return slope


def run_stocktake(
        target: TemperatureTarget | OmegaAragTarget, year_x: int,
        model_start_year: int, df: pd.DataFrame, meta_file: str | Path,
        reb_tolerance: float = emission_curve.DEFAULT_REB_TOLERANCE,
        overshoot_tolerance: float = emission_curve.DEFAULT_OVERSHOOT_TOLERANCE,
        ) -> pd.Series:
    """
    Run one AERA stocktake for the given target.

    1. The target calculates its remaining budget and the carbon flux
       timeseries the emission curve continues.
    2. The cheapest cubic curve that continues this flux and integrates to
       the remaining budget is searched (EmissionCurve.get_cheapest_curve),
       starting from the slope of the previous stocktake's curve.
    3. The curve is written into the flux timeseries, and the target
       converts it into emissions.
    4. All results are stored in the meta file.

    Args:
        target: A target from `aera.targets`.
        year_x, model_start_year, df, meta_file, reb_tolerance,
            overshoot_tolerance: See get_adaptive_emissions.

    Returns:
        s_ff_emission (pd.Series): Annual globally integrated fossil fuel
            CO2 emission time series (in Pg C / yr), from the year after
            the stocktake until ADDITIONAL_YEARS + 1 years after the target
            year.
    """
    s_ff_emission, year1, year2 = _run_stocktake(
        target, year_x, model_start_year, df, meta_file, reb_tolerance,
        overshoot_tolerance)
    return s_ff_emission.loc[year1:year2]


def _run_stocktake(
        target: TemperatureTarget | OmegaAragTarget, year_x: int,
        model_start_year: int, df: pd.DataFrame, meta_file: str | Path,
        reb_tolerance: float, overshoot_tolerance: float,
        ) -> tuple[pd.Series, int, int]:
    """
    See run_stocktake. Returns the full fossil fuel emission series,
    including the history, and the first and last year of the emissions
    that run_stocktake returns.
    """
    print('--------------------------------')
    print(f'AERA stocktake {year_x}, target: {target.name}')
    print('--------------------------------')

    # Some CMIP5 models start later than 1850. The earliest start year
    # is 1850 because no observed temperature record exists before.
    # Simulated parameters before 1850 are not used
    model_start_year = max(1850, model_start_year)
    utils.validate_df(df, year_x, model_start_year, target.observed_columns)

    # 1. Remaining budget and carbon flux the curve continues
    curve_inputs = target.curve_inputs(df, year_x, model_start_year)

    # 2. Slope at year X as estimated at the previous stocktake of the same
    # target, and the cheapest curve
    previous_slope = _calculate_previous_emission_slope(
        year_x, meta_file, target.meta_suffix)
    print(f'Slope of the previous curve at year X [Pg C / yr2]: {previous_slope}')

    ec = emission_curve.EmissionCurve.get_cheapest_curve(
        curve_inputs.s_fitted_carbon_flux, year_x, curve_inputs.reb,
        curve_inputs.slope_tm1, previous_slope,
        d_heuristic=curve_inputs.d_heuristic,
        reb_tolerance=reb_tolerance,
        overshoot_tolerance=overshoot_tolerance) # UHE
    # Express the budget mismatch in units of the target, so that it can be
    # compared with the remaining distance to the target. # UHE
    if curve_inputs.sensitivity:
        sensitivity = abs(curve_inputs.sensitivity)
        print(f'Curve integral - REB in units of {target.variable_units}: '
              f'{ec.reb_diff / sensitivity:+.4f} (tolerance '
              f'±{reb_tolerance / sensitivity:.4f}; remaining '
              f'distance to the target: {curve_inputs.reb / sensitivity:.4f})')

    # 3. Write the curve into the flux timeseries, from the year after the
    # stocktake until ADDITIONAL_YEARS + 1 years after the target year
    t = np.arange(1, ec.target_year_rel + ADDITIONAL_YEARS + 2)
    year1 = int(year_x + 1)
    year2 = int(year1 + ec.target_year_rel) + ADDITIONAL_YEARS
    curve_inputs.s_fitted_carbon_flux.loc[year1:year2] = ec.get_values(t=t)

    emissions = target.emissions_from_curve(df, year_x, curve_inputs)

    # 4. Store data to metafile for debug and post-analysis
    target_metadata = target.metadata(curve_inputs, emissions)
    io.store_metadata(
        meta_file=meta_file, year_x=year_x, target_suffix=target.meta_suffix,
        s_ff_emission=emissions.s_ff_emission,
        s_total_co2_emission=emissions.s_total_co2_emission,
        s_total_ghg_emission=emissions.s_total_ghg_emission,
        emission_curve=ec,
        scalars_target=target_metadata.scalars_target,
        scalars_carbon_cycle=target_metadata.scalars_carbon_cycle,
        timeseries_target=target_metadata.timeseries_target)

    return emissions.s_ff_emission, year1, year2


def get_adaptive_emissions(
        *, year_x: int, model_start_year: int, df: pd.DataFrame,
        meta_file: str | Path, combined_meta_file: str | Path | None = None,
        # Temperature target
        temperature_target_rel: float | None = None,
        temperature_target_type: int | None = None,
        custom_anth_temperature_func: Callable | None = None,
        # Aragonite saturation state target
        omega_arag_target_abs: float | None = None,
        custom_anth_omega_arag_func: Callable | None = None,
        land_sink: float | None = None, ocean_sink: float | None = None,
        sink_n_years: int | None = None, d_mode: str | None = None,
        omega_arag_winlen_anth: int | None = None,
        # Emission curve
        reb_tolerance: float = emission_curve.DEFAULT_REB_TOLERANCE,
        overshoot_tolerance: float = emission_curve.DEFAULT_OVERSHOOT_TOLERANCE,
        # Misspelt names used by the target branches, still accepted
        costum_anth_temperature_func: Callable | None = None,
        costum_anth_omega_arag_func: Callable | None = None,
        ) -> pd.Series:
    """
    Calculate "optimal" near-future CO2 emissions.

    A full time series with CO2 emissions is returned, but only the next
    five years are used in an AERA simulation. However, some
    models calculate monthly emission data for the second half of the year
    using already the annual emissions from the following year. Such models
    therefore need at least one year more than these five years.

    The target is chosen by the arguments: pass `temperature_target_rel`
    and `temperature_target_type` for a temperature target, or
    `omega_arag_target_abs` for an aragonite saturation state target, not
    both. All arguments are keyword-only, so the calls of the run scripts
    written for the two target branches work unchanged. See
    `aera.targets.TemperatureTarget` and `aera.targets.OmegaAragTarget` for
    the target-specific arguments and for how each target works.

    Args:
        year_x (int): Current year in which the emissions for the next
            five years should be calculated.
        model_start_year (int): Year in which the historical
            simulation (pre-cursor for the adaptive scenario simulation)
            was started.
        df (pd.DataFrame): Pandas dataframe with years (int) as index
            and the following columns (see utils.get_base_df which
            provides a skeleton of this dataframe):
            - ff_emission: Global annual total fossil fuel CO2
              emission time series (in Pg C / yr).
            - lu_emission: Global annual total land use change
              CO2 emission time series (in Pg C / yr).
            - non_co2_emission: Global annual total non-CO2 emission (in
              CO2-eq Pg C / yr)
            - temperature (temperature target only): Global annual mean
              temperature (in K), from the model start year until year_x.
            - omega_arag (omega_arag target only): Global or regional
              annual mean aragonite saturation state (dimensionless), from
              the model start year until year_x.
            - atmc_content (omega_arag target only): Global atmospheric
              carbon content diagnosed from the model (in Pg C), from the
              model start year until year_x. # UHE
        meta_file (str or pathlib.Path): File for temporary data which
            should be transferred from one run of the AERA algorithm
            to the next. Use one meta file per target: the emission curve
            parameters of the omega_arag target (ec_*_oa) describe the
            atmospheric carbon growth rate rather than the emissions.
        combined_meta_file (str or pathlib.Path, optional): Not used. Kept
            so that the calls of the existing run scripts keep working. To
            run both targets and write the combined meta file, use
            get_adaptive_emissions_most_stringent.
        temperature_target_rel (float): Temperature target relative to the
            reference period (e.g. 1.5 K).
        temperature_target_type (int): 1 or 2, see TemperatureTarget.
        custom_anth_temperature_func (Callable, optional): See
            TemperatureTarget.
        omega_arag_target_abs (float): Absolute aragonite saturation state
            target (e.g. 2.75, dimensionless).
        custom_anth_omega_arag_func (Callable, optional): See
            OmegaAragTarget.
        land_sink, ocean_sink (float, optional): Land and ocean carbon sink
            in Pg C / yr. Default 0. See OmegaAragTarget. # UHE
        sink_n_years (int, optional): Default 6. See OmegaAragTarget. # UHE
        d_mode (str, optional): Default 'budget'. See OmegaAragTarget. # UHE
        omega_arag_winlen_anth (int, optional): Window length, in years, of
            the anthropogenic signal of the aragonite saturation state and
            of the atmospheric carbon content. Default 31, as for the
            temperature target, which it does not affect. See `winlen_anth`
            of OmegaAragTarget. # UHE
        reb_tolerance (float, optional): Allowed deviation of the curve
            integral from the remaining budget, in Pg C. The selected curve
            tends to sit at the upper edge of this window. Default 5 Pg C,
            the value of the original AERA, which was calibrated for
            emission budgets of several hundred Pg C. # UHE
        overshoot_tolerance (float, optional): Allowed overshoot integral
            of the curve, in Pg C. Default 10 Pg C, the value of the
            original AERA. # UHE
        costum_anth_temperature_func, costum_anth_omega_arag_func: Old,
            misspelt names of the custom_* arguments.

    Returns:
        s_ff_emission (pd.Series): Annual globally integrated fossil fuel
            CO2 emission time series (in Pg C / yr), from the year after
            the stocktake until 6 years after the target year. For the
            omega_arag target only the first `sink_n_years` values are
            emissions; see OmegaAragTarget.
    """
    custom_anth_temperature_func = _resolve_custom_func(
        custom_anth_temperature_func, costum_anth_temperature_func,
        'anth_temperature_func')
    custom_anth_omega_arag_func = _resolve_custom_func(
        custom_anth_omega_arag_func, costum_anth_omega_arag_func,
        'anth_omega_arag_func')

    temperature_args = {
        'temperature_target_rel': temperature_target_rel,
        'temperature_target_type': temperature_target_type,
        'custom_anth_temperature_func': custom_anth_temperature_func}
    omega_arag_args = {
        'omega_arag_target_abs': omega_arag_target_abs,
        'custom_anth_omega_arag_func': custom_anth_omega_arag_func,
        'land_sink': land_sink, 'ocean_sink': ocean_sink,
        'sink_n_years': sink_n_years, 'd_mode': d_mode,
        'winlen_anth': omega_arag_winlen_anth}
    temperature_given = [k for k, v in temperature_args.items() if v is not None]
    omega_arag_given = [k for k, v in omega_arag_args.items() if v is not None]

    if temperature_given and omega_arag_given:
        raise ValueError(
            'Arguments of both targets were given. Temperature target: '
            f'{temperature_given}; omega_arag target: {omega_arag_given}.')
    if temperature_target_rel is not None:
        if temperature_target_type is None:
            raise ValueError('temperature_target_type must be given with '
                             'temperature_target_rel.')
        target = TemperatureTarget(
            temperature_target_rel=temperature_target_rel,
            temperature_target_type=temperature_target_type,
            custom_anth_temperature_func=custom_anth_temperature_func)
    elif omega_arag_target_abs is not None:
        target = OmegaAragTarget(
            **{k: v for k, v in omega_arag_args.items() if v is not None})
    else:
        raise ValueError('No target given: pass temperature_target_rel and '
                         'temperature_target_type, or omega_arag_target_abs.')

    return run_stocktake(
        target, year_x=year_x, model_start_year=model_start_year, df=df,
        meta_file=meta_file, reb_tolerance=reb_tolerance,
        overshoot_tolerance=overshoot_tolerance)


class MostStringentEmissions(NamedTuple):
    """Result of get_adaptive_emissions_most_stringent."""
    # Fossil fuel CO2 emissions of the selected target (Pg C / yr)
    s_ff_emission: pd.Series
    # 'temperature' or 'omega_arag'
    selected_target: str
    # Fossil fuel CO2 emissions of both targets (Pg C / yr), by target name
    s_ff_emission_by_target: dict[str, pd.Series]


def get_adaptive_emissions_most_stringent(
        *, year_x: int, model_start_year: int, df: pd.DataFrame,
        temperature_meta_file: str | Path, omega_arag_meta_file: str | Path,
        combined_meta_file: str | Path,
        # Temperature target
        temperature_target_rel: float, temperature_target_type: int,
        custom_anth_temperature_func: Callable | None = None,
        # Aragonite saturation state target
        omega_arag_target_abs: float,
        custom_anth_omega_arag_func: Callable | None = None,
        land_sink: float | None = None, ocean_sink: float | None = None,
        sink_n_years: int | None = None, d_mode: str | None = None,
        omega_arag_winlen_anth: int | None = None,
        # Selection
        selected_target: str | None = None,
        # Emission curve
        reb_tolerance: float = emission_curve.DEFAULT_REB_TOLERANCE,
        overshoot_tolerance: float = emission_curve.DEFAULT_OVERSHOOT_TOLERANCE,
        ) -> MostStringentEmissions:
    """
    Calculate near-future CO2 emissions for the temperature and the
    aragonite saturation state target, and select the most stringent one.

    Both stocktakes are run as with get_adaptive_emissions, each continuing
    the emission curve from its own meta file. The most stringent target is
    the one with the smaller cumulative fossil fuel emissions until five
    years after the stocktake (ff_emission_budget_5yrs, rounded to three
    decimals as stored in the meta files). As the history is the same for
    both targets, this compares the emissions of the next five years. If
    both are equal, the temperature target is selected. This is the
    selection of determine_most_stringent_target_based_on_ffeb5yrs_uenv.sh.

    The selected target is stored with both meta files in
    `combined_meta_file` (see io.store_combined_metadata).

    Args:
        year_x, model_start_year, temperature_target_rel,
            temperature_target_type, custom_anth_temperature_func,
            omega_arag_target_abs, custom_anth_omega_arag_func, land_sink,
            ocean_sink, sink_n_years, d_mode, omega_arag_winlen_anth,
            reb_tolerance, overshoot_tolerance: See get_adaptive_emissions.
        df (pd.DataFrame): See get_adaptive_emissions, with the columns of
            both targets (temperature, omega_arag and atmc_content).
        temperature_meta_file, omega_arag_meta_file (str or pathlib.Path):
            Meta file of each target, see `meta_file` in
            get_adaptive_emissions. Must be different files.
        combined_meta_file (str or pathlib.Path): Meta file with the
            selected target of each stocktake.
        selected_target (str, optional): 'temperature' or 'omega_arag' to
            use the emissions of this target instead of the most stringent
            one. Both stocktakes are still run and stored.

    Returns:
        MostStringentEmissions: The emissions of the selected target (see
            get_adaptive_emissions for the years they cover), the name of
            the selected target, and the emissions of both targets.
    """
    if selected_target not in (None, 'temperature', 'omega_arag'):
        raise ValueError("selected_target must be 'temperature', 'omega_arag' "
                         f'or None, got {selected_target!r}.')
    if Path(temperature_meta_file).resolve() == Path(omega_arag_meta_file).resolve():
        raise ValueError('The two targets need different meta files.')

    omega_arag_args = {
        'land_sink': land_sink, 'ocean_sink': ocean_sink,
        'sink_n_years': sink_n_years, 'd_mode': d_mode,
        'winlen_anth': omega_arag_winlen_anth}
    targets_and_meta_files = [
        (TemperatureTarget(
            temperature_target_rel=temperature_target_rel,
            temperature_target_type=temperature_target_type,
            custom_anth_temperature_func=custom_anth_temperature_func),
         temperature_meta_file),
        (OmegaAragTarget(
            omega_arag_target_abs=omega_arag_target_abs,
            custom_anth_omega_arag_func=custom_anth_omega_arag_func,
            **{k: v for k, v in omega_arag_args.items() if v is not None}),
         omega_arag_meta_file),
    ]

    s_ff_emission_by_target = {}
    ff_emission_budget_5yrs_by_target = {}
    for target, meta_file in targets_and_meta_files:
        # Each target gets its own copy of the input, as in separate runs
        s_ff_emission, year1, year2 = _run_stocktake(
            target, year_x, model_start_year, df.copy(), meta_file,
            reb_tolerance, overshoot_tolerance)
        s_ff_emission_by_target[target.name] = s_ff_emission.loc[year1:year2]
        # Rounded as stored in the meta file
        ff_emission_budget_5yrs_by_target[target.name] = float(
            '%.3f' % io.calculate_ff_emission_budget_5yrs(s_ff_emission, year_x))

    print('--------------------------------')
    for target_name, budget in ff_emission_budget_5yrs_by_target.items():
        print(f'ff_emission_budget_5yrs for {target_name} in year stocktake '
              f'{year_x} [Pg C]: {budget:.3f}')
    if selected_target is not None:
        print(f'The target was manually selected as: {selected_target}')
    else:
        temperature_budget = ff_emission_budget_5yrs_by_target['temperature']
        omega_arag_budget = ff_emission_budget_5yrs_by_target['omega_arag']
        if np.isnan(temperature_budget) or np.isnan(omega_arag_budget):
            raise ValueError('Impossible to determine the most stringent '
                             'target: ff_emission_budget_5yrs is NaN.')
        # Equal budgets: temperature, as in the bash script
        selected_target = ('omega_arag' if omega_arag_budget < temperature_budget
                           else 'temperature')
        print(f'The smallest ff_emission_budget_5yrs corresponds to the '
              f'{selected_target} target.')

    io.store_combined_metadata(
        combined_meta_file,
        meta_files={'temperature': temperature_meta_file,
                    'omega_arag': omega_arag_meta_file},
        year_x=year_x, selected_target=selected_target)

    return MostStringentEmissions(
        s_ff_emission=s_ff_emission_by_target[selected_target],
        selected_target=selected_target,
        s_ff_emission_by_target=s_ff_emission_by_target)
