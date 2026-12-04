"""
Core functions of the AERA algorithm.

Contains the following functions:

- runmean : Calculate a running mean of any timeseries using a window
    length (winlen).
- extrapolated_runmean : Extrapolate a running mean at the beginning and end of the
    time series.
- extrapolated_runmean_anth_omega_arag : Calculate the extrapolated running
    mean of the observed/simulated aragonite saturation state. Calls the functions
    extrapolated_runmean and runmean.
- calculate_relative_target_aragonite : Calculate the relative target
    for aragonite saturation state [-].
- _calculate_previous_emission_slope : Calculate the slope at year X by using the emission
    curve from the previous stocktake.
- calculate_remaining_atmc_budget : Calculate the remaining atmospheric
    carbon budget. This is the amount of carbon that may still accumulate
    in the atmosphere before the acidification target is reached.
- get_adaptive_emissions : MAIN FUNCTION. Calculate "optimal"
    near-future CO2 emissions.
"""

from pathlib import Path
from typing import Callable

import numpy as np
import numpy.typing as npt
import pandas as pd
import xarray as xr

from aera import emission_curve, io, utils


# Window length over which the recent trend of the atmospheric carbon growth
# rate is fitted. The long (31 year) window used for the anthropogenic signal
# cannot be used there, see get_adaptive_emissions. Half of that window is
# used instead: the growth rate is noisy enough (it ranges from 2.5 to 8.7
# Pg C / yr over the last decade alone) that a shorter window makes the
# emission curve chase interannual variability.
WINLEN_GROWTH = 15 # UHE

# Window length of the trailing mean used to estimate the atmospheric carbon
# growth rate at the stocktake, i.e. the starting point of the future
# pathway. See the d_mode argument of get_adaptive_emissions.
WINLEN_D = 5 # UHE


def runmean(array: npt.NDArray, winlen: int) -> npt.NDArray:
    """
    Calculates a running mean of any timeseries using a window
    length (winlen).

    Args:
        array: timeseries over which the running mean is calculated
        winlen: window length of running mean.

    Returns:
        Running mean of any timeseries given a window length.
    """

    return np.convolve(array, np.ones((winlen)) / winlen, mode='same')


def extrapolated_runmean(array: npt.NDArray, winlen: int) -> npt.NDArray:
    """
    Extrapolates a running mean at the beginning and end of the
    time series. At the beginning, the window size is simply reduced.
    At the end, which is critical for the t_anth estimation at the
    stocktake, the running mean is linearly extrapolated. This is
    done by calculating the slope over the last 31 (generally winlen)
    years and adding a linear spline with this slope to the last
    valid running mean value 17 (generally int(winlen / 2) +1) years
    before stocktake to obtain the estimates for the last 15
    (generally int(winlen / 2)) years before stocktake.

    Args:
        array: timeseries over which the running mean is calculated
        winlen: window length of running mean

    Returns:
        Extrapolated running mean to handle the beginning and the end
        of the timeseries of interest
    """
    array_runmean = runmean(array, winlen)

    # Reduce window size down to int(winlen / 2) + 1
    # for the first int(winlen / 2) elements.
    array_runmean[:int(winlen / 2)] = np.array([
        np.mean(array[:int(winlen / 2) + i + 1])
        for i in range(int(winlen / 2))
    ])

    # Replace the last int(winlen / 2) elements by a linear extrapolation.
    array_runmean[-int(winlen / 2):] =\
        array_runmean[-int(winlen / 2) - 1]\
        + np.polyfit(np.arange(winlen), array[-winlen:], deg=1)[0]\
        * np.arange(1, int(winlen / 2) + 1)

    return array_runmean


def extrapolated_runmean_anth_omega_arag(year_x: int, model_start_year: int, s_omega_arag: pd.Series,
                                   winlen: int) -> npt.NDArray: # ML
    """
    Calculate an extrapolated running mean of the simulated aragonite
    saturation state.

    Args:
        year_x (int): Year of the stocktake
        model_start_year (int): Year in which the historical
            simulation (pre-cursor for the adaptive scenario
            simulation) was started.
        s_omega_arag: Simulated aragonite saturation state timeseries
        winlen: window length of running mean for saturation state fit

    Returns:
        Extrapolated running mean of the simulated aragonite saturation state.
    """
    arag = np.array(s_omega_arag.loc[model_start_year:year_x])

    return extrapolated_runmean(arag, winlen)

# Only needed for aragonite, because for temperature it is given as input
def calculate_relative_target_omega_aragonite(  # ML
    omega_arag_target_abs: float, s_omega_arag: pd.Series, model_start_year: int) -> float:
    """
    Calculate the relative target for aragonite saturation state.
    Relative target aragonite, computed based on the method used for
    computing the absolute temperature target for target type 2, see
    calculate_absolute_target_temperature().
    We expect a negative relative aragonite target, because aragonite
    saturation state is decreasing.

    Args:
        omega_arag_target_abs (float): Absolute aragonite saturation state target
            (e.g. 2.75 or 1.0 []).
        s_omega_arag: Simulated aragonite saturation state timeseries.
        model_start_year (int): Year in which the historical simulation
        (pre-cursor for the adaptive scenario simulation) was started.

    Returns:
        omega_arag_target_rel (float): relative aragonite saturation state target.
    """
    omega_arag_target_rel = omega_arag_target_abs - np.nanmean(s_omega_arag.loc[model_start_year:1900].values)

    return omega_arag_target_rel

def _calculate_previous_emission_slope(year_x: int, meta_file: str | Path) -> float | None: # ML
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
            should be transfered from one run of the AERA al
            gorithm
            to the next.

    Returns:
        Emission slope at year X.
    """
    meta_file = Path(meta_file)
    if not meta_file.exists():
        return None
    ds = xr.open_dataset(meta_file)

    # check if year_stocktake = year_x - 5 exists in the dataset
    if year_x - 5 not in ds.year_stocktake.values:
        print(f" year_stocktake = {year_x - 5} not found in the dataset. Cannot calculate previous emission slope.")
        return None
    try:
        a = ds.ec_a_oa.sel(year_stocktake=year_x-5)
        b = ds.ec_b_oa.sel(year_stocktake=year_x-5)
        c = ds.ec_c_oa.sel(year_stocktake=year_x-5)
    # In case it tries to access a dictionary key that does not exist.
    # We expect it to occur only in 2025 when no previous stocktake exist.
    except KeyError:
        print(f"Emission curve parameters not found for year_stocktake = {year_x - 5}. Cannot calculate previous emission slope.")
        return None
    t = 5
    print(f'DEBUG 10.07.2026, AERA offline, a = {a.values}')
    print(f'DEBUG 10.07.2026, AERA offline, b = {b.values}')
    print(f'DEBUG 10.07.2026, AERA offline, c = {c.values}') 

    return 3 * a * t**2 + 2 * b * t + c


def calculate_remaining_atmc_budget( # UHE
        omega_arag_anth: pd.Series, atmc_anth: pd.Series, omega_arag_target_abs: float,
        year_x: int, model_start_year: int, omega_arag_abs_ts: pd.Series,
        atmc_abs_ts: pd.Series) -> tuple[float, float]:

    """
    Calculate the remaining atmospheric carbon budget.

    This replaces the TCRE-based remaining emission budget. Warming is
    roughly linear in *cumulative emissions*, which is what makes the TCRE
    work for a temperature target. The surface aragonite saturation state
    is instead set by the surface ocean DIC, which tracks the *atmospheric
    carbon content*: what matters for Omega is how much CO2 remains in the
    atmosphere, not how much was emitted. The cumulative past emissions of
    the TCRE are therefore replaced by the increase in atmospheric carbon
    since the reference period, and the resulting budget is an amount of
    additional atmospheric carbon rather than an amount of emissions.

    Args:
        omega_arag_anth (array-like): Time series of anthropogenic aragonite
        saturation state (without any natural variablity).
        atmc_anth (array-like): Time series of the anthropogenic
            atmospheric carbon content (without any natural variability).
        omega_arag_target_abs (float): Absolute target aragonite saturation state.
        year_x (int): Current year in which the emissions for the next
            five years should be calculated.
        model_start_year (int): Year in which the historical simulation
            (pre-cursor for the adaptive scenario simulation) was started.
        omega_arag_abs_ts (array-like): Time series of measured/simulated
            aragonite saturation state (including natural variablity).
        atmc_abs_ts (array-like): Time series of the measured/simulated
            atmospheric carbon content (including natural variability).

    Returns:
        reb_atmc (float): Remaining atmospheric carbon budget until the
            acidification target is reached in Pg C, i.e. how much more
            carbon may still accumulate in the atmosphere.
        sensitivity (float): Sensitivity of the aragonite saturation state
            to atmospheric carbon in Pg C per unit of Omega. Negative,
            because Omega decreases as atmospheric carbon increases.
    """

    # Substract the reference period aragonite (1850-1900)
    domega_arag_ref_yearx = (
        omega_arag_anth.loc[year_x]) - omega_arag_abs_ts.loc[model_start_year:1900].mean()
    # Substract the reference period atmospheric carbon content (1850-1900)
    datmc_ref_yearx = (
        atmc_anth.loc[year_x]) - atmc_abs_ts.loc[model_start_year:1900].mean()
    print('Relative anthropogenic acidification in Year X: ', domega_arag_ref_yearx)
    print('Anthropogenic atmospheric carbon in Year X: ', datmc_ref_yearx)
    # Sensitivity of Omega to atmospheric carbon (the analogue of the TCRE,
    # with the cumulative emissions replaced by the atmospheric carbon)
    sensitivity = datmc_ref_yearx / domega_arag_ref_yearx
    # Multiply the sensitivity with the remaining allowable acidification
    reb_atmc = (omega_arag_target_abs - omega_arag_anth.loc[year_x]) * sensitivity
    print('Sensitivity [Pg C per Omega]: ', sensitivity)
    print('Remaining atmospheric carbon budget [Pg C]: ', reb_atmc)
    print('Atmospheric carbon content at which the target is reached '
          '[Pg C]: ', atmc_anth.loc[year_x] + reb_atmc)

    return reb_atmc, sensitivity

def get_adaptive_emissions( # ML
        omega_arag_target_abs: float, year_x: int,
        model_start_year: int, df: pd.DataFrame, meta_file, combined_meta_file,
        costum_anth_omega_arag_func: Callable[[int, int, pd.Series], pd.Series] | None = None,
        land_sink: float = 0.0, ocean_sink: float = 0.0,
        sink_n_years: int = 6, d_mode: str = 'budget',
        reb_tolerance: float = emission_curve.DEFAULT_REB_TOLERANCE,
        overshoot_tolerance: float = emission_curve.DEFAULT_OVERSHOOT_TOLERANCE,
        ) -> pd.Series:
    """
    Calculate "optimal" near-future CO2 emissions.

    A full time series with CO2 emissions is returned, but only the next
    five years are used in an AERA simulation. However, some
    models calculate monthly emission data for the second half of the year
    using already the annual emissions from the following year. Such models
    therefore need at least one year more than these five years.

    The algorithm works in three steps:

    1. The remaining *atmospheric* carbon budget until the acidification
       target is reached is estimated from the sensitivity of the aragonite
       saturation state to atmospheric carbon (see
       calculate_remaining_atmc_budget).
    2. A smooth cubic is fitted to the *atmospheric carbon growth rate*
       (in Pg C / yr) such that it integrates to that budget and reaches
       zero at the target year. A growth rate of zero means the atmospheric
       carbon content is stable, which is what stabilises Omega.
    3. The growth rate is converted back into CO2 emissions by adding the
       land and ocean carbon sinks, which are diagnosed from the model over
       the years preceding the stocktake.

    Because the sinks are only representative for about as long as they
    were averaged over, they are added over `sink_n_years` years only. The
    returned series extends much further (the full length of the fitted
    curve) but everything beyond `sink_n_years` is diagnostic: it is the
    atmospheric growth pathway without any sink, not an emission
    projection, and the series steps down by the total sink at that point.

    Args:
        omega_arag_target_abs (float): TeAragonite saturation state target (e.g. 2.75 []).
        year_x (int): Current year in which the emissions for the next
            five years should be calculated.
        model_start_year (int): Year in which the historical
            simulation (pre-cursor for the adaptive scenario simulation) was started.
        df (pd.DataFrame): Pandas dataframe with years (int) as index
            and the following columns (see utils.get_base_df which
            provides a skeleton of this dataframe):
            - omega_arag:  Global or regional annual mean aragonite saturation state
              time series for the period ().
            - ff_emission: Global annual mean fossil fuel CO2
              emission time series (in Pg C / yr).
            - lu_emission: Global annual mean land use change
              CO2 emission time series (in Pg C / yr).
            - non_co2_emission: Global annual mean non-CO2 emission (in
              CO2-eq Pg C / yr)
            - atmc_content: Global atmospheric carbon content diagnosed
              from the model (in Pg C), from the model start year until
              the year of the stocktake. # UHE
        meta_file (str or pathlib.Path): File for temporary data which
            should be transfered from one run of the AERA algorithm
            to the next. Note that the stored emission curve parameters
            (ec_a, ec_b, ec_c, ec_d) now describe the atmospheric carbon
            growth rate rather than the emissions. A meta file written by
            an older, emission-based version of the AERA must not be
            reused, as it would silently feed a meaningless previous slope
            into this stocktake. # UHE
        costum_anth_omega_arag_func (Callable, optional): Custom function to calculate
            the anthropogenic aragonite saturation state. If None, the default
            extrapolated running mean is used. The function should have the signature:
            costum_anth_omega_arag_func(year_x: int, model_start_year: int, s_omega_arag: pd.Series) -> pd.Series
        land_sink (float, optional): Land carbon sink in Pg C / yr,
            averaged over the years preceding the stocktake (see
            aera.carbon_sinks.calculate_total_sink). Default is 0. # UHE
        ocean_sink (float, optional): Ocean carbon sink in Pg C / yr,
            averaged over the years preceding the stocktake. Default is
            0. # UHE
        sink_n_years (int, optional): Number of years after the stocktake
            over which the sinks are added to the atmospheric carbon
            growth rate. Should cover the years between two stocktakes
            plus the one extra year some models need to build their
            monthly emission file. Default is 6. # UHE
        d_mode (str, optional): How the atmospheric carbon growth rate at
            the stocktake, i.e. the point the future pathway starts from,
            is estimated. # UHE

            - 'budget' (default): from the carbon budget of the stocktake
              year, (ff + lu)(year_x) minus the sinks. The emissions
              handed back to the model are the curve plus the sinks, so
              this makes the pathway continuous across the stocktake and
              the sinks cancel out of that continuity condition. It also
              sets the budget closure residual to zero by construction.
            - 'short': from a trailing WINLEN_D year mean of the observed
              growth rate. Use this if the prescribed emissions and the
              simulated atmospheric carbon are not expected to close the
              budget, at the cost of a step at every stocktake.
            - 'long': from the same 31 year filter used for the
              sensitivity. This is the original behaviour and it makes
              the emission pathway oscillate once the remaining budget
              gets small, because d then lags the state of the model by
              about 15 years. Kept for reproducing earlier runs only.
        reb_tolerance (float, optional): Allowed deviation of the curve
            integral from the remaining atmospheric carbon budget, in Pg C.
            The selected curve tends to sit at the upper edge of this
            window, so the pathway plans for about this much more carbon
            than the budget. Default 5 Pg C, the value of the original
            AERA, which was calibrated for emission budgets of several
            hundred Pg C. # UHE
        overshoot_tolerance (float, optional): Allowed overshoot integral
            of the curve, in Pg C. Default 10 Pg C, the value of the
            original AERA. # UHE

    Returns:
        s_ff_emission (pd.Series): Annual globally integrated fossil fuel
            CO2 emission time series (in Pg C / yr). Only the first
            `sink_n_years` values are emissions; see the note above.
    """

    print('--------------------------------')
    print('Executing AERA on branch aera_combined_for_acidification_only')
    print('Corresponding source code location: /users/mleyvraz/aera_combined_for_acidification_only_gcp2025/aera/aera')
    print('--------------------------------')
    
    # Some CMIP5 models start later than 1850. The earliest start year
    # is 1850 because no observed temperature record exists before.
    # Simulated parameters before 1850 are not used
    model_start_year = max(
        1850, model_start_year)
    utils.validate_df(df, year_x, model_start_year)

    # We discard non-co2, because in the case of aragonite saturation
    # state, we want only ff + LUC. Non-CO2 do not impact ocean
    # acidification.
    co2_emission_cols = ['ff_emission', 'lu_emission'] # ML
    s_total_co2_emission = df[co2_emission_cols].sum(skipna=True, axis=1)

    total_sink = land_sink + ocean_sink

    # Define window length for extrapolated running mean
    winlen = 31

    # Calculate relative aragonite target
    omega_arag_target_rel = calculate_relative_target_omega_aragonite(omega_arag_target_abs, df['omega_arag'],
                                                          model_start_year)

    # Initialise the variable for anthropogenic aragonite time series until the stocktake time
    s_omega_arag_anth = df['omega_arag'].loc[model_start_year:year_x].copy()

    # Extract anthropogenic aragonite time series
    # Second option does not exist for aragonite
    if costum_anth_omega_arag_func is None:
        s_omega_arag_anth.loc[:] = extrapolated_runmean_anth_omega_arag(
            year_x,model_start_year, df['omega_arag'], winlen)
    else:
        s_omega_arag_anth.loc[:] = costum_anth_omega_arag_func(
            year_x, model_start_year, df['omega_arag'],
        )

    # Extract again the aragonite saturation state time series until
    # the time of the stocktake, simulated/measured anthropogenic aragonite
    # saturation state will be needed later
    s_omega_arag_abs = df['omega_arag'].loc[model_start_year:year_x].copy()

    # Extract the anthropogenic atmospheric carbon content with the very
    # same filter that was applied to the aragonite saturation state, so
    # that both sides of the sensitivity ratio are filtered consistently
    s_atmc_abs = df['atmc_content'].loc[model_start_year:year_x].copy()
    s_atmc_anth = s_atmc_abs.copy()
    s_atmc_anth.loc[:] = extrapolated_runmean(
        np.array(s_atmc_abs), winlen) # UHE

    # Calculate the remaining atmospheric carbon budget
    reb, atmc_sensitivity = calculate_remaining_atmc_budget(
        s_omega_arag_anth, s_atmc_anth, omega_arag_target_abs, year_x,
        model_start_year, s_omega_arag_abs, s_atmc_abs) # UHE

    # The curve is fitted on the atmospheric carbon growth rate, not on the
    # emissions: its integral is the remaining atmospheric carbon budget and
    # it reaches zero when the atmospheric carbon content stabilises. The
    # series spans the whole dataframe index so that the future years of the
    # curve can be written into it below. # UHE
    #
    # The value of this series in year_x becomes d, the point the future
    # pathway starts from, so it must reflect where the system actually is
    # now. The 31 year filter used for the sensitivity must NOT be used
    # here: extrapolated_runmean ends in a straight line whose slope is the
    # average growth over the last 31 years, so d would keep describing a
    # state the model left long ago. Because reb reacts to the stocktake
    # immediately while such a d does not, the algorithm cuts emissions,
    # does not see the resulting drop in growth, and restores them at the
    # next stocktake, which makes the emission pathway oscillate. # UHE
    s_growth_raw = df['atmc_content'].loc[model_start_year:year_x].diff()
    s_atmc_growth = pd.Series(np.nan, index=df.index, name='atmc_growth')
    if d_mode == 'long':
        s_atmc_growth.loc[model_start_year:year_x] = s_atmc_anth.diff()
    elif d_mode in ('short', 'budget'):
        s_atmc_growth.loc[model_start_year:year_x] = (
            s_growth_raw.rolling(WINLEN_D, min_periods=1).mean())
    else:
        raise ValueError(
            f"d_mode must be 'budget', 'short' or 'long', got {d_mode!r}")
    if d_mode == 'budget':
        # Anchor the pathway on the carbon budget of the stocktake year
        # rather than on the observed growth. Because the emissions handed
        # back to the model are the curve plus the sink, this makes
        # E(year_x) = d + total_sink = the emissions the model is already
        # running, so the pathway is continuous across the stocktake and
        # the sink cancels out of that continuity condition entirely. # UHE
        s_atmc_growth.loc[year_x] = (
            s_total_co2_emission.loc[year_x] - total_sink)

    # Read in slope at Year_X as estimated at previous stocktake
    previous_slope = _calculate_previous_emission_slope(year_x, meta_file) # ML 24.11.2026, we want to access the parameters from the previous emission curve generated for the acidification target
    print(f'DEBUG 28.07.2026, AERA offline, previous_slope (before "if") = {previous_slope}')
    if previous_slope: # Only executed when not none
        previous_slope = float(previous_slope)

    # Calculate the slope of the atmospheric growth curve at year X-1.
    # This cannot be taken from s_atmc_growth: extrapolated_runmean replaces
    # the last int(winlen/2) values by a linear extrapolation, so the growth
    # rate is constant there and the slope would be exactly zero at every
    # stocktake. The cost function's (c - slope_tm1)**2 term would then
    # become c**2 and penalise any decline of the growth rate.
    # It cannot be a difference of two short running means of the raw growth
    # rate either: that is dominated by interannual variability and makes the
    # emission curve chase noise. We therefore use the trend of the raw
    # growth rate over the last WINLEN_GROWTH years, estimated the same way
    # extrapolated_runmean estimates its tail. # UHE
    s_growth_trend_window = df['atmc_content'].loc[
        year_x-WINLEN_GROWTH:year_x].diff().dropna()
    slope_tm1 = float(np.polyfit(
        np.arange(len(s_growth_trend_window)),
        s_growth_trend_window.values, deg=1)[0])

    # Calculate the future atmospheric carbon growth curve.
    # The polynom length rules inside get_cheapest_curve were calibrated on
    # total emissions, so we hand them the emission equivalent of the growth
    # rate at year X instead of the growth rate itself. # UHE
    ec = emission_curve.EmissionCurve.get_cheapest_curve(
        s_atmc_growth, year_x, reb, slope_tm1, previous_slope,
        d_heuristic=float(s_atmc_growth.loc[year_x]) + total_sink,
        reb_tolerance=reb_tolerance,
        overshoot_tolerance=overshoot_tolerance) # UHE
    # Express the budget mismatch in units of the target, so that it can be
    # compared with the remaining distance to the target. # UHE
    if atmc_sensitivity:
        print('Curve integral - REB in units of Omega_arag: '
              f'{ec.reb_diff / abs(atmc_sensitivity):+.4f} (tolerance '
              f'±{reb_tolerance / abs(atmc_sensitivity):.4f}; remaining '
              f'distance to the target: {reb / abs(atmc_sensitivity):.4f})')

    # Add 5 (arbitrary number) years to extend the emission curve further in
    # case of extrapolation problems if models need emissions from the year
    # ahead to calculate monthly emissions in the 2nd half of the year
    additional_years = 5
    t = np.arange(1, ec.target_year_rel + additional_years + 2)
    # Year following the current stocktake
    year1 = int(year_x + 1)
    # 5 year after the target has been reached
    year2 = int(year1 + ec.target_year_rel) + additional_years
    s_atmc_growth.loc[year1:year2] = ec.get_values(t=t)
    print('Atmospheric carbon growth [Pg C / yr] over next years:')
    print(s_atmc_growth.loc[year1:year2-5])

    # Convert the atmospheric carbon growth rate back into CO2 emissions by
    # adding the carbon that the land and the ocean take up. The sinks were
    # averaged over the years before the stocktake and are only meaningful
    # for a comparable period, so they are applied over the years until the
    # next stocktake and not over the whole curve. # UHE
    s_ec_emission = s_atmc_growth.copy()
    # Keep the emissions that were actually used over the historical period,
    # so that the join at the stocktake stays meaningful in the metadata.
    s_ec_emission.loc[:year_x] = s_total_co2_emission.loc[:year_x]
    s_ec_emission.loc[year1:year1+sink_n_years-1] += total_sink

    # How well the carbon budget of the model closes. There are two
    # independent ways to say how fast the atmospheric carbon content is
    # growing: differentiate the atmospheric carbon content itself, or take
    # the emissions and subtract what the land and the ocean absorbed.
    # Conservation of carbon says they must agree, so their difference is a
    # check on the inputs rather than on the algorithm. All three terms are
    # averaged over the same WINLEN_D years the sinks were averaged over,
    # so that a trend in the emissions cannot show up as a false imbalance.
    # This is deliberately independent of d_mode, so that it stays a
    # diagnostic of the model rather than of the choice made above. A large
    # value means the diagnosed sinks do not account for the carbon that
    # did not remain in the atmosphere, and the sink calculation, the
    # emissions and the atmospheric carbon time series should all be
    # checked before the resulting pathway is trusted. # UHE
    observed_growth = float(
        s_growth_raw.loc[year_x-WINLEN_D+1:year_x].mean())
    mean_emission = float(
        s_total_co2_emission.loc[year_x-WINLEN_D+1:year_x].mean())
    budget_closure_residual = observed_growth - (mean_emission - total_sink)
    print(f'Land sink: {land_sink} Pg C / yr, '
          f'ocean sink: {ocean_sink} Pg C / yr, '
          f'applied over {sink_n_years} years')
    print(f'Observed atmospheric growth, mean over the last {WINLEN_D} '
          f'years [Pg C / yr]: {observed_growth}')
    print(f'Same growth implied by the carbon budget [Pg C / yr]: '
          f'{mean_emission - total_sink}')
    print(f'Pathway starts from d = {float(s_atmc_growth.loc[year_x])} '
          f'Pg C / yr (d_mode={d_mode!r})')
    print(f'Budget closure residual in Year X [Pg C / yr]: '
          f'{budget_closure_residual}')
    # We discard non-CO2 for the reasons stated above
    print('CO2 emissions [Pg C] (fossil-fuel CO2 + land use) '
          'over next years:')
    print(s_ec_emission.loc[year1:year1+sink_n_years-1])

    # Calculate fossil fuel emissions as the difference between
    # estimated emissions of interest and prescribed land use emissions
    # We only need to subtract LUC emissions in the case of OA, non-CO2
    # emissions are not considered into 's_ec_emission'
    s_ff_emission = s_ec_emission - df['lu_emission'] # ML
    s_ff_emission.name = 'ff_emission'
    
    # ML 12.05.26 we want both targets to return the 3 emission time series
    #ghg_emission_cols = ['ff_emission', 'lu_emission', 'non_co2_emission']
    #s_total_ghg_emission = df[ghg_emission_cols].sum(skipna=True, axis=1)
    # ML 23.11.26 we want both targets to return the 3 emission time series
    s_total_ghg_emission = s_ec_emission + df['non_co2_emission']
    s_total_ghg_emission.name = 'total_ghg_emission'


    # Store data to metafile for debug and post-analysis
    io.store_metadata(
        meta_file=meta_file, year_x=year_x,
        s_ff_emission=s_ff_emission, s_total_co2_emission=s_ec_emission, s_total_ghg_emission=s_total_ghg_emission, emission_curve=ec,
        land_sink=land_sink, ocean_sink=ocean_sink, s_atmc_growth=s_atmc_growth, s_atmc_anth=s_atmc_anth, budget_closure_residual=budget_closure_residual,      
        atmc_sensitivity=atmc_sensitivity, atmc_threshold=float(s_atmc_anth.loc[year_x] + reb),
        s_omega_arag_anth=s_omega_arag_anth, omega_arag_target_abs=omega_arag_target_abs, omega_arag_target_rel=omega_arag_target_rel
        )


    return s_ff_emission.loc[year1:year2]
