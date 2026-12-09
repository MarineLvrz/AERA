"""
Targets of the AERA algorithm.

A target defines what the AERA stabilises and how the emissions are
derived from it. Every target provides the same three steps, which the
generic stocktake in `aera.core.run_stocktake` calls in turn:

1. `curve_inputs`: the remaining budget and the carbon flux timeseries
   that the emission curve continues.
2. `emissions_from_curve`: the fossil fuel, CO2 and CO2-fe emissions
   that follow from the extended carbon flux.
3. `metadata`: the target-specific values stored in the meta file.

Contains the following targets:

- TemperatureTarget : Global mean surface temperature. The remaining
    budget is a CO2-fe emission budget derived from the transient
    climate response to cumulative emissions (TCRE), and the curve is
    fitted on the total CO2-fe emissions (ff + lu + non-CO2).
- OmegaAragTarget : Aragonite saturation state. The remaining budget is
    an atmospheric carbon budget, and the curve is fitted on the
    atmospheric carbon growth rate, to which the land and ocean sinks
    are added to obtain emissions. # UHE
"""

import dataclasses
from typing import Callable

import numpy as np
import pandas as pd

from aera import constants

# Window length of the extrapolated running mean that separates the
# anthropogenic signal from natural variability.
WINLEN_ANTH = 31

# Window length over which the recent trend of the atmospheric carbon growth
# rate is fitted. The long (31 year) window used for the anthropogenic signal
# cannot be used there, see OmegaAragTarget.curve_inputs. Half of that window
# is used instead: the growth rate is noisy enough (it ranges from 2.5 to 8.7
# Pg C / yr over the last decade alone) that a shorter window makes the
# emission curve chase interannual variability.
WINLEN_GROWTH = 15 # UHE

# Window length of the trailing mean used to estimate the atmospheric carbon
# growth rate at the stocktake, i.e. the starting point of the future
# pathway. See the d_mode argument of OmegaAragTarget.
WINLEN_D = 5 # UHE


# ---------------------------------------------------------------------------
# Anthropogenic signal and remaining budget (shared by all targets)
# ---------------------------------------------------------------------------

def runmean(array: np.ndarray, winlen: int) -> np.ndarray:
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


def extrapolated_runmean(array: np.ndarray, winlen: int) -> np.ndarray:
    """
    Extrapolates a running mean at the beginning and end of the
    time series. At the beginning, the window size is simply reduced.
    At the end, which is critical for the estimation of the
    anthropogenic signal at the stocktake, the running mean is linearly
    extrapolated. This is done by calculating the slope over the last
    31 (generally winlen) years and adding a linear spline with this
    slope to the last valid running mean value 15 (generally
    int(winlen / 2)) years before stocktake to obtain the estimates
    for the last 15 (generally int(winlen / 2)) years, stocktake year
    included. # ML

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


def extrapolated_runmean_anth(year_x: int, model_start_year: int,
                              s_variable: pd.Series, winlen: int) -> np.ndarray:
    """
    Calculate an extrapolated running mean of a simulated variable
    (temperature, aragonite saturation state, atmospheric carbon content)
    from model_start_year until year_x.

    Args:
        year_x (int): Year of the stocktake
        model_start_year (int): Year in which the historical
            simulation (pre-cursor for the adaptive scenario
            simulation) was started.
        s_variable (pd.Series): Simulated timeseries of the variable.
        winlen (int): window length of the running mean.

    Returns:
        Extrapolated running mean of the simulated variable.
    """
    return extrapolated_runmean(
        np.array(s_variable.loc[model_start_year:year_x]), winlen)


# Names used by the two target branches before they were merged
extrapolated_runmean_anth_temp = extrapolated_runmean_anth
extrapolated_runmean_anth_omega_arag = extrapolated_runmean_anth


def calculate_remaining_budget(
        s_variable_anth: pd.Series, s_variable_abs: pd.Series,
        carbon_change_since_reference: float, variable_target_abs: float,
        year_x: int, model_start_year: int) -> tuple[float, float]:
    """
    Calculate the remaining carbon budget until the target is reached.

    The change of the target variable since the reference period
    (model_start_year to 1900) is assumed to be proportional to a change
    in carbon since the same reference period: the cumulative CO2-fe
    emissions for temperature (TCRE), the increase in atmospheric carbon
    for the aragonite saturation state. The ratio of the two is the
    sensitivity, and the remaining budget is the sensitivity times the
    remaining distance to the target.

    There is no negative budget as long as the target has not been crossed:
    temperature increases (sensitivity > 0) towards a higher target, and
    the aragonite saturation state decreases (sensitivity < 0) towards a
    lower target, so both factors have the same sign.

    Args:
        s_variable_anth (pd.Series): Anthropogenic component of the target
            variable (without natural variability), until year_x.
        s_variable_abs (pd.Series): Simulated target variable (including
            natural variability), until year_x.
        carbon_change_since_reference (float): Carbon change since the
            reference period, in Pg C.
        variable_target_abs (float): Absolute target value of the variable.
        year_x (int): Year of the stocktake.
        model_start_year (int): Year in which the historical simulation
            was started.

    Returns:
        remaining_budget (float): Remaining carbon budget until the target
            is reached, in Pg C.
        sensitivity (float): Carbon change per unit change of the target
            variable, in Pg C per unit of the variable.
    """
    # 1. Anthropogenic change of the variable since the reference period
    delta_variable_ref_yearx = (s_variable_anth.loc[year_x] -
                                s_variable_abs.loc[model_start_year:1900].mean())
    # 2. Sensitivity: carbon change per unit change of the variable (TCRE
    # for temperature)
    sensitivity = carbon_change_since_reference / delta_variable_ref_yearx
    # 3. Multiply the sensitivity with the remaining change of the variable
    remaining_budget = (variable_target_abs - s_variable_anth.loc[year_x]) * sensitivity
    return remaining_budget, sensitivity


def _resolve_custom_func(custom_func, costum_func, name):
    """Accept the old misspelt keyword `costum_*` as an alias."""
    if costum_func is not None:
        if custom_func is not None:
            raise ValueError(f'Pass either custom_{name} or costum_{name}, not both.')
        return costum_func
    return custom_func


# ---------------------------------------------------------------------------
# Containers exchanged between the targets and the generic stocktake
# ---------------------------------------------------------------------------

@dataclasses.dataclass
class CurveInputs:
    """
    What a target hands to the emission curve search.

    Attributes:
        reb (float): Remaining budget until the target is reached, in Pg C.
        sensitivity (float): Carbon change per unit change of the target
            variable, in Pg C per unit of the variable.
        s_fitted_carbon_flux (pd.Series): Carbon flux timeseries the curve
            continues, in Pg C / yr, indexed by year over the whole
            dataframe. The stocktake writes the curve into it.
        slope_tm1 (float): Recent slope of s_fitted_carbon_flux at year_x,
            in Pg C / yr2.
        d_heuristic (float or None): Emission-equivalent of the flux at
            year_x for the curve length rules, None to use the flux itself.
        details (dict): Target-specific intermediate results, used again in
            `emissions_from_curve` and `metadata`.
    """
    reb: float
    sensitivity: float
    s_fitted_carbon_flux: pd.Series
    slope_tm1: float
    d_heuristic: float | None
    details: dict


@dataclasses.dataclass
class Emissions:
    """Emissions that follow from the extended carbon flux (Pg C / yr)."""
    s_ff_emission: pd.Series
    s_total_co2_emission: pd.Series
    s_total_ghg_emission: pd.Series
    details: dict = dataclasses.field(default_factory=dict)


@dataclasses.dataclass
class TargetMetadata:
    """Target-specific content of the meta file, see io.store_metadata."""
    scalars_target: dict[str, float]
    scalars_carbon_cycle: dict[str, float]
    timeseries_target: list[tuple[str, pd.Series]]


# ---------------------------------------------------------------------------
# Temperature target
# ---------------------------------------------------------------------------

def calculate_absolute_target_temperature(
        temperature_target_rel: float, model_start_year: int,
        s_temperature: pd.Series, winlen: int, temperature_target_type: int,
        custom_anth_temperature_func: Callable | None = None) -> float:
    """Calculate the absolute target temperature.

    Args:
        temperature_target_rel (float): Relative temperature target
            (e.g. 1.5 K).
        model_start_year (int): Year in which the historical
            simulation (pre-cursor for the adaptive scenario
            simulation) was started.
        s_temperature (pd.Series): Simulated temperature timeseries (K).
        winlen (int): window length of running mean for temperature fit
        temperature_target_type (int): Switch for different types of
            temperature targets.
            - 1: Temperature target estimated by observed remaining
                 warming from 2020 onwards
            - 2: Simulated warming anomaly with the reference period
                 model_start_year to 1900
        custom_anth_temperature_func (Callable, optional): See
            TemperatureTarget.

    Returns:
        temperature_target_abs (float): Absolute target temperature [K].
    """
    model_start_year = max(1850, model_start_year)

    if temperature_target_type == 1:
        # Calculate anthropogenic warming in 2020
        if custom_anth_temperature_func is None:
            temperature_anth_2020 = extrapolated_runmean_anth(
                2020, model_start_year, s_temperature, winlen)[-1]
        else:
            temperature_anth_2020 = custom_anth_temperature_func(
                2020, model_start_year, s_temperature,
            )[-1]

        # Absolute target temperature is based on observed
        # anthropogenic warming in 2020
        temperature_target_abs = (temperature_anth_2020 +
            (temperature_target_rel - constants.OBS_ANTH_WARMING_2020))
        print(f'Anthropogenic temperature 2020 [K]: {temperature_anth_2020}')
    elif temperature_target_type == 2:
        temperature_target_abs = np.nanmean(
            s_temperature.loc[model_start_year:1900].values) + temperature_target_rel
    else:
        raise ValueError('Invalid temperature target type chosen '
                         f'(options are: 1, 2), got {temperature_target_type!r}.')
    return temperature_target_abs


def calculate_remaining_emission_budget(
        variable_anth: pd.Series, total_emission: pd.Series,
        variable_target_abs: float, year_x: int, model_start_year: int,
        variable_abs_ts: pd.Series) -> float:
    """
    Calculate the remaining emission budget (REB) from the transient
    response to cumulative emissions (TCRE for temperature).

    Args:
        variable_anth (pd.Series): Anthropogenic component of the variable
            of interest, without natural variability.
        total_emission (pd.Series): Emission timeseries (Pg C / yr) whose
            cumulative sum since model_start_year drives the variable.
        variable_target_abs (float): Absolute target value of the variable.
        year_x (int): Year of the stocktake.
        model_start_year (int): Year in which the historical simulation
            was started.
        variable_abs_ts (pd.Series): Simulated variable, including natural
            variability.

    Returns:
        remaining_emission_budget (float): Remaining emission budget until
            the target is reached, in Pg C.
    """
    cum_emissions = total_emission.loc[model_start_year:year_x-1].sum()
    remaining_emission_budget, _ = calculate_remaining_budget(
        variable_anth, variable_abs_ts, cum_emissions, variable_target_abs,
        year_x, model_start_year)
    return remaining_emission_budget


@dataclasses.dataclass
class TemperatureTarget:
    """
    Global mean surface temperature target.

    Args:
        temperature_target_rel (float): Temperature target relative to the
            reference period (e.g. 1.5 K).
        temperature_target_type (int): Switch for different types of
            temperature targets.
            - 1: Temperature target estimated by adding remaining
                 warming until the target is reached based on
                 observations in 2020 to simulated anthropogenic
                 warming in 2020. Thus, all models have the same
                 remaining warming after 2020 independent of their
                 warming over the historical period.
            - 2: Temperature target estimated based on simulated
                 warming anomaly with the reference period
                 model_start_year to 1900.
        custom_anth_temperature_func (Callable, optional): ONLY FOR
            ADVANCED USE CASES! User-defined function that calculates the
            anthropogenic temperature. It is given year_x, model_start_year
            and the simulated temperature timeseries, and must return the
            anthropogenic temperature for the years from model_start_year
            until the given year (in the calculation of the anthropogenic
            temperature of the year 2020, "2020" is given instead of
            year_x).
    """
    temperature_target_rel: float
    temperature_target_type: int
    custom_anth_temperature_func: Callable | None = None

    name = 'temperature'
    meta_suffix = 'temp'
    observed_columns = ('temperature',)
    variable_units = 'K'

    def curve_inputs(self, df: pd.DataFrame, year_x: int,
                     model_start_year: int) -> CurveInputs:
        # For a temperature target, we need to consider ff + luc + nonCO2
        # emissions, because all of them contribute to the anthropogenic
        # warming (for the TCRE relationship).
        ghg_emission_cols = ['ff_emission', 'lu_emission', 'non_co2_emission']
        s_total_ghg_emission = df[ghg_emission_cols].sum(skipna=True, axis=1)

        temperature_target_abs = calculate_absolute_target_temperature(
            self.temperature_target_rel, model_start_year, df['temperature'],
            WINLEN_ANTH, temperature_target_type=self.temperature_target_type,
            custom_anth_temperature_func=self.custom_anth_temperature_func)

        # Extract anthropogenic warming until the stocktake
        s_temperature_anth = df['temperature'].loc[model_start_year:year_x].copy()
        if self.custom_anth_temperature_func is None:
            s_temperature_anth.loc[:] = extrapolated_runmean_anth(
                year_x, model_start_year, df['temperature'], WINLEN_ANTH)
        else:
            s_temperature_anth.loc[:] = self.custom_anth_temperature_func(
                year_x, model_start_year, df['temperature'])

        # Simulated temperature including natural variability
        s_temperature_abs = df['temperature'].loc[model_start_year:year_x].copy()

        # Remaining CO2-fe emission budget from the TCRE
        cum_ghg_emission = s_total_ghg_emission.loc[model_start_year:year_x-1].sum()
        reb, tcre = calculate_remaining_budget(
            s_temperature_anth, s_temperature_abs, cum_ghg_emission,
            temperature_target_abs, year_x, model_start_year)
        print('Relative anthropogenic warming in year X [K]: ',
              s_temperature_anth.loc[year_x]
              - s_temperature_abs.loc[model_start_year:1900].mean())
        print('Cumulative past CO2-fe emissions [Pg C]: ', cum_ghg_emission)
        print('TCRE [Pg C per K]: ', tcre)
        print('Remaining CO2-fe emission budget [Pg C]: ', reb)

        # Slope of the CO2-fe emissions at year X: E(X) - E(X-1)
        slope_tm1 = float(s_total_ghg_emission.loc[year_x]
                          - s_total_ghg_emission.loc[year_x-1])

        return CurveInputs(
            reb=reb, sensitivity=tcre,
            s_fitted_carbon_flux=s_total_ghg_emission,
            slope_tm1=slope_tm1, d_heuristic=None,
            details={'s_temperature_anth': s_temperature_anth,
                     'temperature_target_abs': temperature_target_abs})

    def emissions_from_curve(self, df: pd.DataFrame, year_x: int,
                             curve_inputs: CurveInputs) -> Emissions:
        s_total_ghg_emission = curve_inputs.s_fitted_carbon_flux
        s_total_ghg_emission.name = 'total_ghg_emission'
        # CO2 emissions are the difference between the estimated total
        # emissions and the prescribed non-CO2 emissions
        s_total_co2_emission = s_total_ghg_emission - df['non_co2_emission']
        s_total_co2_emission.name = 'total_co2_emission'
        # Fossil fuel emissions are the difference between the estimated
        # total emissions and the prescribed land use and non-CO2 emissions
        s_ff_emission = (
            s_total_ghg_emission - df['lu_emission'] - df['non_co2_emission'])
        s_ff_emission.name = 'ff_emission'
        year1 = year_x + 1
        print('CO2-fe emissions [Pg C / yr] (fossil fuel CO2 + land use + '
              'non-CO2) over next years:')
        print(s_total_ghg_emission.loc[year1:year1+5])
        return Emissions(s_ff_emission, s_total_co2_emission, s_total_ghg_emission)

    def metadata(self, curve_inputs: CurveInputs, emissions: Emissions) -> TargetMetadata:
        s_temperature_anth = curve_inputs.details['s_temperature_anth']
        temperature_target_abs = curve_inputs.details['temperature_target_abs']
        s_temperature_anth_rel = (
            s_temperature_anth - temperature_target_abs + self.temperature_target_rel)
        return TargetMetadata(
            scalars_target={'temperature_target_abs': temperature_target_abs},
            scalars_carbon_cycle={},
            timeseries_target=[('temperature_anth', s_temperature_anth),
                               ('temperature_anth_rel', s_temperature_anth_rel)])


# ---------------------------------------------------------------------------
# Aragonite saturation state target
# ---------------------------------------------------------------------------

def calculate_relative_target_omega_aragonite( # ML
        omega_arag_target_abs: float, s_omega_arag: pd.Series,
        model_start_year: int) -> float:
    """
    Calculate the relative target for aragonite saturation state,
    computed like the absolute temperature target for target type 2.
    We expect a negative relative aragonite target, because the aragonite
    saturation state is decreasing.

    Args:
        omega_arag_target_abs (float): Absolute aragonite saturation state
            target (e.g. 2.75, dimensionless).
        s_omega_arag (pd.Series): Simulated aragonite saturation state.
        model_start_year (int): Year in which the historical simulation
            was started.

    Returns:
        omega_arag_target_rel (float): relative aragonite saturation state target.
    """
    return omega_arag_target_abs - np.nanmean(
        s_omega_arag.loc[model_start_year:1900].values)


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
        omega_arag_anth (pd.Series): Anthropogenic aragonite saturation
            state (without natural variability).
        atmc_anth (pd.Series): Anthropogenic atmospheric carbon content
            (without natural variability), in Pg C.
        omega_arag_target_abs (float): Absolute target aragonite saturation state.
        year_x (int): Year of the stocktake.
        model_start_year (int): Year in which the historical simulation
            was started.
        omega_arag_abs_ts (pd.Series): Simulated aragonite saturation state
            (including natural variability).
        atmc_abs_ts (pd.Series): Simulated atmospheric carbon content
            (including natural variability), in Pg C.

    Returns:
        reb_atmc (float): Remaining atmospheric carbon budget until the
            target is reached in Pg C, i.e. how much more carbon may still
            accumulate in the atmosphere.
        sensitivity (float): Sensitivity of the aragonite saturation state
            to atmospheric carbon in Pg C per unit of Omega. Negative,
            because Omega decreases as atmospheric carbon increases.
    """
    datmc_ref_yearx = (
        atmc_anth.loc[year_x]) - atmc_abs_ts.loc[model_start_year:1900].mean()
    reb_atmc, sensitivity = calculate_remaining_budget(
        omega_arag_anth, omega_arag_abs_ts, datmc_ref_yearx,
        omega_arag_target_abs, year_x, model_start_year)
    print('Relative anthropogenic acidification in year X: ',
          omega_arag_anth.loc[year_x]
          - omega_arag_abs_ts.loc[model_start_year:1900].mean())
    print('Anthropogenic atmospheric carbon in year X [Pg C]: ', datmc_ref_yearx)
    print('Sensitivity [Pg C per Omega]: ', sensitivity)
    print('Remaining atmospheric carbon budget [Pg C]: ', reb_atmc)
    print('Atmospheric carbon content at which the target is reached '
          '[Pg C]: ', atmc_anth.loc[year_x] + reb_atmc)
    return reb_atmc, sensitivity


@dataclasses.dataclass
class OmegaAragTarget:
    """
    Aragonite saturation state target. # UHE

    The algorithm works in three steps:

    1. The remaining *atmospheric* carbon budget until the target is
       reached is estimated from the sensitivity of the aragonite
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
        omega_arag_target_abs (float): Absolute aragonite saturation state
            target (e.g. 2.75, dimensionless).
        custom_anth_omega_arag_func (Callable, optional): Custom function to
            calculate the anthropogenic aragonite saturation state, with
            the signature f(year_x, model_start_year, s_omega_arag). If
            None, the default extrapolated running mean is used.
        land_sink (float): Land carbon sink in Pg C / yr, averaged over the
            years preceding the stocktake (see
            aera.carbon_sinks.calculate_total_sink). Default is 0.
        ocean_sink (float): Ocean carbon sink in Pg C / yr, averaged over
            the years preceding the stocktake. Default is 0.
        sink_n_years (int): Number of years after the stocktake over which
            the sinks are added to the atmospheric carbon growth rate.
            Should cover the years between two stocktakes plus the one
            extra year some models need to build their monthly emission
            file. Default is 6.
        d_mode (str): How the atmospheric carbon growth rate at the
            stocktake, i.e. the point the future pathway starts from, is
            estimated.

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
            - 'long': from the same `winlen_anth` year filter used for
              the sensitivity. This is the original behaviour and it makes
              the emission pathway oscillate once the remaining budget
              gets small, because d then lags the state of the model by
              about 15 years. Kept for reproducing earlier runs only.
        winlen_anth (int): Window length, in years, of the extrapolated
            running mean that separates the anthropogenic signal of the
            aragonite saturation state from natural variability. The same
            filter is applied to the atmospheric carbon content, so that
            both sides of the sensitivity are filtered consistently. Must
            be odd. Default WINLEN_ANTH (31 years), the window of the
            temperature target. A shorter window follows turning points of
            the aragonite saturation state more closely: the linear
            extrapolation over the last int(winlen_anth / 2) years
            overshoots there, which makes the emissions over-correct and
            the aragonite saturation state oscillate around the target.
            Keep it constant during a run, otherwise the anthropogenic
            signal jumps at the stocktake where it changes.
    """
    omega_arag_target_abs: float
    custom_anth_omega_arag_func: Callable | None = None
    land_sink: float = 0.0
    ocean_sink: float = 0.0
    sink_n_years: int = 6
    d_mode: str = 'budget'
    winlen_anth: int = WINLEN_ANTH

    name = 'omega_arag'
    meta_suffix = 'oa'
    observed_columns = ('omega_arag', 'atmc_content')
    variable_units = 'Omega_arag'

    def __post_init__(self) -> None:
        if self.d_mode not in ('budget', 'short', 'long'):
            raise ValueError(
                f"d_mode must be 'budget', 'short' or 'long', got {self.d_mode!r}")
        if (isinstance(self.winlen_anth, bool) or not isinstance(self.winlen_anth, int)
                or self.winlen_anth < 3 or self.winlen_anth % 2 == 0):
            raise ValueError('winlen_anth must be an odd integer of at least 3, '
                             f'got {self.winlen_anth!r}')

    @property
    def total_sink(self) -> float:
        """Land plus ocean sink in Pg C / yr."""
        return self.land_sink + self.ocean_sink

    def curve_inputs(self, df: pd.DataFrame, year_x: int,
                     model_start_year: int) -> CurveInputs:
        # We discard non-CO2, because only ff + LUC CO2 emissions change the
        # atmospheric carbon content. Non-CO2 do not impact acidification.
        co2_emission_cols = ['ff_emission', 'lu_emission'] # ML
        s_total_co2_emission = df[co2_emission_cols].sum(skipna=True, axis=1)
        total_sink = self.total_sink

        omega_arag_target_rel = calculate_relative_target_omega_aragonite(
            self.omega_arag_target_abs, df['omega_arag'], model_start_year)

        # Extract anthropogenic aragonite saturation state until the stocktake
        s_omega_arag_anth = df['omega_arag'].loc[model_start_year:year_x].copy()
        if self.custom_anth_omega_arag_func is None:
            s_omega_arag_anth.loc[:] = extrapolated_runmean_anth(
                year_x, model_start_year, df['omega_arag'], self.winlen_anth)
        else:
            s_omega_arag_anth.loc[:] = self.custom_anth_omega_arag_func(
                year_x, model_start_year, df['omega_arag'])

        # Simulated aragonite saturation state including natural variability
        s_omega_arag_abs = df['omega_arag'].loc[model_start_year:year_x].copy()

        # Extract the anthropogenic atmospheric carbon content with the very
        # same filter that was applied to the aragonite saturation state, so
        # that both sides of the sensitivity ratio are filtered consistently
        s_atmc_abs = df['atmc_content'].loc[model_start_year:year_x].copy()
        s_atmc_anth = s_atmc_abs.copy()
        s_atmc_anth.loc[:] = extrapolated_runmean(
            np.array(s_atmc_abs), self.winlen_anth) # UHE

        # Calculate the remaining atmospheric carbon budget
        reb, atmc_sensitivity = calculate_remaining_atmc_budget(
            s_omega_arag_anth, s_atmc_anth, self.omega_arag_target_abs, year_x,
            model_start_year, s_omega_arag_abs, s_atmc_abs) # UHE

        # The curve is fitted on the atmospheric carbon growth rate, not on
        # the emissions: its integral is the remaining atmospheric carbon
        # budget and it reaches zero when the atmospheric carbon content
        # stabilises. The series spans the whole dataframe index so that the
        # future years of the curve can be written into it. # UHE
        #
        # The value of this series in year_x becomes d, the point the future
        # pathway starts from, so it must reflect where the system actually
        # is now. The winlen_anth (31 by default) year filter used for the
        # sensitivity must NOT be used here: extrapolated_runmean ends in a
        # straight line whose slope is the average growth over the last
        # winlen_anth years, so d would keep
        # describing a state the model left long ago. Because reb reacts to
        # the stocktake immediately while such a d does not, the algorithm
        # cuts emissions, does not see the resulting drop in growth, and
        # restores them at the next stocktake, which makes the emission
        # pathway oscillate. # UHE
        s_growth_raw = df['atmc_content'].loc[model_start_year:year_x].diff()
        s_atmc_growth = pd.Series(np.nan, index=df.index, name='atmc_growth')
        if self.d_mode == 'long':
            s_atmc_growth.loc[model_start_year:year_x] = s_atmc_anth.diff()
        else:
            s_atmc_growth.loc[model_start_year:year_x] = (
                s_growth_raw.rolling(WINLEN_D, min_periods=1).mean())
        if self.d_mode == 'budget':
            # Anchor the pathway on the carbon budget of the stocktake year
            # rather than on the observed growth. Because the emissions
            # handed back to the model are the curve plus the sink, this
            # makes E(year_x) = d + total_sink = the emissions the model is
            # already running, so the pathway is continuous across the
            # stocktake and the sink cancels out of that continuity
            # condition entirely. # UHE
            s_atmc_growth.loc[year_x] = (
                s_total_co2_emission.loc[year_x] - total_sink)

        # Slope of the atmospheric growth curve at year X.
        # This cannot be taken from s_atmc_growth: extrapolated_runmean
        # replaces the last int(winlen/2) values by a linear extrapolation,
        # so the growth rate is constant there and the slope would be
        # exactly zero at every stocktake. The cost function's
        # (c - slope_tm1)**2 term would then become c**2 and penalise any
        # decline of the growth rate.
        # It cannot be a difference of two short running means of the raw
        # growth rate either: that is dominated by interannual variability
        # and makes the emission curve chase noise. We therefore use the
        # trend of the raw growth rate over the last WINLEN_GROWTH years,
        # estimated the same way extrapolated_runmean estimates its
        # tail. # UHE
        s_growth_trend_window = df['atmc_content'].loc[
            year_x-WINLEN_GROWTH:year_x].diff().dropna()
        slope_tm1 = float(np.polyfit(
            np.arange(len(s_growth_trend_window)),
            s_growth_trend_window.values, deg=1)[0])

        # The curve length rules inside get_cheapest_curve were calibrated
        # on total emissions, so we hand them the emission equivalent of the
        # growth rate at year X instead of the growth rate itself. # UHE
        d_heuristic = float(s_atmc_growth.loc[year_x]) + total_sink

        return CurveInputs(
            reb=reb, sensitivity=atmc_sensitivity,
            s_fitted_carbon_flux=s_atmc_growth,
            slope_tm1=slope_tm1, d_heuristic=d_heuristic,
            details={'s_total_co2_emission': s_total_co2_emission,
                     's_growth_raw': s_growth_raw,
                     's_omega_arag_anth': s_omega_arag_anth,
                     's_atmc_anth': s_atmc_anth,
                     # Atmospheric carbon content at which the target is
                     # reached, in Pg C
                     'atmc_threshold': float(s_atmc_anth.loc[year_x] + reb),
                     'omega_arag_target_rel': omega_arag_target_rel})

    def emissions_from_curve(self, df: pd.DataFrame, year_x: int,
                             curve_inputs: CurveInputs) -> Emissions:
        s_atmc_growth = curve_inputs.s_fitted_carbon_flux
        s_total_co2_emission = curve_inputs.details['s_total_co2_emission']
        s_growth_raw = curve_inputs.details['s_growth_raw']
        total_sink = self.total_sink
        year1 = int(year_x + 1)

        print('Atmospheric carbon growth [Pg C / yr] over next years:')
        print(s_atmc_growth.loc[year1:year1+self.sink_n_years-1])

        # Convert the atmospheric carbon growth rate back into CO2 emissions
        # by adding the carbon that the land and the ocean take up. The
        # sinks were averaged over the years before the stocktake and are
        # only meaningful for a comparable period, so they are applied over
        # the years until the next stocktake and not over the whole
        # curve. # UHE
        s_ec_emission = s_atmc_growth.copy()
        # Keep the emissions that were actually used over the historical
        # period, so that the join at the stocktake stays meaningful in the
        # metadata.
        s_ec_emission.loc[:year_x] = s_total_co2_emission.loc[:year_x]
        s_ec_emission.loc[year1:year1+self.sink_n_years-1] += total_sink

        # How well the carbon budget of the model closes. There are two
        # independent ways to say how fast the atmospheric carbon content is
        # growing: differentiate the atmospheric carbon content itself, or
        # take the emissions and subtract what the land and the ocean
        # absorbed. Conservation of carbon says they must agree, so their
        # difference is a check on the inputs rather than on the algorithm.
        # All three terms are averaged over the same WINLEN_D years the
        # sinks were averaged over, so that a trend in the emissions cannot
        # show up as a false imbalance. This is deliberately independent of
        # d_mode, so that it stays a diagnostic of the model rather than of
        # the choice made above. A large value means the diagnosed sinks do
        # not account for the carbon that did not remain in the atmosphere,
        # and the sink calculation, the emissions and the atmospheric carbon
        # time series should all be checked before the resulting pathway is
        # trusted. # UHE
        observed_growth = float(
            s_growth_raw.loc[year_x-WINLEN_D+1:year_x].mean())
        mean_emission = float(
            s_total_co2_emission.loc[year_x-WINLEN_D+1:year_x].mean())
        budget_closure_residual = observed_growth - (mean_emission - total_sink)
        print(f'Land sink: {self.land_sink} Pg C / yr, '
              f'ocean sink: {self.ocean_sink} Pg C / yr, '
              f'applied over {self.sink_n_years} years')
        print(f'Observed atmospheric growth, mean over the last {WINLEN_D} '
              f'years [Pg C / yr]: {observed_growth}')
        print(f'Same growth implied by the carbon budget [Pg C / yr]: '
              f'{mean_emission - total_sink}')
        print(f'Pathway starts from d = {float(s_atmc_growth.loc[year_x])} '
              f'Pg C / yr (d_mode={self.d_mode!r})')
        print(f'Budget closure residual in year X [Pg C / yr]: '
              f'{budget_closure_residual}')
        print('CO2 emissions [Pg C / yr] (fossil-fuel CO2 + land use) '
              'over next years:')
        print(s_ec_emission.loc[year1:year1+self.sink_n_years-1])

        # Fossil fuel emissions are the difference between the estimated
        # CO2 emissions and the prescribed land use emissions. Non-CO2
        # emissions are not part of s_ec_emission.
        s_ff_emission = s_ec_emission - df['lu_emission'] # ML
        s_ff_emission.name = 'ff_emission'
        # ML 23.11.26 we want both targets to return the 3 emission time series
        s_total_ghg_emission = s_ec_emission + df['non_co2_emission']
        s_total_ghg_emission.name = 'total_ghg_emission'

        return Emissions(s_ff_emission, s_ec_emission, s_total_ghg_emission,
                         details={'budget_closure_residual': budget_closure_residual})

    def metadata(self, curve_inputs: CurveInputs, emissions: Emissions) -> TargetMetadata:
        s_omega_arag_anth = curve_inputs.details['s_omega_arag_anth']
        s_atmc_anth = curve_inputs.details['s_atmc_anth']
        omega_arag_target_rel = curve_inputs.details['omega_arag_target_rel']
        s_omega_arag_anth_rel = (
            s_omega_arag_anth - self.omega_arag_target_abs + omega_arag_target_rel)
        return TargetMetadata(
            scalars_target={'omega_arag_target_abs': self.omega_arag_target_abs},
            scalars_carbon_cycle={
                'land_sink': self.land_sink,
                'ocean_sink': self.ocean_sink,
                'atmc_sensitivity': curve_inputs.sensitivity,
                'atmc_threshold': curve_inputs.details['atmc_threshold'],
                'budget_closure_residual': emissions.details['budget_closure_residual'],
            },
            timeseries_target=[('omega_arag_anth', s_omega_arag_anth),
                               ('omega_arag_anth_rel', s_omega_arag_anth_rel),
                               ('atmc_growth', curve_inputs.s_fitted_carbon_flux),
                               ('atmc_anth', s_atmc_anth)])
