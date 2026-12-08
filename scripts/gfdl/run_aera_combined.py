"""
Run AERA for the temperature and the aragonite saturation state target, and
pass the emissions of the most stringent target to the model.

Replaces the four steps of the combined-target stocktake:
    AERA_TEMPERATURE/run_aera.py
    AERA_ACIDIFICATION/run_aera_oa_GCP2025CO2.py
    determine_most_stringent_target_based_on_ffeb5yrs_uenv.sh
    combine_meta_data_file.py

Usage (see python run_aera_combined.py --help):
    $ python run_aera_combined.py --simulation-dir $(pwd) --year 2025 \\
          --temperature-target 2.0 --temperature-target-type 2 \\
          --omega-arag-target 2.898 \\
          --omega-arag-input omega_arag/OmegaA_mocsy_year_1861-2025_bias_corr_global.nc

--selected-target {temperature,omega_arag} uses the emissions of the given
target instead of the most stringent one, like the optional argument of the
bash script; both stocktakes are run and stored in either case.
--no-write-files only writes the meta data files.
--omega-arag-winlen sets the window (years) of the anthropogenic signal of
the omega_arag target only; default 21, the temperature target keeps 31.
Keep it the same for all stocktakes of a run (use 31 to continue a run
started with an earlier version of this script).

The most stringent target is the one with the smaller cumulative fossil fuel
emissions until 5 years after the stocktake (ff_emission_budget_5yrs, Pg C,
rounded to 3 decimals); temperature if both are equal. See
aera.get_adaptive_emissions_most_stringent.

Files written (unless --no-write-files), with Y the stocktake year:
- for each target, in AERA_TEMPERATURE/ and AERA_ACIDIFICATION/ as before:
  meta_data.nc (+ .scalar.csv, .timeseries.csv), ff_emission.csv,
  ff_emission_full_year_Y.csv, INPUT_*/co2_emission.nc (+ copy .yearY) and
  plots/; for omega_arag also aera_pathway_diagnostic_year_Y.csv
- in the simulation directory: combined_meta_data.nc, ff_emission.csv and
  INPUT/co2_emission.nc of the selected target, and the input of the
  stocktake, input_df_Y.csv and input_Y.dat
"""

import argparse
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr
from xarray.coding.times import CFDatetimeCoder

import aera
from aera.carbon_sinks import calculate_total_sink

import generate_emission

MODEL_START_YEAR = 1861

# Number of years between two stocktakes, and the number of years over which
# the land and ocean sinks are added to the atmospheric carbon growth rate of
# the omega_arag target. One year more than the stocktake interval because
# create_emission_file needs the emission of year X + 6 (glb_em_next).
STOCKTAKE_INTERVAL = 5
SINK_N_YEARS = STOCKTAKE_INTERVAL + 1

# Conversion from the model's CO2 mixing ratio (rrvco2, in ppm) to an
# atmospheric carbon content in Pg C:
#   molar mass ratio C/air * ppm * mass of the atmosphere [kg] * kg->Pg
PPM_TO_PGC = 12.011 / 28.96440 * 1e-6 * 5.148e18 * 1e-12  # = 2.1348

TEMPERATURE_VARIABLE = 't_ref'
OMEGA_ARAG_VARIABLE = 'OmegaA'

# Subdirectory of the simulation directory of each target, and the emission
# file of the model written for each target
TARGET_SUBDIRS = {'temperature': 'AERA_TEMPERATURE', 'omega_arag': 'AERA_ACIDIFICATION'}
EMISSION_FILE_PATHS = {
    'temperature': 'AERA_TEMPERATURE/INPUT_TEMPERATURE/co2_emission.nc',
    'omega_arag': 'AERA_ACIDIFICATION/INPUT_ACIDIFICATION/co2_emission.nc'}

# Non-CO2 emissions (CO2-fe, Pg C / yr) of GFDL, replacing the Bern3D ones
# of aera.get_base_df()
NONCO2_EMISSION_FILE = Path(
    '/capstor/store/cscs/userlab/s1328/esm2m_simulation_files/aera_GCP2025_data'
    '/NONCO2_ANTHRO_HIS_RCP26_v2_CO2fe_EMISS_correct_cut.txt')

TEMPERATURE_TARGET_TYPE_NAMES = {1: 'relative_obs_2020', 2: 'relative_model_1850_1900'}

# Window (years) of the extrapolated running mean of the anthropogenic
# aragonite saturation state and atmospheric carbon content. Shorter than the
# 31 years of the temperature target: with 31 years the extrapolation
# overshoots at turning points of Omega_arag (e.g. a gap of -0.079 seen at
# the 2045 stocktake of a test run, against -0.036 known afterwards), which
# over-corrects the emissions and makes Omega_arag oscillate around the
# target with a period of about 100 years.
OMEGA_ARAG_WINLEN_ANTH = 21

# Aragonite saturation state input time series, and the subdirectory of
# AERA_ACIDIFICATION it is read from
OMEGA_ARAG_INPUT_SUBDIRS = {
    # Historical period, first stocktake
    'omega_arag/OmegaA_mocsy_year_1861-2025_bias_corr_global.nc': '',
    # Historical period and the simulation so far, later stocktakes
    'OmegaA_mocsy_year_bias_corr_global_concat.nc': 'bias_correction_output',
}


def parse_arguments():
    parser = argparse.ArgumentParser(
        description='Run the AERA stocktake for the temperature and the aragonite '
                    'saturation state target, and pass the emissions of the most '
                    'stringent target to the model.')
    parser.add_argument(
        '--simulation-dir', type=Path, required=True,
        help='Simulation directory, with AERA_TEMPERATURE/, AERA_ACIDIFICATION/ and INPUT/.')
    parser.add_argument(
        '--year', type=int, required=True,
        help='Stocktake year, a multiple of 5 (e.g. 2025, 2030).')
    parser.add_argument(
        '--temperature-target', type=float, required=True,
        help='Temperature target in K, relative to the reference set by '
             '--temperature-target-type.')
    parser.add_argument(
        '--temperature-target-type', type=int,
        choices=sorted(TEMPERATURE_TARGET_TYPE_NAMES), required=True,
        help='1: relative to the observed warming in 2020; '
             '2: relative to the model mean 1850-1900.')
    parser.add_argument(
        '--omega-arag-target', type=float, required=True,
        help='Absolute aragonite saturation state target (dimensionless).')
    parser.add_argument(
        '--omega-arag-input', choices=list(OMEGA_ARAG_INPUT_SUBDIRS), required=True,
        help='Aragonite saturation state input time series, relative to '
             'AERA_ACIDIFICATION/ or its bias_correction_output/.')
    parser.add_argument(
        '--write-files', action=argparse.BooleanOptionalAction, default=True,
        help='Write the emission files for the model (default). With '
             '--no-write-files only the meta data files are written.')
    parser.add_argument(
        '--selected-target', choices=('temperature', 'omega_arag'), default=None,
        help='Use the emissions of this target instead of the most stringent one.')
    parser.add_argument(
        '--omega-arag-winlen', type=int, default=OMEGA_ARAG_WINLEN_ANTH,
        help='Window (years, odd) of the anthropogenic signal of the omega_arag target '
             f'(default {OMEGA_ARAG_WINLEN_ANTH}; the temperature target keeps 31). '
             'Keep it the same for all stocktakes of a run.')
    args = parser.parse_args()
    if args.year % 5 != 0:
        parser.error(f'--year must be a multiple of 5 (e.g. 2025, 2030), got {args.year}.')
    if args.omega_arag_winlen < 3 or args.omega_arag_winlen % 2 == 0:
        parser.error('--omega-arag-winlen must be an odd number of at least 3, '
                     f'got {args.omega_arag_winlen}.')
    return args


def omega_arag_input_file(simulation_dir, omega_arag_input):
    return (simulation_dir / TARGET_SUBDIRS['omega_arag']
            / OMEGA_ARAG_INPUT_SUBDIRS[omega_arag_input] / omega_arag_input)


def collect_temperature_timeseries(simulation_dir, year_x):
    '''Annual global mean near-surface air temperature (K), until year_x.'''
    temperature_dir = simulation_dir / TARGET_SUBDIRS['temperature']
    ds_area = xr.open_dataset(temperature_dir / 'gfdl_esm2m_atmos_area.nc')
    area = ds_area.area.values
    tref_files = list((temperature_dir / TEMPERATURE_VARIABLE).glob(
        f'{TEMPERATURE_VARIABLE}_*.nc'))
    ds = xr.open_mfdataset(
        tref_files, decode_timedelta=True,
        decode_times=CFDatetimeCoder(use_cftime=True), join='outer',
        compat='no_conflicts')
    da = ds[TEMPERATURE_VARIABLE]
    # Inaccurate computation (every month has the same weight), kept to be
    # consistent within all our simulations
    da = da.groupby('time.year').mean('time')
    da = da.where(da.year <= year_x, drop=True)
    tref = da.values
    return np.nansum(tref*area, axis=(1, 2))/np.nansum(area)


def collect_omega_arag_timeseries(simulation_dir, omega_arag_input, year_x):
    '''
    Annual mean aragonite saturation state (dimensionless), until year_x.

    The input is already annual. The mean is weighted with the area of the
    cells where both the input and the area are defined, because the input
    has more missing values than the area (observations used by the bias
    correction, regional masks).
    '''
    ds_area = xr.open_dataset(simulation_dir / TARGET_SUBDIRS['omega_arag'] / 'grid_OceanSODA.nc')
    area = ds_area.area.values
    input_file = omega_arag_input_file(simulation_dir, omega_arag_input)
    print('Input omega_arag time series:', input_file)
    ds = xr.open_dataset(input_file)
    da = ds[OMEGA_ARAG_VARIABLE]
    da = da.where(da['time'].dt.year <= year_x, drop=True)
    omega_arag = da.values

    mask_area = np.where(np.isnan(omega_arag), np.nan, area)
    mask_omega_arag = np.where(np.isnan(area), np.nan, omega_arag)
    weighted_omega_arag_sum = np.nansum(mask_omega_arag * mask_area, axis=(1, 2))
    area_sum = np.nansum(mask_area, axis=(1, 2))
    return weighted_omega_arag_sum / area_sum


def collect_ff_emission_timeseries_from_2026(simulation_dir):
    '''Fossil fuel emissions (Pg C / yr) from 2026 on, as passed to the model.'''
    try:
        df = pd.read_csv(simulation_dir / 'ff_emission.csv', index_col=0,
                         float_precision='round_trip')
        return df.loc[2026:, 'ff_emission'].dropna().values
    except FileNotFoundError:
        print(
            simulation_dir / 'ff_emission.csv', 'doesn\'t exist. '
            'Only emission until 2025 are available.')
        return []


def collect_atmc_timeseries(simulation_dir, year_x):
    '''
    Atmospheric carbon content simulated by the model (Pg C), from 2026 on.

    The column prefilled by aera.get_base_df() holds the ensemble mean of the
    historical members (1861-2025). From 2026 on the running simulation
    writes its own {year}/atmos_scalar.nc, which is used instead.

    Returns a dict {year: atmospheric carbon content in Pg C}, empty if the
    simulation has not produced any atmos_scalar file yet.
    '''
    files = [
        (year, simulation_dir / str(year) / 'atmos_scalar.nc')
        for year in range(2026, year_x + 1)]
    files = [(year, f) for year, f in files if f.exists()]
    if not files:
        print(
            simulation_dir, 'contains no {year}/atmos_scalar.nc '
            'for 2026 onwards. Only the prefilled historical atmospheric '
            'carbon content is available.')
        return {}
    atmc = {}
    for year, f in files:
        ds = xr.open_dataset(
            f, decode_times=CFDatetimeCoder(use_cftime=True),
            decode_timedelta=False)
        # Monthly values of one year: annual mean, without the length-1
        # scalar_axis dimension
        atmc[year] = float(
            np.asarray(ds.rrvco2.mean(dim='time').values).flatten()[0]
            * PPM_TO_PGC)
        ds.close()
    return atmc


def build_input_df(simulation_dir, year_x, omega_arag_input):
    '''Input dataframe of the stocktake, see aera.get_adaptive_emissions.'''
    df = aera.get_base_df()

    temperature = collect_temperature_timeseries(simulation_dir, year_x)
    df.loc[MODEL_START_YEAR:year_x, 'temperature'] = temperature[:year_x-MODEL_START_YEAR+1]
    omega_arag = collect_omega_arag_timeseries(simulation_dir, omega_arag_input, year_x)
    df.loc[MODEL_START_YEAR:year_x, 'omega_arag'] = omega_arag[:year_x-MODEL_START_YEAR+1]
    ff_emission_from_2026 = collect_ff_emission_timeseries_from_2026(simulation_dir)
    df.loc[2026:2026+len(ff_emission_from_2026)-1, 'ff_emission'] = ff_emission_from_2026

    # Overwrite the prefilled atmospheric carbon content with the
    # simulation's own values wherever they exist
    for year, value in collect_atmc_timeseries(simulation_dir, year_x).items():
        df.loc[year, 'atmc_content'] = value
    print('Atmospheric carbon content at Year X [Pg C]:', df.loc[year_x, 'atmc_content'])

    # Replace the Bern3D non-CO2 emissions with the ones of GFDL
    df_non_co2_emission = pd.read_csv(NONCO2_EMISSION_FILE, sep='\t', header=None,
                                      float_precision='round_trip')
    df_non_co2_emission.columns = ['year', 'data']
    df.loc[df_non_co2_emission.year.min():df_non_co2_emission.year.max(),
           'non_co2_emission'] = df_non_co2_emission.data.tolist()
    return df


def calculate_sinks(simulation_dir, df, year_x):
    '''
    Land and ocean carbon sinks (Pg C / yr), mean over the years
    year_x-4 .. year_x. They convert the atmospheric carbon growth rate of
    the omega_arag target back into CO2 emissions.

    With file_layout='year' (the layout of a running simulation, where all
    output of one simulated year sits in a directory named after that year)
    calculate_total_sink reads
        {simulation_dir}/{year}/ocean_topaz_fluxes.nc
        {simulation_dir}/{year}/ocean_month.nc        (ocean area)
        {simulation_dir}/{year}/land_month.nc         (land data and area)
        {simulation_dir}/{year}/atmos_month.nc        (land masks)
    At the first stocktake those files are not in the simulation directory,
    because the historical period was run elsewhere. Then the total sink is
    the residual of the carbon budget: whatever was emitted but did not stay
    in the atmosphere went into the land and the ocean.

    Returns (total_sink, ocean_sink, land_sink).
    '''
    try:
        total_sink, ocean_sink, land_sink = calculate_total_sink(
            str(simulation_dir), current_year=year_x+1, function='mean',
            period=STOCKTAKE_INTERVAL, file_layout='year')
    except (FileNotFoundError, OSError) as err:
        print('Could not diagnose the sinks from the model output:', err)
        print('Falling back on the residual of the carbon budget.')
        emission = df['ff_emission'] + df['lu_emission']
        atmc_growth = df['atmc_content'].diff()
        residual = (emission - atmc_growth).loc[year_x-STOCKTAKE_INTERVAL+1:year_x]
        total_sink = float(residual.mean())
        # The residual gives no split between land and ocean. Use a 75 / 25
        # (ocean / land) partition, for reporting only: the stocktake only
        # uses the total.
        ocean_sink, land_sink = 0.75 * total_sink, 0.25 * total_sink
    print(f'Land sink:  {land_sink:.4f} Pg C / yr')
    print(f'Ocean sink: {ocean_sink:.4f} Pg C / yr')
    print(f'Total sink: {total_sink:.4f} Pg C / yr')
    return total_sink, ocean_sink, land_sink


def write_stocktake_input(args, df, land_sink, ocean_sink):
    '''Write the input of the stocktake, to reproduce it later.'''
    simulation_dir, year_x = args.simulation_dir, args.year
    df.to_csv(simulation_dir / f'input_df_{year_x}.csv')
    with open(simulation_dir / f'input_{year_x}.dat', 'w') as f:
        f.write(
            f'Year X: {year_x}\n'
            f'Model start year: {MODEL_START_YEAR}\n'
            f'Relative Target Temperature [K]: {args.temperature_target}\n'
            f'Target Temperature Type: '
            f'{TEMPERATURE_TARGET_TYPE_NAMES[args.temperature_target_type]}\n'
            f'Absolute Target Omega Aragonite: {args.omega_arag_target}\n'
            f'Omega Aragonite input: '
            f'{omega_arag_input_file(simulation_dir, args.omega_arag_input)}\n'
            f'Atmospheric carbon content at Year X [Pg C]: '
            f'{df.loc[year_x, "atmc_content"]}\n'
            f'Land sink [Pg C / yr]: {land_sink}\n'
            f'Ocean sink [Pg C / yr]: {ocean_sink}\n'
            f'Sink applied over [yr]: {SINK_N_YEARS}\n'
            f'Omega Aragonite running mean window [yr]: {args.omega_arag_winlen}\n'
            f'Selected target: {args.selected_target or "most stringent"}\n'
            )


def write_emission_files(simulation_dir, df, year_x, target_name, s_emission_future):
    '''
    Write the emission files of one target, as the run script of the target
    did: ff_emission.csv (fossil fuel emissions until year_x+5, Pg C / yr),
    ff_emission_full_year_{year_x}.csv (until the end of the curve; for
    omega_arag only until year_x+SINK_N_YEARS, since the rest of its curve is
    a diagnostic atmospheric growth pathway, not emissions) and the emission
    file of the model.

    Returns the fossil fuel emissions until year_x+5 (Pg C / yr).
    '''
    target_dir = simulation_dir / TARGET_SUBDIRS[target_name]
    s_emission = df['ff_emission'].copy()
    s_emission.loc[year_x+1:] = np.nan
    s_emission.update(s_emission_future.iloc[:5])
    s_emission.name = 'ff_emission'
    s_emission.to_csv(target_dir / 'ff_emission.csv')

    s_emission_full = s_emission.copy()
    if target_name == 'omega_arag':
        s_emission_full.update(s_emission_future.loc[year_x+1:year_x+SINK_N_YEARS])
        s_emission_future.to_csv(target_dir / f'aera_pathway_diagnostic_year_{year_x}.csv')
    else:
        s_emission_full.update(s_emission_future)
    s_emission_full.to_csv(target_dir / f'ff_emission_full_year_{year_x}.csv')

    output_emission_file = simulation_dir / EMISSION_FILE_PATHS[target_name]
    output_emission_file.unlink(missing_ok=True)
    start_year = year_x+1
    end_year = year_x+5
    print('--------------------------------')
    print(f'The following emissions [Pg C / yr] of the {target_name} target '
          f'will be written to {output_emission_file}')
    print(f'Emission of year x ({year_x}):', s_emission.loc[year_x])
    print(f'Emissions of next 5 years ({start_year}-{end_year}):',
          s_emission.loc[start_year:end_year].values)
    print('--------------------------------')
    generate_emission.create_emission_file(
        start_year=start_year,
        end_year=end_year,
        year_emission_file=target_dir / 'emission_pattern_1Pg_1year.nc',
        output_file=output_emission_file,
        glb_em_prev=s_emission.loc[year_x],
        glb_em=s_emission.loc[start_year:end_year].values,
        glb_em_next=s_emission_full.loc[end_year+1],
        overwrite=True,
        debug=False,
        area=None,
        )
    shutil.copy(output_emission_file, str(output_emission_file) + f'.year{year_x}')
    return s_emission


def plot_timeseries(simulation_dir, series, target_name, figname, ylabel, title,
                    xlabel='Year', horizontal_line=None):
    '''Plot into {target dir}/plots and ~/aera_plots, as the run scripts did.'''
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots()
    ax.plot(series.index.values, series.values)
    if horizontal_line is not None:
        ax.axhline(horizontal_line, ls='--', color='k', lw=0.8)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title, fontsize='medium')
    for plot_dir in (Path.home() / 'aera_plots',
                     simulation_dir / TARGET_SUBDIRS[target_name] / 'plots'):
        plot_dir.mkdir(parents=True, exist_ok=True)
        fig.savefig(plot_dir / figname, dpi=300)
    plt.close(fig)


def plot_stocktake(simulation_dir, df, year_x, omega_arag_target,
                   s_emission_by_target, selected_target):
    '''Plot the model output and the emissions of both targets.'''
    temperature = df['temperature'].dropna()
    omega_arag = df['omega_arag'].dropna()
    atmc = df['atmc_content'].dropna()
    plot_timeseries(simulation_dir, temperature, 'temperature', f'temperature_{year_x}.png',
                    'Temperature (K)', f'Global mean temperature, stocktake {year_x}')
    plot_timeseries(simulation_dir, temperature.loc[year_x-50:], 'temperature',
                    f'temperature_{year_x}_zoom.png',
                    'Temperature (K)', f'Global mean temperature, stocktake {year_x}')
    plot_timeseries(simulation_dir, omega_arag, 'omega_arag', f'omega_arag_{year_x}.png',
                    'Ω_arag (1)', f'Aragonite saturation state, stocktake {year_x}')
    plot_timeseries(simulation_dir, omega_arag.loc[year_x-50:], 'omega_arag',
                    f'omega_arag_{year_x}_zoom.png',
                    'Ω_arag (1)', f'Aragonite saturation state, stocktake {year_x}')
    plot_timeseries(simulation_dir, atmc, 'omega_arag', f'atmc_content_{year_x}.png',
                    'Atmospheric carbon content (Pg C)',
                    f'Atmospheric carbon content, stocktake {year_x}')
    # Omega_arag against the atmospheric carbon content, the relation along
    # which the remaining budget is extrapolated
    common_years = omega_arag.index.intersection(atmc.index)
    plot_timeseries(
        simulation_dir,
        pd.Series(omega_arag.loc[common_years].values, index=atmc.loc[common_years].values),
        'omega_arag', f'omega_arag_vs_atmc_{year_x}.png', 'Ω_arag (1)',
        f'Ω_arag against atmospheric carbon content, stocktake {year_x} (dashed: target)',
        xlabel='Atmospheric carbon content (Pg C)', horizontal_line=omega_arag_target)
    # The selected target last, so that ~/aera_plots shows its emissions
    for target_name in sorted(s_emission_by_target, key=lambda name: name == selected_target):
        s_emission = s_emission_by_target[target_name]
        selected = ' (selected)' if target_name == selected_target else ''
        title = f'Fossil fuel CO2 emissions, {target_name} target{selected}, stocktake {year_x}'
        plot_timeseries(simulation_dir, s_emission, target_name, f'emission_{year_x}.pdf',
                        'Fossil fuel CO2 emissions (Pg C / yr)', title)
        plot_timeseries(simulation_dir, s_emission.loc[year_x-50:year_x+5], target_name,
                        f'emission_{year_x}_zoom.pdf',
                        'Fossil fuel CO2 emissions (Pg C / yr)', title)


def main():
    args = parse_arguments()
    simulation_dir, year_x = args.simulation_dir, args.year

    print('ADAPTIVE SCENARIO CALLED WITH THE FOLLOWING PARAMETERS:')
    print('Simulation directory:', simulation_dir)
    print('Year X:', year_x)
    print('Temperature target [K]:', args.temperature_target)
    print('Temperature target type:', TEMPERATURE_TARGET_TYPE_NAMES[args.temperature_target_type])
    print('Omega_arag target:', args.omega_arag_target)
    print('Omega_arag input:', args.omega_arag_input)
    print('Omega_arag running mean window [yr]:', args.omega_arag_winlen)
    print('Write files:', args.write_files)
    print('Target selection:', args.selected_target or 'most stringent')

    df = build_input_df(simulation_dir, year_x, args.omega_arag_input)
    _, ocean_sink, land_sink = calculate_sinks(simulation_dir, df, year_x)
    if args.write_files:
        write_stocktake_input(args, df, land_sink, ocean_sink)

    result = aera.get_adaptive_emissions_most_stringent(
        temperature_target_rel=args.temperature_target,
        temperature_target_type=args.temperature_target_type,
        omega_arag_target_abs=args.omega_arag_target,
        land_sink=land_sink,
        ocean_sink=ocean_sink,
        sink_n_years=SINK_N_YEARS,
        # Anchor the future pathway of the omega_arag target on the carbon
        # budget of the stocktake year, so that it starts from the emissions
        # the model is already running. Do NOT use 'long' here: it starts the
        # pathway from the average atmospheric growth of the last 31 years,
        # which lags the model by about 15 years and makes the emissions
        # oscillate by several Pg C / yr from one stocktake to the next.
        d_mode='budget',
        omega_arag_winlen_anth=args.omega_arag_winlen,
        year_x=year_x,
        model_start_year=MODEL_START_YEAR,
        df=df,
        temperature_meta_file=simulation_dir / TARGET_SUBDIRS['temperature'] / 'meta_data.nc',
        omega_arag_meta_file=simulation_dir / TARGET_SUBDIRS['omega_arag'] / 'meta_data.nc',
        combined_meta_file=simulation_dir / 'combined_meta_data.nc',
        selected_target=args.selected_target,
        )
    print('Selected target:', result.selected_target)
    print(f'Calculated the following future emissions [Pg C / yr] ({result.selected_target}):')
    print(result.s_ff_emission.loc[year_x+1:year_x+SINK_N_YEARS])

    if not args.write_files:
        return

    s_emission_by_target = {
        target_name: write_emission_files(simulation_dir, df, year_x, target_name,
                                          s_emission_future)
        for target_name, s_emission_future in result.s_ff_emission_by_target.items()}

    # Pass the selected target's emissions to the model
    shutil.copy(simulation_dir / EMISSION_FILE_PATHS[result.selected_target],
                simulation_dir / 'INPUT' / 'co2_emission.nc')
    shutil.copy(simulation_dir / TARGET_SUBDIRS[result.selected_target] / 'ff_emission.csv',
                simulation_dir / 'ff_emission.csv')

    # Plots are not necessary: a failure (e.g. no matplotlib) only gives a warning
    try:
        plot_stocktake(simulation_dir, df, year_x, args.omega_arag_target,
                       s_emission_by_target, result.selected_target)
    except Exception as err:
        print('WARNING: plots not produced:', repr(err))


if __name__ == '__main__':
    main()
