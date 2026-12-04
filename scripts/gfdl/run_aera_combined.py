# Run AERA for the temperature and the aragonite saturation state target,
# and pass the emissions of the most stringent target to the model.
#
# Replaces the four steps of the combined-target stocktake:
#   AERA_TEMPERATURE/run_aera.py
#   AERA_ACIDIFICATION/run_aera_oa_GCP2025CO2.py
#   determine_most_stringent_target_based_on_ffeb5yrs_uenv.sh
#   combine_meta_data_file.py
#
# Usage:
# $ python run_aera_combined.py SIMULATION_DIRECTORY STOCKTAKE_YEAR \
#       REL_TEMP_TARGET TEMP_TARGET_TYPE ABS_OMEGA_ARAG_TARGET \
#       OMEGA_ARAG_INPUT_TIME_SERIES WRITE_FILES [temperature|omega_arag]
#
# Example:
# $ python run_aera_combined.py $(pwd) 2025 2.0 2 2.898 \
#       omega_arag/OmegaA_mocsy_year_1861-2025_bias_corr_global.nc 1
#
# REL_TEMP_TARGET (K) and TEMP_TARGET_TYPE (1: relative to the observed
# warming in 2020, 2: relative to the model mean 1850-1900) as in
# run_aera.py; ABS_OMEGA_ARAG_TARGET (dimensionless) and
# OMEGA_ARAG_INPUT_TIME_SERIES as in run_aera_oa_GCP2025CO2.py.
# WRITE_FILES=1 writes the emission files for the model; with 0 only the
# meta data files are written.
# The optional last argument uses the emissions of the given target instead
# of the most stringent one, like the optional argument of the bash script.
# Both stocktakes are run and stored in either case.
#
# The most stringent target is the one with the smaller cumulative fossil
# fuel emissions until 5 years after the stocktake (ff_emission_budget_5yrs,
# Pg C, rounded to 3 decimals); temperature if both are equal. See
# aera.get_adaptive_emissions_most_stringent.
#
# Files written (WRITE_FILES=1):
# - for each target, in AERA_TEMPERATURE/ and AERA_ACIDIFICATION/ as
#   before: meta_data.nc (+ .scalar.csv, .timeseries.csv), ff_emission.csv,
#   ff_emission_full_year_{YEAR_X}.csv, INPUT_*/co2_emission.nc (+ copy
#   .year{YEAR_X}) and plots/; for omega_arag also
#   aera_pathway_diagnostic_year_{YEAR_X}.csv
# - in SIMULATION_DIRECTORY: combined_meta_data.nc, ff_emission.csv and
#   INPUT/co2_emission.nc of the selected target, and the input of the
#   stocktake, input_df_{YEAR_X}.csv and input_{YEAR_X}.dat

import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr
from xarray.coding.times import CFDatetimeCoder

import aera
from aera.carbon_sinks import calculate_total_sink

import generate_emission

SCRATCH_SIMULATION_DIR = Path(sys.argv[1])
YEAR_X = int(sys.argv[2])
REL_TEMP_TARGET = float(sys.argv[3])
TEMP_TARGET_TYPE = int(sys.argv[4])
ABS_OMEGA_ARAG_TARGET = float(sys.argv[5])
OMEGA_ARAG_INPUT_TIME_SERIES = sys.argv[6]
WRITE_FILES = int(sys.argv[7]) == 1
SELECTED_TARGET = sys.argv[8] if len(sys.argv) > 8 else None

TEMP_TARGET_TYPE_STR = {
    1: 'relative_obs_2020', 2: 'relative_model_1850_1900'}.get(TEMP_TARGET_TYPE)
if TEMP_TARGET_TYPE_STR is None:
    raise ValueError(f'Invalid TEMP_TARGET_TYPE: {TEMP_TARGET_TYPE}')
if YEAR_X % 5 != 0:
    raise ValueError(
        f'YEAR_X is not valid ({YEAR_X})! Abort adaptive emission calculation. '
        'YEAR_X must be divisible by 5 (e.g. 2025, 2030, 2035).')
if SELECTED_TARGET not in (None, 'temperature', 'omega_arag'):
    raise ValueError(
        f"Target must be either 'temperature' or 'omega_arag', got {SELECTED_TARGET!r}.")

print('ADAPTIVE SCENARIO CALLED WITH THE FOLLOWING PARAMETERS:')
print('SCRATCH_SIMULATION_DIR:', SCRATCH_SIMULATION_DIR)
print('YEAR_X:', YEAR_X)
print('REL_TEMP_TARGET:', REL_TEMP_TARGET)
print('TEMP_TARGET_TYPE:', TEMP_TARGET_TYPE_STR)
print('ABS_OMEGA_ARAG_TARGET:', ABS_OMEGA_ARAG_TARGET)
print('OMEGA_ARAG_INPUT_TIME_SERIES:', OMEGA_ARAG_INPUT_TIME_SERIES)
print('WRITE_FILES:', WRITE_FILES)
print('SELECTED_TARGET:', SELECTED_TARGET or 'most stringent')

MODEL_START_YEAR = 1861

# Number of years between two stocktakes, and the number of years over
# which the land and ocean sinks are added to the atmospheric carbon growth
# rate of the omega_arag target. One year more than the stocktake interval
# because create_emission_file needs the emission of YEAR_X+6 (glb_em_next).
STOCKTAKE_INTERVAL = 5
SINK_N_YEARS = STOCKTAKE_INTERVAL + 1

# Conversion from the model's CO2 mixing ratio (rrvco2, in ppm) to an
# atmospheric carbon content in Pg C:
#   molar mass ratio C/air * ppm * mass of the atmosphere [kg] * kg->Pg
PPM_TO_PGC = 12.011 / 28.96440 * 1e-6 * 5.148e18 * 1e-12  # = 2.1348

TEMP_VAR = 't_ref'
OMEGA_ARAG_VAR = 'OmegaA'

TARGET_DIRS = {
    'temperature': SCRATCH_SIMULATION_DIR / 'AERA_TEMPERATURE',
    'omega_arag': SCRATCH_SIMULATION_DIR / 'AERA_ACIDIFICATION'}
EMISSION_FILES = {
    'temperature': TARGET_DIRS['temperature'] / 'INPUT_TEMPERATURE' / 'co2_emission.nc',
    'omega_arag': TARGET_DIRS['omega_arag'] / 'INPUT_ACIDIFICATION' / 'co2_emission.nc'}

# Non-CO2 emissions (CO2-fe, Pg C / yr) of GFDL, replacing the Bern3D ones
# of aera.get_base_df()
NONCO2_EMISSION_FILE = Path(
    '/capstor/store/cscs/userlab/s1328/esm2m_simulation_files/aera_GCP2025_data'
    '/NONCO2_ANTHRO_HIS_RCP26_v2_CO2fe_EMISS_correct_cut.txt')

if OMEGA_ARAG_INPUT_TIME_SERIES == 'omega_arag/OmegaA_mocsy_year_1861-2025_bias_corr_global.nc':
    OMEGA_ARAG_INPUT_DIR = TARGET_DIRS['omega_arag']
elif OMEGA_ARAG_INPUT_TIME_SERIES == 'OmegaA_mocsy_year_bias_corr_global_concat.nc':
    OMEGA_ARAG_INPUT_DIR = TARGET_DIRS['omega_arag'] / 'bias_correction_output'
else:
    raise ValueError(
        f'OmegaA input time series has not the expected name: {OMEGA_ARAG_INPUT_TIME_SERIES}')


def collect_temperature_timeseries():
    '''Annual global mean near-surface air temperature (K), until YEAR_X.'''
    temperature_dir = TARGET_DIRS['temperature']
    ds_area = xr.open_dataset(temperature_dir / 'gfdl_esm2m_atmos_area.nc')
    area = ds_area.area.values
    tref_files = list((temperature_dir / TEMP_VAR).glob(f'{TEMP_VAR}_*.nc'))
    ds = xr.open_mfdataset(
        tref_files, decode_timedelta=True,
        decode_times=CFDatetimeCoder(use_cftime=True), join='outer',
        compat='no_conflicts')
    da = ds[TEMP_VAR]
    # Inaccurate computation (every month has the same weight), kept to be
    # consistent within all our simulations
    da = da.groupby('time.year').mean('time')
    da = da.where(da.year <= YEAR_X, drop=True)
    tref = da.values
    return np.nansum(tref*area, axis=(1, 2))/np.nansum(area)


def collect_omega_arag_timeseries():
    '''
    Annual mean aragonite saturation state (dimensionless), until YEAR_X.

    The input is already annual. The mean is weighted with the area of the
    cells where both the input and the area are defined, because the
    input has more missing values than the area (observations used by the
    bias correction, regional masks).
    '''
    ds_area = xr.open_dataset(TARGET_DIRS['omega_arag'] / 'grid_OceanSODA.nc')
    area = ds_area.area.values
    print('Input omega_arag time series:', OMEGA_ARAG_INPUT_DIR / OMEGA_ARAG_INPUT_TIME_SERIES)
    ds = xr.open_dataset(OMEGA_ARAG_INPUT_DIR / OMEGA_ARAG_INPUT_TIME_SERIES)
    da = ds[OMEGA_ARAG_VAR]
    da = da.where(da['time'].dt.year <= YEAR_X, drop=True)
    omega_arag = da.values

    mask_area = np.where(np.isnan(omega_arag), np.nan, area)
    mask_omega_arag = np.where(np.isnan(area), np.nan, omega_arag)
    weighted_omega_arag_sum = np.nansum(mask_omega_arag * mask_area, axis=(1, 2))
    area_sum = np.nansum(mask_area, axis=(1, 2))
    return weighted_omega_arag_sum / area_sum


def collect_ff_emission_timeseries_from_2026():
    '''Fossil fuel emissions (Pg C / yr) from 2026 on, as passed to the model.'''
    try:
        df = pd.read_csv(SCRATCH_SIMULATION_DIR / 'ff_emission.csv', index_col=0)
        return df.loc[2026:, 'ff_emission'].dropna().values
    except FileNotFoundError:
        print(
            SCRATCH_SIMULATION_DIR / 'ff_emission.csv', 'doesn\'t exist. '
            'Only emission until 2025 are available.')
        return []


def collect_atmc_timeseries():
    '''
    Atmospheric carbon content simulated by the model (Pg C), from 2026 on.

    The column prefilled by aera.get_base_df() holds the ensemble mean of
    the historical members (1861-2025). From 2026 on the running simulation
    writes its own {year}/atmos_scalar.nc, which is used instead.

    Returns a dict {year: atmospheric carbon content in Pg C}, empty if the
    simulation has not produced any atmos_scalar file yet.
    '''
    files = [
        (year, SCRATCH_SIMULATION_DIR / str(year) / 'atmos_scalar.nc')
        for year in range(2026, YEAR_X + 1)]
    files = [(year, f) for year, f in files if f.exists()]
    if not files:
        print(
            SCRATCH_SIMULATION_DIR, 'contains no {year}/atmos_scalar.nc '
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


#########################
# INPUT OF THE STOCKTAKE
#########################
df = aera.get_base_df()

temperature = collect_temperature_timeseries()
df.loc[1861:YEAR_X, 'temperature'] = temperature[:YEAR_X-1861+1]
omega_arag = collect_omega_arag_timeseries()
df.loc[1861:YEAR_X, 'omega_arag'] = omega_arag[:YEAR_X-1861+1]
ff_emission_from_2026 = collect_ff_emission_timeseries_from_2026()
df.loc[2026:2026+len(ff_emission_from_2026)-1, 'ff_emission'] = ff_emission_from_2026

# Overwrite the prefilled atmospheric carbon content with the simulation's
# own values wherever they exist
for year, value in collect_atmc_timeseries().items():
    df.loc[year, 'atmc_content'] = value
print('Atmospheric carbon content at Year X [Pg C]:', df.loc[YEAR_X, 'atmc_content'])

# Replace the Bern3D non-CO2 emissions with the ones of GFDL
df_non_co2_emis = pd.read_csv(NONCO2_EMISSION_FILE, sep='\t', header=None)
df_non_co2_emis.columns = ['year', 'data']
df.loc[df_non_co2_emis.year.min():df_non_co2_emis.year.max(), 'non_co2_emission'] = \
    df_non_co2_emis.data.tolist()

# Land and ocean carbon sinks (Pg C / yr), mean over the years
# YEAR_X-4 .. YEAR_X. They convert the atmospheric carbon growth rate of the
# omega_arag target back into CO2 emissions.
#
# With file_layout='year' (the layout of a running simulation, where all
# output of one simulated year sits in a directory named after that year)
# calculate_total_sink reads
#     {work_dir}/{year}/ocean_topaz_fluxes.nc
#     {work_dir}/{year}/ocean_month.nc        (ocean area)
#     {work_dir}/{year}/land_month.nc         (land data and area)
#     {work_dir}/{year}/atmos_month.nc        (land masks)
# At the first stocktake those files are not in the simulation directory,
# because the historical period was run elsewhere. Then the total sink is
# the residual of the carbon budget: whatever was emitted but did not stay
# in the atmosphere went into the land and the ocean.
try:
    total_sink, ocean_sink, land_sink = calculate_total_sink(
        str(SCRATCH_SIMULATION_DIR), current_year=YEAR_X+1, function='mean',
        period=STOCKTAKE_INTERVAL, file_layout='year')
except (FileNotFoundError, OSError) as err:
    print('Could not diagnose the sinks from the model output:', err)
    print('Falling back on the residual of the carbon budget.')
    emission = df['ff_emission'] + df['lu_emission']
    atmc_growth = df['atmc_content'].diff()
    residual = (emission - atmc_growth).loc[YEAR_X-STOCKTAKE_INTERVAL+1:YEAR_X]
    total_sink = float(residual.mean())
    # The residual gives no split between land and ocean. Use a 75 / 25
    # (ocean / land) partition, for reporting only: the stocktake only uses
    # the total.
    ocean_sink, land_sink = 0.75 * total_sink, 0.25 * total_sink

print(f'Land sink:  {land_sink:.4f} Pg C / yr')
print(f'Ocean sink: {ocean_sink:.4f} Pg C / yr')
print(f'Total sink: {total_sink:.4f} Pg C / yr')

if WRITE_FILES:
    # Input of the stocktake, to reproduce it later
    df.to_csv(SCRATCH_SIMULATION_DIR / f'input_df_{YEAR_X}.csv')
    with open(SCRATCH_SIMULATION_DIR / f'input_{YEAR_X}.dat', 'w') as f:
        f.write(
            f'Year X: {YEAR_X}\n'
            f'Model start year: {MODEL_START_YEAR}\n'
            f'Relative Target Temperature [K]: {REL_TEMP_TARGET}\n'
            f'Target Temperature Type: {TEMP_TARGET_TYPE_STR}\n'
            f'Absolute Target Omega Aragonite: {ABS_OMEGA_ARAG_TARGET}\n'
            f'Omega Aragonite input: {OMEGA_ARAG_INPUT_DIR / OMEGA_ARAG_INPUT_TIME_SERIES}\n'
            f'Atmospheric carbon content at Year X [Pg C]: '
            f'{df.loc[YEAR_X, "atmc_content"]}\n'
            f'Land sink [Pg C / yr]: {land_sink}\n'
            f'Ocean sink [Pg C / yr]: {ocean_sink}\n'
            f'Sink applied over [yr]: {SINK_N_YEARS}\n'
            f'Selected target: {SELECTED_TARGET or "most stringent"}\n'
            )

###########
# STOCKTAKE
###########
result = aera.get_adaptive_emissions_most_stringent(
    temperature_target_rel=REL_TEMP_TARGET,
    temperature_target_type=TEMP_TARGET_TYPE,
    omega_arag_target_abs=ABS_OMEGA_ARAG_TARGET,
    land_sink=land_sink,
    ocean_sink=ocean_sink,
    sink_n_years=SINK_N_YEARS,
    # Anchor the future pathway of the omega_arag target on the carbon
    # budget of the stocktake year, so that it starts from the emissions the
    # model is already running. Do NOT use 'long' here: it starts the
    # pathway from the average atmospheric growth of the last 31 years,
    # which lags the model by about 15 years and makes the emissions
    # oscillate by several Pg C / yr from one stocktake to the next.
    d_mode='budget',
    year_x=YEAR_X,
    model_start_year=MODEL_START_YEAR,
    df=df,
    temperature_meta_file=TARGET_DIRS['temperature'] / 'meta_data.nc',
    omega_arag_meta_file=TARGET_DIRS['omega_arag'] / 'meta_data.nc',
    combined_meta_file=SCRATCH_SIMULATION_DIR / 'combined_meta_data.nc',
    selected_target=SELECTED_TARGET,
    )
print('Selected target:', result.selected_target)
print(f'Calculated the following future emissions [Pg C / yr] ({result.selected_target}):')
print(result.s_ff_emission.loc[YEAR_X+1:YEAR_X+SINK_N_YEARS])


def write_emission_files(target_name, s_emission_future):
    '''
    Write the emission files of one target, as the run script of the target
    did: ff_emission.csv (fossil fuel emissions until YEAR_X+5, Pg C / yr),
    ff_emission_full_year_{YEAR_X}.csv (until the end of the curve; for
    omega_arag only until YEAR_X+SINK_N_YEARS, since the rest of its curve
    is a diagnostic atmospheric growth pathway, not emissions) and the
    emission file of the model.
    '''
    target_dir = TARGET_DIRS[target_name]
    s_emission = df['ff_emission'].copy()
    s_emission.loc[YEAR_X+1:] = np.nan
    s_emission.update(s_emission_future.iloc[:5])
    s_emission.name = 'ff_emission'
    s_emission.to_csv(target_dir / 'ff_emission.csv')

    s_emission_full = s_emission.copy()
    if target_name == 'omega_arag':
        s_emission_full.update(s_emission_future.loc[YEAR_X+1:YEAR_X+SINK_N_YEARS])
        s_emission_future.to_csv(target_dir / f'aera_pathway_diagnostic_year_{YEAR_X}.csv')
    else:
        s_emission_full.update(s_emission_future)
    s_emission_full.to_csv(target_dir / f'ff_emission_full_year_{YEAR_X}.csv')

    output_emission_file = EMISSION_FILES[target_name]
    output_emission_file.unlink(missing_ok=True)
    start_year = YEAR_X+1
    end_year = YEAR_X+5
    print('--------------------------------')
    print(f'The following emissions [Pg C / yr] of the {target_name} target '
          f'will be written to {output_emission_file}')
    print(f'Emission of year x ({YEAR_X}):', s_emission.loc[YEAR_X])
    print(f'Emissions of next 5 years ({start_year}-{end_year}):',
          s_emission.loc[start_year:end_year].values)
    print('--------------------------------')
    generate_emission.create_emission_file(
        start_year=start_year,
        end_year=end_year,
        year_emission_file=target_dir / 'emission_pattern_1Pg_1year.nc',
        output_file=output_emission_file,
        glb_em_prev=s_emission.loc[YEAR_X],
        glb_em=s_emission.loc[start_year:end_year].values,
        glb_em_next=s_emission_full.loc[end_year+1],
        overwrite=True,
        debug=False,
        area=None,
        )
    shutil.copy(output_emission_file, str(output_emission_file) + f'.year{YEAR_X}')
    return s_emission


def plot_timeseries(series, target_name, figname, ylabel, title,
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
    for plot_dir in (Path.home() / 'aera_plots', TARGET_DIRS[target_name] / 'plots'):
        plot_dir.mkdir(parents=True, exist_ok=True)
        fig.savefig(plot_dir / figname, dpi=300)
    plt.close(fig)


if WRITE_FILES:
    s_emission_by_target = {
        target_name: write_emission_files(target_name, s_emission_future)
        for target_name, s_emission_future in result.s_ff_emission_by_target.items()}

    # Pass the selected target's emissions to the model
    shutil.copy(EMISSION_FILES[result.selected_target],
                SCRATCH_SIMULATION_DIR / 'INPUT' / 'co2_emission.nc')
    shutil.copy(TARGET_DIRS[result.selected_target] / 'ff_emission.csv',
                SCRATCH_SIMULATION_DIR / 'ff_emission.csv')

    # Plots are not necessary: a failure (e.g. no matplotlib) only gives a warning
    try:
        temperature = df['temperature'].dropna()
        omega_arag = df['omega_arag'].dropna()
        atmc = df['atmc_content'].dropna()
        plot_timeseries(temperature, 'temperature', f'temperature_{YEAR_X}.png',
                        'Temperature (K)', f'Global mean temperature, stocktake {YEAR_X}')
        plot_timeseries(temperature.loc[YEAR_X-50:], 'temperature', f'temperature_{YEAR_X}_zoom.png',
                        'Temperature (K)', f'Global mean temperature, stocktake {YEAR_X}')
        plot_timeseries(omega_arag, 'omega_arag', f'omega_arag_{YEAR_X}.png',
                        'Ω_arag (1)', f'Aragonite saturation state, stocktake {YEAR_X}')
        plot_timeseries(omega_arag.loc[YEAR_X-50:], 'omega_arag', f'omega_arag_{YEAR_X}_zoom.png',
                        'Ω_arag (1)', f'Aragonite saturation state, stocktake {YEAR_X}')
        plot_timeseries(atmc, 'omega_arag', f'atmc_content_{YEAR_X}.png',
                        'Atmospheric carbon content (Pg C)',
                        f'Atmospheric carbon content, stocktake {YEAR_X}')
        # Omega_arag against the atmospheric carbon content, the relation along
        # which the remaining budget is extrapolated
        common_years = omega_arag.index.intersection(atmc.index)
        plot_timeseries(
            pd.Series(omega_arag.loc[common_years].values, index=atmc.loc[common_years].values),
            'omega_arag', f'omega_arag_vs_atmc_{YEAR_X}.png', 'Ω_arag (1)',
            f'Ω_arag against atmospheric carbon content, stocktake {YEAR_X} '
            f'(dashed: target)', xlabel='Atmospheric carbon content (Pg C)',
            horizontal_line=ABS_OMEGA_ARAG_TARGET)
        # The selected target last, so that ~/aera_plots shows its emissions
        for target_name in sorted(s_emission_by_target,
                                  key=lambda name: name == result.selected_target):
            s_emission = s_emission_by_target[target_name]
            selected = ' (selected)' if target_name == result.selected_target else ''
            title = f'Fossil fuel CO2 emissions, {target_name} target{selected}, stocktake {YEAR_X}'
            plot_timeseries(s_emission, target_name, f'emission_{YEAR_X}.pdf',
                            'Fossil fuel CO2 emissions (Pg C / yr)', title)
            plot_timeseries(s_emission.loc[YEAR_X-50:YEAR_X+5], target_name,
                            f'emission_{YEAR_X}_zoom.pdf',
                            'Fossil fuel CO2 emissions (Pg C / yr)', title)
    except Exception as err:
        print('WARNING: plots not produced:', repr(err))
