# Script to run AERA with acidification only target, driven by the
# atmospheric carbon content.
# Based on run_aera_oa.py; only the parts marked "ATMC" are new.

# Usage:
# $ python path/to/file/run_aera_oa_atmc.py SIMULATION_DIRECTORY STOCKTAKE_YEAR \
#       ABS_OMEGA_ARAG_TARGET OMEGA_ARAG_INPUT_TIME_SERIES WRITE_FILES

# Example:
# $ python AERA/run_aera_oa_atmc.py $(pwd) 2025 2.75 \
# OmegaA_mocsy_year_AERA3_T15_TYPE2_ENS1_186112-300012_rgrdOceanSODA_biasCorr.nc 1

# IMPORTANT - meta file migration:
# The emission curve parameters (ec_a, ec_b, ec_c, ec_d) stored in
# meta_data.nc now describe the ATMOSPHERIC CARBON GROWTH RATE, not the
# emissions. An existing meta_data.nc written by the emission-based AERA
# must be moved aside before the first run of this script, otherwise
# _calculate_previous_emission_slope silently feeds a meaningless
# previous slope into this stocktake. There is no error message.
#     mv $WRKDIR/AERA/meta_data.nc $WRKDIR/AERA/meta_data.nc.pre_atmc

from pathlib import Path
import shutil
import sys
import os
# We run the local copy of AERA
# Ensure to be on the right branch before executing this file
sys.path.insert(1, "/home/leyvraz/tools/aera_branches/AERA_2.0/aera/") # ML

import pandas as pd
import numpy as np
import xarray as xr
import cftime
from xarray.coding.times import CFDatetimeCoder

import aera
from aera.carbon_sinks import calculate_total_sink
import generate_emission


SCRATCH_SIMULATION_DIR = Path(sys.argv[1])
YEAR_X = int(sys.argv[2])

ABS_OMEGA_ARAG_TARGET = float(sys.argv[3])
OMEGA_ARAG_INPUT_TIME_SERIES = sys.argv[4] # ML
print('OMEGA_ARAG_INPUT_TIME_SERIES:  ', OMEGA_ARAG_INPUT_TIME_SERIES)

WRITE_FILES = True if int(sys.argv[5]) == 1 else False

if YEAR_X % 5 != 0:
    raise ValueError(
        f'YEAR_X is not valid ({YEAR_X})! Abort adaptive emission calculation. '
        'YEAR_X must be divisible by 5 (e.g. 2025, 2030, 2035).')


print('ADATPTIVE SCENARIO CALLED WITH THE FOLLOWING PARAMETERS:')
print('SCRATCH_SIMULATION_DIR:  ', SCRATCH_SIMULATION_DIR)
print('YEAR_X:  ', YEAR_X)
print('OMEGA_ARAG_TARGET:', ABS_OMEGA_ARAG_TARGET)

print('WRITE_FILES:  ', WRITE_FILES)

MODEL_START_YEAR = 1861

OMEGA_ARAG_VAR = 'OmegaA'

ADAPT_DIR = SCRATCH_SIMULATION_DIR / 'AERA'

# ATMC: number of years between two stocktakes, and the number of years
# over which the land and ocean sinks are added to the atmospheric carbon
# growth rate. One year more than the stocktake interval is needed
# because create_emission_file below asks for s_emission.loc[YEAR_X+6]
# as glb_em_next.
STOCKTAKE_INTERVAL = 5
SINK_N_YEARS = STOCKTAKE_INTERVAL + 1

# ATMC: conversion from the model's CO2 mixing ratio (rrvco2, in ppm) to
# an atmospheric carbon content in Pg C:
#   molar mass ratio C/air * ppm * mass of the atmosphere [kg] * kg->Pg
PPM_TO_PGC = 12.011 / 28.96440 * 1e-6 * 5.148e18 * 1e-12  # = 2.1276

if OMEGA_ARAG_INPUT_TIME_SERIES == 'AERA/OmegaA/OmegaA_mocsy_year_AERA3_T15_TYPE2_ENS1_186112-202512_rgrdOceanSODA_biasCorr.nc':
    OMEGA_ARAG_DIR = Path(SCRATCH_SIMULATION_DIR)
elif OMEGA_ARAG_INPUT_TIME_SERIES == 'OmegaA_mocsy_year_concat.nc':
    OMEGA_ARAG_DIR = Path(SCRATCH_SIMULATION_DIR / 'bias_correction_output')
else:
    print('OmegaA input time series has not the expected name.')


def collect_omegaA_timeseries(): # ML
    '''
    # Adjustments from collect_temp_timeseries():
    # Remove the yearly average (not needed because omegaA input data is already yearly averaged)
    # Select only data up to YEAR_X adjusted for cftime format
    # Adapt computation of the global mean to account for:
    #    1. 'omegaA' has more NaNs than 'area' due to missing data (imported from observation data, cf bias correction),
    #    2. masked 'omegaA' input when considering regional thresholds.
    '''

    ds_area = xr.open_dataset(ADAPT_DIR/'grid_OceanSODA.nc')
    area = ds_area.area.values
    print('Input OmegaA time series:', OMEGA_ARAG_DIR / OMEGA_ARAG_INPUT_TIME_SERIES)
    ds = xr.open_dataset(OMEGA_ARAG_DIR / OMEGA_ARAG_INPUT_TIME_SERIES) # ML
    da = ds[OMEGA_ARAG_VAR]
    da = da.where(da['time'].dt.year <= YEAR_X, drop=True) # ML
    omegaA = da.values

    mask_area   = np.where(np.isnan(omegaA), np.nan, area)
    mask_omegaA = np.where(np.isnan(area), np.nan, omegaA)

    weighted_omegaA_sum = np.nansum(mask_omegaA * mask_area, axis=(1, 2))
    area_sum = np.nansum(mask_area, axis=(1, 2))

    omegaA_timeseries = weighted_omegaA_sum / area_sum

    return omegaA_timeseries


def collect_ff_emission_timeseries_from_2026():
    '''
    Collect fossil-fuel emissions from 2026 onwards.
    '''
    try:
        df = pd.read_csv(ADAPT_DIR / 'ff_emission.csv', index_col=0)
        return df.loc[2026:, 'ff_emission'].dropna().values
    except FileNotFoundError:
        print(
            ADAPT_DIR / 'ff_emission.csv', 'doesn\'t exist. '
            'Only emission until 2025 are available.')
        return []


def collect_atmc_timeseries(): # ATMC
    '''
    Collect the atmospheric carbon content simulated by the model.

    The column prefilled by aera.get_base_df() holds the ensemble mean of
    the historical members (1861-2025), which is the best estimate for the
    period before the AERA takes over. From 2026 onwards the running
    simulation writes its own atmos_scalar files, and those are used
    instead: they are the single member that is actually being steered.

    Returns a dict {year: atmospheric carbon content in Pg C}, empty if
    the simulation has not produced any atmos_scalar file yet.
    '''
    # In a running simulation all output files of one simulated year live
    # together in a directory named after that year, so the file is
    #     {work_dir}/{year}/atmos_scalar.nc
    # rather than {work_dir}/atmos/atmos_scalar_{year}.nc.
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
        # atmos_scalar holds monthly values of one year: take the annual
        # mean, and drop the length-1 scalar_axis dimension.
        atmc[year] = float(
            np.asarray(ds.rrvco2.mean(dim='time').values).flatten()[0]
            * PPM_TO_PGC)
        ds.close()
    return atmc


# Get base dataframe
df = aera.get_base_df()
print(df)

OmegaA = collect_omegaA_timeseries()
df.loc[1861:YEAR_X, 'OmegaA'] = OmegaA[:YEAR_X-1861+1]
ff_emission_from_2026 = collect_ff_emission_timeseries_from_2026()
df.loc[2026:2026+len(ff_emission_from_2026)-1, 'ff_emission'] = ff_emission_from_2026[:YEAR_X-1861+1]

# ATMC: overwrite the prefilled atmospheric carbon content with the
# simulation's own values wherever they exist.
atmc_from_model = collect_atmc_timeseries()
for year, value in atmc_from_model.items():
    df.loc[year, 'atmc_content'] = value
print('Atmospheric carbon content at Year X [Pg C]:  ',
      df.loc[YEAR_X, 'atmc_content'])

######################################################
# REPLACE Bern3D non-CO2 data with the one from GFDL
######################################################

nonco2_gfdl_data_dir = Path(
    '/capstor/store/cscs/userlab/s1328/esm2m_simulation_files/aera_data')
nonco2_emis_gfdl_file = (
    nonco2_gfdl_data_dir / 'NONCO2_ANTHRO_HIS_RCP26_v2_CO2fe_EMISS_correct_cut.txt')

df_non_co2_emis = pd.read_csv(nonco2_emis_gfdl_file, sep='\t', header=None)
df_non_co2_emis.columns = ['year', 'data']
df.loc[df_non_co2_emis.year.min():df_non_co2_emis.year.max(), 'non_co2_emission'] = \
    df_non_co2_emis.data.tolist()

######################################################
# END REPLACE Bern3D non-CO2 data with the one from GFDL
######################################################

##############################################
# ATMC: DIAGNOSE THE LAND AND OCEAN CARBON SINKS
##############################################
# Mean annual sinks over the five years preceding the stocktake, in
# Pg C / yr. They convert the atmospheric carbon growth rate that the AERA
# calculates back into CO2 emissions.
#
# With file_layout='year' (the layout of a running simulation, where all
# output of one simulated year sits in a directory named after that year)
# calculate_total_sink reads
#     {work_dir}/{year}/ocean_topaz_fluxes.nc
#     {work_dir}/{year}/ocean_month.nc        (ocean area)
#     {work_dir}/{year}/land_month.nc         (land data and area)
#     {work_dir}/{year}/atmos_month.nc        (land masks)
# for the years YEAR_X-5 .. YEAR_X-1. Pass file_layout='component' instead
# when working on archived output, where the files are grouped by
# component and carry the year in their name.
#
# At the very first stocktake those files may not be present in the
# simulation directory yet, because the historical and pre-adaptive
# periods were run elsewhere. In that case we fall back on the carbon
# budget itself: whatever was emitted but did not stay in the atmosphere
# went into the land and the ocean.
try:
    total_sink, ocean_sink, land_sink = calculate_total_sink(
        str(SCRATCH_SIMULATION_DIR), current_year=YEAR_X+1, function='mean',
        period=STOCKTAKE_INTERVAL, file_layout='year')
except (FileNotFoundError, OSError) as err:
    print('Could not diagnose the sinks from the model output:', err)
    print('Falling back on the residual of the carbon budget.')
    _emis = df['ff_emission'] + df['lu_emission']
    _growth = df['atmc_content'].diff()
    _residual = (_emis - _growth).loc[YEAR_X-STOCKTAKE_INTERVAL+1:YEAR_X]
    total_sink = float(_residual.mean())
    # The residual gives no split between the two components. Use the
    # 75 / 25 partition diagnosed for this model, for reporting only:
    # nothing downstream depends on the split.
    ocean_sink, land_sink = 0.75 * total_sink, 0.25 * total_sink

print(f'Land sink:  {land_sink:.4f} Pg C / yr')
print(f'Ocean sink: {ocean_sink:.4f} Pg C / yr')
print(f'Total sink: {total_sink:.4f} Pg C / yr')

# Future ff emission curve (from the year after the stocktake to 5 years after the target has been reached)

s_emission_future = aera.get_adaptive_emissions(
    arag_target_abs=ABS_OMEGA_ARAG_TARGET,
    year_x=YEAR_X,
    model_start_year=MODEL_START_YEAR,
    df=df,
    meta_file=ADAPT_DIR/'meta_data.nc',
    land_sink=land_sink,          # ATMC
    ocean_sink=ocean_sink,        # ATMC
    sink_n_years=SINK_N_YEARS,    # ATMC
    # ATMC: anchor the future pathway on the carbon budget of the stocktake
    # year, so that it starts from the emissions the model is already
    # running. Do NOT use 'long' here: it starts the pathway from the
    # average atmospheric growth of the last 31 years, which lags the model
    # by about 15 years and makes the emissions oscillate by several
    # Pg C / yr from one stocktake to the next.
    d_mode='budget',              # ATMC
    )

print('Calculated the following future emissions:  ')
print(s_emission_future.loc[YEAR_X+1:YEAR_X+SINK_N_YEARS])

if WRITE_FILES:
    # Write two files which should help to reproduce the adaptive
    # scenario results later:
    # 1) Dataframe (as CSV) which is used to call get_adaptive_emissions
    #    (once the complete CSV once only the next 5 years)
    # 2) All other arguments of get_adaptive_emissions in text file

    s_emission = df['ff_emission']                     # Load input df ff emission time series
    s_emission.loc[YEAR_X+1:] = np.nan                 # Erease all data from current stocktake onwards and replace by NANs
    s_emission.update(s_emission_future.iloc[:5])      # Update emission time series with the 5 first elements of the newly generated ff emission time series
    s_emission.name = 'ff_emission'                    # Assign name to time series
    s_emission.to_csv(ADAPT_DIR/'ff_emission.csv') # Save ff emission time series with data from start up to 5 years after current stocktake

    # ATMC: only the first SINK_N_YEARS values of s_emission_future are
    # emissions. Beyond that the series is the sink-free atmospheric
    # growth pathway and is diagnostic only, so it must NOT be written
    # into a file that looks like an emission time series.
    s_emission_full = s_emission.copy()
    s_emission_full.update(
        s_emission_future.loc[YEAR_X+1:YEAR_X+SINK_N_YEARS])
    s_emission_full.to_csv(ADAPT_DIR/ f'ff_emission_full_year_{YEAR_X}.csv')
    # The remainder of the fitted curve is kept separately, clearly named.
    s_emission_future.to_csv(
        ADAPT_DIR/ f'aera_pathway_diagnostic_year_{YEAR_X}.csv')

    with open(ADAPT_DIR/ f'input_{YEAR_X}.dat', 'w') as f:
        f.write(
            f'Year X: {YEAR_X}\n'
            f'Absolute Target Omega Aragonite: {ABS_OMEGA_ARAG_TARGET}\n'
            f'Model start year: {MODEL_START_YEAR}\n'
            f'Atmospheric carbon content at Year X [Pg C]: '
            f'{df.loc[YEAR_X, "atmc_content"]}\n'      # ATMC
            f'Land sink [Pg C / yr]: {land_sink}\n'    # ATMC
            f'Ocean sink [Pg C / yr]: {ocean_sink}\n'  # ATMC
            f'Sink applied over [yr]: {SINK_N_YEARS}\n'  # ATMC
            f'\nCode:\n'
            )
    df.to_csv(ADAPT_DIR / f'input_df_{YEAR_X}.csv')

    # Write to Netcdf Emission File
    year_emission_file = (
        ADAPT_DIR / 'emission_pattern_1Pg_1year.nc')
    output_emission_file = SCRATCH_SIMULATION_DIR / 'INPUT/co2_emission.nc'
    try:
        output_emission_file.unlink()
    except FileNotFoundError:
        pass
    start_year = YEAR_X+1
    end_year = YEAR_X+5
    print('--------------------------------')
    print(f'The following emissions will be written in  {output_emission_file}')
    print(f'Emission of year x ({YEAR_X}):  ', s_emission.loc[YEAR_X])
    print(
        f'Emissions of next 5 years ({start_year}-{end_year}):',
        s_emission.loc[start_year:end_year].values)
    print('--------------------------------')
    generate_emission.create_emission_file(
        start_year=start_year,
        end_year=end_year,
        year_emission_file=year_emission_file,
        output_file=output_emission_file,
        glb_em_prev=s_emission.loc[YEAR_X],                  # Emissions previous stocktake
        glb_em=s_emission.loc[start_year:end_year].values,   # Emissions 5 years after stocktake
        # ATMC: taken from s_emission_full, because s_emission only holds
        # the first five years and this needs YEAR_X+6.
        glb_em_next=s_emission_full.loc[end_year+1],
        overwrite=True,
        debug=False,
        area=None,
        )
    shutil.copy(
        output_emission_file, str(output_emission_file) + f'.year{YEAR_X}')

    # Produce plots of aragonite saturation state and emission curve
    # Since the plots are not neccessary ignore fails and put code into
    # try except block.
    try:
        import matplotlib.pyplot as plt
        plot_dir1 = Path.home() / 'aera_plots'
        plot_dir1.mkdir(parents=True, exist_ok=True)
        plot_dir2 = ADAPT_DIR / 'plots'
        plot_dir2.mkdir(parents=True, exist_ok=True)

        # OmegaA plot
        omegaA = df['OmegaA'].dropna()

        fig, ax = plt.subplots()
        x = omegaA.index.values
        y = omegaA.values
        ax.plot(x, y)
        ax.set_xlabel('Year')
        ax.set_ylabel('OmegaA [ ]')
        figname = f'OmegaA_{YEAR_X}.png'
        fig.savefig(plot_dir1 / figname, dpi=300)
        fig.savefig(plot_dir2 / figname, dpi=300)

        fig, ax = plt.subplots()
        x = omegaA.loc[YEAR_X-50:].index.values
        y = omegaA.loc[YEAR_X-50:].values
        ax.plot(x, y)
        ax.set_xlabel('Year')
        ax.set_ylabel('OmegaA [ ]')
        figname = f'OmegaA_{YEAR_X}_zoom.png'
        fig.savefig(plot_dir1 / figname, dpi=300)
        fig.savefig(plot_dir2 / figname, dpi=300)

        # ATMC: atmospheric carbon content plot
        atmc = df['atmc_content'].dropna()
        fig, ax = plt.subplots()
        ax.plot(atmc.index.values, atmc.values)
        ax.set_xlabel('Year')
        ax.set_ylabel('Atmospheric carbon content [Pg C]')
        figname = f'atmc_content_{YEAR_X}.png'
        fig.savefig(plot_dir1 / figname, dpi=300)
        fig.savefig(plot_dir2 / figname, dpi=300)

        # ATMC: OmegaA against atmospheric carbon content, the relation
        # the remaining budget is extrapolated along.
        common = omegaA.index.intersection(atmc.index)
        fig, ax = plt.subplots()
        ax.plot(atmc.loc[common].values, omegaA.loc[common].values)
        ax.axhline(ABS_OMEGA_ARAG_TARGET, ls='--', color='k', lw=0.8)
        ax.set_xlabel('Atmospheric carbon content [Pg C]')
        ax.set_ylabel('OmegaA [ ]')
        figname = f'OmegaA_vs_atmc_{YEAR_X}.png'
        fig.savefig(plot_dir1 / figname, dpi=300)
        fig.savefig(plot_dir2 / figname, dpi=300)

        # Emission plot

        fig, ax = plt.subplots()
        x = s_emission.index.values
        y = s_emission.values
        ax.plot(x, y)
        figname = f'emission_{YEAR_X}.pdf'
        fig.savefig(plot_dir1 / figname)
        fig.savefig(plot_dir2 / figname)

        fig, ax = plt.subplots()
        x = s_emission.loc[YEAR_X-50:YEAR_X+5].index.values
        y = s_emission.loc[YEAR_X-50:YEAR_X+5].values
        ax.plot(x, y)
        figname = f'emission_{YEAR_X}_zoom.pdf'
        fig.savefig(plot_dir1 / figname)
        fig.savefig(plot_dir2 / figname)
    except:
        raise
