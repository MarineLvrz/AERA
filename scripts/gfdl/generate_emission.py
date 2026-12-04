"""Scale a CO2 emission file linear towards X global CO2 emission."""

import datetime

import numpy as np
from netCDF4 import Dataset
import cftime


CO2_VAR_NAME = 'co2_emissions_ff'


def _get_ncvar_time_value(dt, time_ref_year=0):
    if np.abs(time_ref_year) > 2:
        raise ValueError
    jan_2006 = 732692 - (time_ref_year * 365)
    dt_jan_2006 = datetime.datetime(2006, 1, 15)
    ddays = (dt - dt_jan_2006).days
    value = jan_2006 + ddays
    return value


def multiply_seconds_per_month(x):
    """Multiply monthly data with the number of seconds per month.

    x (np.array): N-dimensional array that contains monthly data.
        Time must be the first dimension.

    """
    days_per_month = np.array([31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31])
    seconds_per_day = 24 * 3600
    if len(x.shape) > 1:
        res = np.array(
            [x[i,:] * days_per_month[np.remainder(i, 12)] *
                seconds_per_day for i in range(x.shape[0])])
    else:
        res = np.array(
            [x[i] * days_per_month[np.remainder(i, 12)] *
                seconds_per_day for i in range(x.shape[0])])
    return res


def get_rescaled_dim_rootgrp(rootgrp_ref, rootgrp_new, dimname_dimsize_dict):
    """Based on reference (netcdf4) rootgrp rescale dimensions."""
    dim_size_dict = {
        name: dim.size for name, dim in rootgrp_ref.dimensions.items()}
    dim_size_dict.update(dimname_dimsize_dict)
    for name, dim in rootgrp_ref.dimensions.items():
        rootgrp_new.createDimension(name, dim_size_dict[name])
    return rootgrp_new


def slice_rootgrp(
        rootgrp_ref, rootgrp_new, varname_indecies_dict):
    """Slice all variables of reference (netcdf4) rootgrp."""
    for var_name, var in rootgrp_ref.variables.items():
        var_data = np.array(var[:])
        for dim in var.dimensions:
            if dim in varname_indecies_dict.keys():
                var_data = var_data.take(
                    indices=varname_indecies_dict[dim],
                    axis=var.dimensions.index(dim))
        fill_value = var.getncattr('_FillValue')
        var_new = rootgrp_new.createVariable(
            var_name, var.datatype, var.dimensions,
            fill_value=fill_value)
        var_new[:] = var_data
        for ncattr in var.ncattrs():
            if 'FillValue' in ncattr:
                continue
            var_new.setncattr(ncattr, var.getncattr(ncattr))
    return rootgrp_new


def scale_variable(rootgrp, var_name, slice_factor_list):
    """Scale (multiply by factor) values of certain variables.

    Args:
        rootgrp (netcdf4.Dataset):
        var_name (str): Name of variable which should be scaled.
        indecies (array-like): Array of indecies.
        factors (array-like): Factors to scale variable values.

    Returns:
        rootgrp

    """
    for slic, factor in slice_factor_list:
        rootgrp[var_name][slic] *= factor
    return rootgrp


def _calculate_yearly_emission(
        emission, start_idx_full_year, end_idx_full_year, area):
    """Calculate total yearly emission from 3D emission data.

    Args:
        emission (np.array): 3D (time, x, y) emission data.
            This must be monthly mean values. The spatial
            dimension must be the same as the shape of area (
            in order to spatially integrate the emissions).
            No missing data is allowed (also no missing month).
            Emission data must have the following dimensions:
            C kg / sec / area. Area is a placeholder for any
            areal units (it must be the same as the areal units
            of `area`).
        start_idx_full_year (int): Index of first January which
            is part of a full year.
        end_idx_full_year (int): Index of last December which
            is part of a full year.
        area (np.arrya): Area of the grid which the emission
            data is defined on. Must have the same shape as
            emission.shape[1:].

    Returns:
        yearly_sum (np.array): Timeseries containing the
            total yearly emissions.

    """
    data = emission[start_idx_full_year:end_idx_full_year]
    data_area_sum = (data * area).sum(axis=(1,2))
    data_total_sum = multiply_seconds_per_month(data_area_sum)

    print(data_total_sum.shape)

    idxs = np.arange(12, data_total_sum.size, 12)
    yearly_split = np.array(np.split(data_total_sum, idxs, axis=0))

    print(yearly_split.shape)

    emission_yearly_sum = yearly_split.sum(axis=1)
    return emission_yearly_sum


def create_emission_file(
        start_year, end_year, year_emission_file, output_file,
        glb_em_prev, glb_em, glb_em_next=None, overwrite=False,
        debug=False, area=None,
        ):
    """Create monthly fossil fuel emission file (lat, lon, time)
    from a timeseries of emissions and a monthly emission pattern of
    a single year (lat, lon, time[12]).

    Args:
    start_year (int): Start year for the emission file.
    end_year (int): End year for the emission file.
    year_emission_file (str or pathlib.Path): NetCDF file containing
        a monthly fossil fuel emission pattern (lat lon). The file
        must contain such a 2D fossil fuel emission pattern for each
        month of the year. The data must be normalized to a
        total emission of 1Pg emission per year.
    output_file (str or pathlib.Path): Path where the resulting
        3D fossil fuel file should be stored.
    glb_em_prev (float): Global emission in the year before
        `start_year`.
    glb_em (list[float]): List of global emission for the years
        between `start_year` and `end_year`.
    glb_em_next (float): Global emission in the year after
        `end_year`. Optional. If not provided glb_em_prev is
        set to glb_em[-1].
    overwrite (bool): Flag that specifies whether the output file
        should be overwritten if it already exists.
    debug (bool): Flag that specifies whether calculated
        emissions should be checked (debugged).
        If True, the argument `area` must be provided.
    area (np.array): 2D array of grid cell areas. Used to
        integrated the emissions.

    """
    if output_file.exists():
        if overwrite:
            output_file.unlink()
        else:
            raise ValueError(
                'Warning: output file already exists. '
                'Either delete it manually or set overwrite=True')

    nyears = (end_year - start_year) + 1
    year_month_tuples = [
        (y, m) for y in range(start_year, end_year+1) for m in range(1, 13)]
    year_month_tuples_extended = (
        [(start_year-1, 12)] + year_month_tuples + [(end_year+1, 1)])
    month_day_dict = {i: (16 if i != 2 else 15) for i in range(1, 13)}
    month_hour_dict = {
        i: (12 if i in [1, 3, 5, 7, 8, 10, 12] else 0) for i in range(1, 13)}
    time_datetimes = [
        datetime.datetime(y, m, 15) for y, m in year_month_tuples]
    time1_datetimes = [
        cftime.DatetimeNoLeap(y, m, month_day_dict[m], month_hour_dict[m])
        for y, m in year_month_tuples_extended]
    time_values = [_get_ncvar_time_value(d) for d in  time_datetimes]
    time1_values = cftime.date2num(
        time1_datetimes, units='DAYS since 0001-01-01 00:00:00')
    # Diff between mid Jan to mid Feb, mid Feb to mid March, ...,
    # mid Dec to mid Jan
    diffs = np.diff(time1_values[1:14])
    diffs = diffs.take(indices=[10, 11] + list(range(0, 12))*nyears + [0])
    time1_bnds_values = [
            (time1_values[i]-(diffs[i]/2), time1_values[i]+(diffs[i+1]/2))
            for i in range(len(time1_values))
        ]

    rootgrp_year = Dataset(year_emission_file, "r")
    if debug:
        data_in = rootgrp_year[CO2_VAR_NAME][:]
    rootgrp_out = Dataset(
        output_file, "w", format=rootgrp_year.data_model)
    rootgrp_out = get_rescaled_dim_rootgrp(
        rootgrp_year, rootgrp_out, {'time': 12*nyears, 'time1': None})
    rootgrp_out = slice_rootgrp(
        rootgrp_year,
        rootgrp_out,
        {
            'time': list(range(12))*nyears,
            'time1': [11] + list(range(12))*nyears + [0],
            },
        )
    rootgrp_out['time'][:] = time_values
    rootgrp_out['time1'][:] = time1_values
    rootgrp_out['time1_bnds'][:] = time1_bnds_values

    slices = (
        [np.s_[:1, :, :]] +
        [np.s_[1+12*i:1+12*(i+1), :, :] for i in range(0, nyears)] +
        [np.s_[1+12*nyears:, :, :]])

    if glb_em_next is None:
        glb_em_next = glb_em[-1]
    factors = [float(glb_em_prev)] + list(glb_em) + [float(glb_em_next)]
    print('Emission scalings for first, last, and all timesteps in between:')
    print('-> First timestep: ', factors[0])
    print('-> Every 12 timesteps inbetween: ', factors[1:-1])
    print('-> Last timestep: ', factors[-1])
    scale_variable(rootgrp_out, CO2_VAR_NAME, list(zip(slices, factors)))

    if debug:
        if area is None:
            raise ValueError(
                'If debug==True, the argument `area` must be provided')
        data_out = rootgrp_out[CO2_VAR_NAME][:]
        print(f'data_in.shape: {data_in.shape}')
        print('Yearly emissions (in): ', _calculate_yearly_emission(data_in, 0, 13, area)/1e12)

        print(f'data_out.shape: {data_out.shape}')
        print('Yearly emissions (out): ', _calculate_yearly_emission(data_out, 1, -1, area)/1e12)

    rootgrp_year.close()
    rootgrp_out.close()
