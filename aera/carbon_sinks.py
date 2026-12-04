"""
This module provides classes and functions to compute CO2 sink terms from ocean and land components
based on model output data.

Author: Urs Hofmann Elizondo, urs.hofmannelizondo@unibe.ch
Date: 08 July 2026
"""

from abc import ABC, abstractmethod
from typing import Callable, Optional
from dataclasses import dataclass

import numpy as np
import xarray as xr
from xarray.coding.times import CFDatetimeCoder

@dataclass
class FluxConfig:
    """Configuration for model-specific flux computation"""
    component_dir: str  # e.g., "ocean_topaz" or "land"
    area_dir: str       # e.g., "ocean" or "atmos"
    area_file: str      # e.g., "ocean_month" or "land_month"
    area_var: str       # e.g., "area_t" or "area"
    # Not used by any sink; LandSink has its own numeric time_conversion. # UHE
    time_conversion: str = "monthly"  # "monthly", "yearly", "seconds"
    mask_dir: Optional[str] = None
    mask_vars: Optional[dict] = None  # e.g., {'land': 'land_mask', 'lake': 'frac_lake'}

class CO2SinkTerms(ABC):
    """Base class for extracting CO2 ocean and land sink terms

    This class handles generic operations (file I/O, integration).
    Subclasses implement model-specific flux computation.
    """

    def __init__(self, work_dir: str, years: list[int],
                 data_file_pattern: str, config: FluxConfig,
                 latitude_var: str = "lat", longitude_var: str = "lon",
                 time_var: str = "time", function: str = "mean",
                 file_layout: str = "year") -> None:

        self.work_dir = work_dir
        self.years = years if isinstance(years, list) else [years]
        self.data_file_pattern = data_file_pattern
        self.config = config

        self.lat_var = latitude_var
        self.lon_var = longitude_var
        self.time_var = time_var

        assert function.lower() in ("mean", "sum"), "Function must be either mean or sum"
        self.mean = function.lower() == "mean"

        assert file_layout.lower() in ("component", "year"), (
            "file_layout must be either 'component' or 'year'")
        self.file_layout = file_layout.lower()

    def _build_path(self, subdir: str, name: str, year: int) -> str:
        """
        Build the path of a model output file.

        Two directory layouts are supported: # UHE

        - "year" (default): the layout of a running simulation, where all
          files of one simulated year live together in a directory named
          after that year,
              {work_dir}/{year}/{name}.nc
        - "component": the archived layout, where files are grouped by
          model component and carry the year in their name,
              {work_dir}/{subdir}/{name}_{year}.nc

        Args:
            subdir: Component directory, only used by the "component"
                layout.
            name: File name without the year and the extension.
            year: Simulated year.

        Returns:
            Path of the file as a string.
        """
        if self.file_layout == "year":
            return f"{self.work_dir}/{year}/{name}.nc"
        return f"{self.work_dir}/{subdir}/{name}_{year}.nc"

    @abstractmethod
    def compute_flux_field(self, ds_data: xr.Dataset, area: xr.DataArray) -> xr.DataArray:
        """Compute flux in kg C per grid cell per time step

        This part is model-specific, depending on the following:
        - Variable extraction and combination
        - Unit conversions
        - Masking

        Args:
            ds_data: Dataset with flux variables
            area: Grid cell area

        Returns:
            DataArray with flux in kg C per grid cell per time step
        """

    def _load_data(self) -> xr.Dataset:
        """Generic data loading"""
        data_files = [
            self._build_path(
                self.config.component_dir, self.data_file_pattern, year)
            for year in self.years
        ]
        return xr.open_mfdataset(
            data_files,
            decode_times=CFDatetimeCoder(use_cftime=True),
            decode_timedelta=False,
        )

    def _load_area(self) -> xr.DataArray:
        """Generic area loading"""
        area_files = [
            self._build_path(
                self.config.area_dir, self.config.area_file, year)
            for year in self.years
        ]
        ds_area = xr.open_mfdataset(
            area_files,
            decode_times=CFDatetimeCoder(use_cftime=True),
            decode_timedelta=False,
        )
        return ds_area[self.config.area_var]

    def compute_component_term(self) -> float:
        """
        Generic workflow:
        1. load data
        2. compute flux
        3. integrate
        """

        ds_data = self._load_data()
        area = self._load_area()
        flux_field = self.compute_flux_field(ds_data, area)
        return self.compute_total_sink(flux_field)

    def compute_total_sink(self, field: xr.DataArray) -> float:
        """
        Generic integration over space and time

        Args:
            field: DataArray with flux in kg C per grid cell per time step

        Returns:
            With function='mean': mean annual sink over the selected
            years, in Pg C / yr. With function='sum': total sink over the
            selected period, in Pg C. # UHE
        """

        # 'mean': sum each year (kg C / yr), then average over the years;
        # 'sum': total over the whole period (kg C)
        if self.mean:
            sink_term = field.groupby("time.year").sum(
                dim=self.time_var).sum(dim=(self.lat_var, self.lon_var)).mean(dim="year")
        else:
            sink_term = field.sum(dim=(self.time_var, self.lat_var, self.lon_var))

        # kg C -> Pg C
        sink_term_pgC = sink_term*1e-12

        return float(sink_term_pgC.compute().values)


class OceanSink(CO2SinkTerms):
    """ Ocean sink class to extract ocean sink term over a given period """

    def __init__(self, flux_var: str, unit_conversion: float = 1.0, **kwargs):
        """
        Args:
            flux_var: Name of ocean CO2 flux variable
            unit_conversion: Factor to convert to kg C m-2 s-1
                            For GFDL-ESM2M 12.01/1000 for mol C m-2 s-1
        """
        super().__init__(**kwargs)
        self.flux_var = flux_var
        self.unit_conversion = unit_conversion

    def compute_flux_field(self, ds_data: xr.Dataset, area: xr.DataArray) -> xr.DataArray:
        """
        Convert ocean flux to kg C per grid cell per month

        Args:
            ds_data: Dataset with ocean flux variable
            area: Grid cell area

        Returns:
            DataArray with flux in kg C per grid cell per month
        """
        flux = ds_data[self.flux_var] * self.unit_conversion  # kg C m-2 s-1
        seconds_per_month = flux.time.dt.days_in_month * 24 * 3600
        return flux * area * seconds_per_month


class LandSink(CO2SinkTerms):
    """ Land sink class to extract land sink term over a given period """

    def __init__(self, flux_formula: Callable[[xr.Dataset], xr.DataArray],
                 time_conversion: float = 1/(365*24*3600),
                 mask_file_dir: str = "atmos",
                 mask_file_pattern: str | None = None,
                 **kwargs):
        """
        Args:
            flux_formula: Function that takes Dataset and returns flux in kg C m-2 time-1
            time_conversion: Factor to convert the result of flux_formula
                to per second. The default, 1/(365*24*3600), assumes that
                the land fluxes are given per year. # UHE
            mask_file_dir: Directory containing mask file
            mask_file_pattern: Pattern for mask file name
        """
        super().__init__(**kwargs)
        self.flux_formula = flux_formula
        self.time_conversion = time_conversion
        self.mask_file_dir = mask_file_dir
        self.mask_file_pattern = mask_file_pattern or kwargs.get('data_file_pattern')

    def compute_flux_field(self, ds_data: xr.Dataset, area: xr.DataArray) -> xr.DataArray:
        """
        Compute land flux using custom formula and masking

        Args:
            ds_data: Dataset with land flux variables
            area: Grid cell area

        Returns:
            DataArray with flux in kg C per grid cell per time step
        """

        # Apply user-defined formula
        flux = self.flux_formula(ds_data) * self.time_conversion  # kg C m-2 s-1

        # Apply masks if config specifies them
        if self.config.mask_vars:
            mask_file = self._build_path(
                self.mask_file_dir, self.mask_file_pattern, self.years[0])
            ds_mask = xr.open_dataset(
                mask_file,
                decode_times=CFDatetimeCoder(use_cftime=True),
                decode_timedelta=False,
            )

            # Apply land fraction
            if 'land' in self.config.mask_vars:
                area = area * ds_mask[self.config.mask_vars['land']].fillna(0)

            # Subtract lake and glacier fractions
            for mask_type in ['lake', 'glacier']:
                if mask_type in self.config.mask_vars:
                    var_name = self.config.mask_vars[mask_type]
                    if var_name in ds_data:
                        area = area * (1 - ds_data[var_name].fillna(0))

        seconds_per_month = flux.time.dt.days_in_month * 24 * 3600
        return flux * area * seconds_per_month

def calculate_total_sink(work_dir: str, current_year: int, function: str = 'mean',
                         period: int = 5,
                         file_layout: str = 'year') -> tuple[float, float, float]:
    """
    Calculate the total CO2 sink from the ocean and land components over
    the `period` years before `current_year`, i.e. from
    current_year - period to current_year - 1. # UHE

    Args:
        work_dir: Directory containing model output data
        current_year: The year for which to calculate the sink (not
            included in the averaging period)
        function: 'mean' or 'sum' to determine how to aggregate over time
        period: Number of years to consider for the sink calculation (default is 5)
        file_layout: Directory layout of the model output, either 'year'
            (a running simulation, {work_dir}/{year}/ocean_topaz_fluxes.nc)
            or 'component' (the archived layout,
            {work_dir}/ocean_topaz/ocean_topaz_fluxes_{year}.nc).
            Default is 'year'. # UHE

    Returns:
        A tuple containing:
        - total_sink: Total CO2 sink (ocean + land)
        - ocean_sink: Ocean CO2 sink
        - land_sink: Land CO2 sink
        in Pg C / yr for function='mean', in Pg C for function='sum'. # UHE

    Note:
        This function assumes that the model output files are named according to the pattern:
        - Ocean: "ocean_topaz_fluxes.nc"
        - Land: "land_month.nc"
        (with the year appended to the name instead when file_layout is
        'component'). For other models, the file patterns and variable
        names may need to be adjusted in the respective configuration.
    """

    # get the past `period` years of data for the sink calculation
    if period < 1:
        raise ValueError(f'period must be at least 1 year, got {period}') # UHE
    years = np.arange(current_year - period, current_year).tolist()

    # Ocean configuration
    ocean_config = FluxConfig(
        component_dir="ocean_topaz",
        area_dir="ocean",
        area_var="area_t",
        area_file="ocean_month"
    )

    ocean_term = OceanSink(
        work_dir=work_dir,
        years=years,
        data_file_pattern="ocean_topaz_fluxes",
        config=ocean_config,
        flux_var="dic_stf",
        unit_conversion=12.01/1000.0,  # mol C → kg C
        latitude_var="yt_ocean",
        longitude_var="xt_ocean",
        time_var="time",
        function=function,
        file_layout=file_layout
    )

    # Land configuration with custom formula
    land_config = FluxConfig(
        component_dir="land",
        area_dir="land",
        area_var="area",
        area_file="land_month",
        mask_vars={'land': 'land_mask', 'lake': 'frac_lake', 'glacier': 'frac_glac'}
    )

    # define the custom land flux formula
    def land_flux_formula(ds):
        """Model-specific land flux calculation"""
        return (
            ds.nep.fillna(0)
            - ds.csmoke_rate.fillna(0)
            - ds.cleared_harv_rate.fillna(0)
            - ds.crop_harv_rate.fillna(0)
            - ds.past_harv_rate.fillna(0)
            - ds.wood_fast_harv_rate.fillna(0)
            - ds.wood_med_harv_rate.fillna(0)
            - ds.wood_slow_harv_rate.fillna(0)
        )

    land_term = LandSink(
        work_dir=work_dir,
        years=years,
        data_file_pattern="land_month",
        config=land_config,
        flux_formula=land_flux_formula,
        latitude_var="lat",
        longitude_var="lon",
        function=function,
        mask_file_pattern="atmos_month",
        file_layout=file_layout
    )

    ocean_sink = ocean_term.compute_component_term()
    land_sink = land_term.compute_component_term()

    return ocean_sink + land_sink, ocean_sink, land_sink
