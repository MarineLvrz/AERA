# Adaptive Emission Reduction Approach (AERA)

This module implements the AERA algorithm developed
by Terhaar et al. (2022)
(https://www.nature.com/articles/s41558-022-01537-9),
i.e. an algorithm to iteratively calculate fossil fuel CO2 emissions
(every 5 years) which stabilise a model at a chosen target. Two targets
are available:

- **temperature**: a global mean surface temperature target, as in
  Terhaar et al. (2022);
- **omega_arag**: an aragonite saturation state target (ocean
  acidification).

## Overview of the algorithm
At every stocktake (year X, every 5 years):

1. Separate the anthropogenic signal of the target variable from natural
   variability with an extrapolated 31-year running mean.
2. Estimate the sensitivity of the target variable to carbon from the
   historical simulation, and from it the remaining budget until the
   target is reached:
   - temperature: the transient climate response to cumulative CO2-fe
     emissions (TCRE), giving a remaining CO2-fe *emission* budget;
   - omega_arag: the sensitivity of the aragonite saturation state to the
     atmospheric carbon content, giving a remaining *atmospheric* carbon
     budget.
3. Distribute the remaining budget on the future years with a smooth cubic
   pathway that continues the current carbon flux and integrates to the
   budget:
   - temperature: the total CO2-fe emissions (fossil fuel + land use +
     non-CO2);
   - omega_arag: the atmospheric carbon growth rate, to which the land and
     ocean sinks diagnosed from the model are added back.
4. Return the annual fossil fuel emissions of the following years, by
   subtracting the prescribed land use (and, for temperature, non-CO2)
   emissions.

## Requirements
Python >= 3.10 with numpy, pandas, xarray, netCDF4 and dask.

## Installation
1. Clone the repository from the group GitLab
   ```
   git clone git@gitlab.climate.unibe.ch:ocean_modelling/aera.git
   ```
   (The original implementation of Terhaar et al. (2022) is at
   https://github.com/Jete90/AERA.)
2. Install the module into your Python environment
   ```
   cd aera
   pip install .
   ```

## Executing the AERA algorithm
At every stocktake, a run script
1. gets a template dataframe from `aera.get_base_df()`,
2. fills it with the model output until year X,
3. calls `aera.get_adaptive_emissions(...)`,
4. writes the first five years of the returned fossil fuel emissions into
   the emission file of the model.

### `aera.get_base_df()`
Returns a pandas.DataFrame indexed by year (1751–2499), prefilled with the
data of the `aera/data` directory (see [aera/data/README.md](aera/data/README.md)):

| Column | Content | Units | Prefilled | Must be filled by the run script |
|---|---|---|---|---|
| `non_co2_emission` | non-CO2 emissions in CO2-fe | Pg C / yr | SSP1-2.6, 1850–2499 | only to use model-specific data |
| `lu_emission` | land use CO2 emissions | Pg C / yr | Bern3D scaled to GCP 2025, 1850–2499 | only to use model-specific data |
| `ff_emission` | fossil fuel CO2 emissions | Pg C / yr | GCP 2025, until 2025 | the emissions AERA returned for 2026 until year X |
| `temperature` | global mean surface temperature | K | – | temperature target: model start year until year X |
| `omega_arag` | aragonite saturation state | 1 | – | omega_arag target: model start year until year X |
| `atmc_content` | atmospheric carbon content | Pg C | ensemble estimate 1861–2025 | omega_arag target: overwrite with the model's values until year X |

### `aera.get_adaptive_emissions(...)`
All arguments are keyword arguments. The target is chosen by the
arguments that are passed; see the docstrings of
`aera.get_adaptive_emissions`, `aera.TemperatureTarget` and
`aera.OmegaAragTarget` for all options.

Temperature target:
```python
import aera

df = aera.get_base_df()
df.loc[1861:year_x, 'temperature'] = temperature_model      # K
df.loc[2026:year_x, 'ff_emission'] = ff_emission_from_aera  # Pg C / yr

s_ff_emission = aera.get_adaptive_emissions(
    temperature_target_rel=2.0,     # K above the reference period
    temperature_target_type=2,      # 2: relative to model_start_year-1900
    year_x=year_x,
    model_start_year=1861,
    df=df,
    meta_file='AERA_TEMPERATURE/meta_data.nc',
)
```

Aragonite saturation state target:
```python
import aera
from aera.carbon_sinks import calculate_total_sink

df = aera.get_base_df()
df.loc[1861:year_x, 'omega_arag'] = omega_arag_model        # dimensionless
df.loc[1861:year_x, 'atmc_content'] = atmc_content_model    # Pg C
df.loc[2026:year_x, 'ff_emission'] = ff_emission_from_aera  # Pg C / yr

# Mean land and ocean sinks of the model over the years X-4 to X (Pg C / yr)
_, ocean_sink, land_sink = calculate_total_sink(
    work_dir, current_year=year_x + 1, function='mean', period=5)

s_ff_emission = aera.get_adaptive_emissions(
    omega_arag_target_abs=2.9,      # absolute target, dimensionless
    year_x=year_x,
    model_start_year=1861,
    df=df,
    meta_file='AERA_ACIDIFICATION/meta_data.nc',
    land_sink=land_sink,
    ocean_sink=ocean_sink,
    sink_n_years=6,                 # years until the next stocktake + 1
)
```

The returned series holds the annual fossil fuel CO2 emissions (Pg C / yr)
from year X + 1 on; the model uses the first five years. For the
omega_arag target only the first `sink_n_years` values are emissions,
the rest of the series is diagnostic.

`omega_arag_winlen_anth` (years, odd, default 31) sets the window of the
running mean that separates the anthropogenic aragonite saturation state
and atmospheric carbon content from natural variability, for the
omega_arag target only. A shorter window (e.g. 21) follows turning points
of the aragonite saturation state more closely; keep it the same for all
stocktakes of a run.

Use one `meta_file` per target and keep it from one stocktake to the next:
it stores the emission curve of each stocktake, from which the next
stocktake continues smoothly.

### Both targets: `aera.get_adaptive_emissions_most_stringent(...)`
Runs the stocktake for both targets, each continuing its own emission
curve from its own meta file, and selects the most stringent target: the
one with the smaller cumulative fossil fuel emissions until five years
after the stocktake (`ff_emission_budget_5yrs`, Pg C, rounded to three
decimals as stored in the meta files). If both are equal, the temperature
target is selected. The dataframe needs the columns of both targets.
```python
result = aera.get_adaptive_emissions_most_stringent(
    temperature_target_rel=2.0,
    temperature_target_type=2,
    omega_arag_target_abs=2.9,
    land_sink=land_sink,
    ocean_sink=ocean_sink,
    sink_n_years=6,
    year_x=year_x,
    model_start_year=1861,
    df=df,
    temperature_meta_file='AERA_TEMPERATURE/meta_data.nc',
    omega_arag_meta_file='AERA_ACIDIFICATION/meta_data.nc',
    combined_meta_file='combined_meta_data.nc',
    # selected_target='omega_arag',  # to override the selection
)
result.s_ff_emission            # emissions of the selected target (Pg C / yr)
result.selected_target          # 'temperature' or 'omega_arag'
result.s_ff_emission_by_target  # emissions of both targets, by target name
```
The combined meta file holds, for every stocktake, the meta data of the
selected target, the target-specific variables of the other target, and the
selected target in `aera_target_variable`.

### Examples
Two complete scripts for the temperature target, with their input data,
are in [examples/](examples):
- `example1.py`: a stocktake in 2025 with Bern3D model output;
- `example2.py`: a stocktake in 2020 with observations (HadCRUT 5
  temperature and Global Carbon Project emissions).

Run them with `python examples/example1.py`; the results are written to
`examples/example1_output/`.

### GFDL ESM2M run script
[scripts/gfdl/run_aera_combined.py](scripts/gfdl/run_aera_combined.py) runs
the stocktake of a GFDL ESM2M simulation for both targets, selects the most
stringent one and writes its emissions into the emission file of the model
(with `generate_emission.py`). Its header lists the arguments, the expected
layout of the simulation directory and the files it writes. It uses a
21-year window for the anthropogenic signal of the omega_arag target
(`--omega-arag-winlen`, the temperature target keeps 31 years); pass
`--omega-arag-winlen 31` to continue a run started with an earlier version.

## Contributions:
- Jens Terhaar (jens.terhaar@unibe.ch)
- Mathias Aschwanden (mathias.aschwanden@unibe.ch)
- Thomas Frölicher (thomas.froelicher@unibe.ch)
- Fortunat Joos (fortunat.joos@unibe.ch)
- Pierre Friedlingstein (p.friedlingstein@exeter.ac.uk)
- Marine Leyvraz
- Urs Hofmann Elizondo
