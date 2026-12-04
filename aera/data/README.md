# AERA input data

Prescribed time series read by `aera.utils.get_base_df`.

## Format

Two whitespace-separated columns: year and value. Years are stored as
mid-year (e.g. `1750.5`) and truncated to the integer year when read. Missing
years are filled by linear interpolation. Some files end with a sentinel row
far in the future (`9999` or `99999`) so that the interpolation extends the
last value; `get_base_df` only keeps the years 1751 to 2499.

## Files used by `get_base_df`

| File | Column in `get_base_df` | Content | Units | Years |
|---|---|---|---|---|
| `nonco2_emis_ssp126_v3.dat` | `non_co2_emission` | SSP1-2.6 non-CO2 emissions in CO2-fe | Pg C / yr | 1000–2500 (+ sentinel) |
| `co2_luc_bern3d_smooth_scaled_to_GCP_update_20260921.dat` | `lu_emission` | Bern3D land use emissions, smoothed and scaled to the Global Carbon Project 2025 update | Pg C / yr | 1765–2499 |
| `co2_ff_GCP_update_20260921.dat` | `ff_emission` | Historical fossil fuel CO2 emissions, Global Carbon Project 2025 update. After 2025 the file holds placeholder values (10.4 Pg C / yr until 2100, 0 from 2250), which `get_base_df` discards: from 2026 on the emissions come from AERA | Pg C / yr | 1750–2025 used |
| `atmos_C_content_202600708.dat` | `atmc_content` | Atmospheric carbon content derived from the historical ensemble members (only the pre-AERA estimate; the run script overwrites it with the model's own values) | Pg C | 1861–2025 |

The date in `atmos_C_content_202600708.dat` has one digit too many (2026-07-08).
The file name is kept because run scripts may refer to it.

## Files not used by the code

| File | Note |
|---|---|
| `co2_ff_GCP_update_20260821.dat` | Earlier version of the 2026-09-21 file. |
| `co2_luc_bern3d_smooth_scaled_to_GCP_update_20260821.dat` | Earlier version of the 2026-09-21 file. **Different format**: comma-separated with a header (`,year,luc emissions`), so it cannot be read by `get_base_df`. |
| `GCB2020/` | Input time series used with the Global Carbon Budget 2020, replaced by the GCP2025 files in September 2026 (see `GCB2020/README.md`). |
