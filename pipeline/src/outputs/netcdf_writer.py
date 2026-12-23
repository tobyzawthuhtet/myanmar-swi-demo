"""Writes every variable for one request into a SINGLE NetCDF file.

Ported from partner_swi_pixel_pipeline/src/outputs/netcdf_writer.py -- same consolidated
design (replaces an earlier one-file-per-variable split), only the single-date writer is
needed here (no forecast mode, see src/domain.py's module docstring). See that module's
docstring for why bundling multiple variables into one file is a deliberate departure from
the partner's own convention (which never bundles more than one variable per file) while
each variable's own name/unit still mirrors the partner's real reading faithfully.
"""
import os
from typing import Dict, Optional, Tuple

import numpy as np
import pandas as pd
import xarray as xr


def write_bundle_netcdf(
    variables: Dict[str, tuple],
    lat: np.ndarray,
    lon: np.ndarray,
    dates,
    modeldate: str,
    path: str,
    *,
    description: str,
) -> None:
    """`variables` maps variable name -> (array, unit) or (array, unit, long_name); written
    as float64 with `long_name` only where given, matching the partner's own daily files.
    See partner_swi_pixel_pipeline's identical function for the full contract."""
    data_vars = {}
    for name, (array, *_rest) in variables.items():
        array = np.asarray(array)
        if array.ndim == 2:
            array = array[np.newaxis, :, :]
        data_vars[name] = (("time", "lat", "lon"), array.astype(np.float64))

    ds = xr.Dataset(
        data_vars,
        coords={"time": pd.DatetimeIndex(dates), "lat": lat, "lon": lon},
        attrs={"modeldate": modeldate, "description": description},
    )
    for name, (_array, unit, *long_name) in variables.items():
        ds[name].attrs["unit"] = unit
        if long_name and long_name[0]:
            ds[name].attrs["long_name"] = long_name[0]
    ds.to_netcdf(path)


def historical_bundle_description(date: pd.Timestamp) -> str:
    return (
        f"Bundle for {date.date()} from crop_advisory_engine's partner_swi_aurora_pipeline: "
        "soil_water_index (this pipeline's own prediction, using partner weather "
        "variables + Aurora foundation-model embeddings, +actual/difference where real "
        "ground truth exists) plus every partner weather variable used to produce it -- "
        "the partner (Weather Impact) API's own reading for that variable, used directly "
        "as a model input feature (not modeled or derived). Not a Weather Impact product."
    )


def trailing_weekly_variable_filename(variable: str, end_date) -> str:
    """This pipeline's own file name for one trailing-weekly variable -- deliberately NOT
    the partner's `myanmar_forecast.<variable>.netcdf.en_<modeldate>` naming that
    partner_swi_pixel_pipeline/run_weekly_forecast.py's genuine partner-format files use:
    that prefix would misrepresent a self-generated, backward-looking aggregate as a
    Weather Impact product it is not. Date format matches this pipeline's own GeoTIFF/PNG
    for the same request (`swi_trailing_weekly_{end_date}.tif`), not the partner's compact
    `YYYYMMDDHHMM` stamp -- there's no reason for two date formats in one output folder."""
    return f"swi_trailing_weekly_{pd.Timestamp(end_date).date()}.{variable}.nc"


def write_trailing_weekly_files(
    variables: Dict[str, Tuple[np.ndarray, str, Optional[str], str]],
    lat: np.ndarray,
    lon: np.ndarray,
    end_date,
    days_covered: str,
    out_dir: str,
) -> Dict[str, str]:
    """One file per trailing-weekly variable -- same one-variable-per-file layout as
    partner_swi_pixel_pipeline's partner-format weekly files (NETCDF4, dims (lat, lon),
    lat/lon/data-variable order from the same `DataArray.to_dataset()` construction), but
    under this pipeline's own file names/attributes (see trailing_weekly_variable_filename()
    -- this is NOT a partner-format file). `variables` maps a trailing-weekly variable name
    (src/trailing_aggregate.py::TRAILING_WEEKLY_VARIABLE_METADATA) -> (array (H, W), unit,
    long_name, description). Returns {variable name: file path}."""
    paths: Dict[str, str] = {}
    for name, (array, unit, long_name, description) in variables.items():
        # Same key names and order as the partner's own weekly files (unit, modeldate,
        # description, "days covered" -- with a space --, long_name), except `end_date` in
        # place of `modeldate`: a trailing window has no forecast run behind it to name.
        attrs = {
            "unit": unit, "end_date": str(pd.Timestamp(end_date).date()),
            "description": description, "days covered": days_covered,
        }
        if long_name is not None:
            attrs["long_name"] = long_name
        ds = xr.DataArray(
            np.asarray(array, dtype=np.float64), coords=[("lat", lat), ("lon", lon)], name=name,
        ).to_dataset()
        ds.attrs = attrs
        path = os.path.join(out_dir, trailing_weekly_variable_filename(name, end_date))
        ds.to_netcdf(path)
        paths[name] = path
    return paths
