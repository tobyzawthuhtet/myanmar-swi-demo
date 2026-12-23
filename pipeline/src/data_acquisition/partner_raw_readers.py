"""Reads/crops a partner (Weather Impact) raw grid DataArray in the partner's OWN (time,
lat, lon) coordinate convention.

Ported from soil_moisture_pipeline/src/forecast/partner_raw_readers.py -- deliberately
does NOT call src/data_acquisition/aoi_crop.py::crop_to_bbox() (that function hardcodes
latitude/longitude dim names, confirmed by reading it), since every partner raw file uses
native lat/lon dims instead.
"""
from pathlib import Path
from typing import Dict

import xarray as xr


def crop_partner_convention(da: xr.DataArray, bbox: list) -> xr.DataArray:
    """Crop a (..., lat, lon) DataArray to bbox = [north, west, south, east]. Assumes lat
    is descending (north -> south), matching the partner's own grid (confirmed identical
    to the ERA5 grid's orientation and extent -- see src/domain.py's AREA/GRID_SHAPE
    docstring)."""
    north, west, south, east = bbox
    return da.sel(lat=slice(north, south), lon=slice(west, east))


def load_forecast_stack(variable: str, partner_files: Dict[str, Path]) -> xr.DataArray:
    """Loads partner_files[variable]'s single data variable -- a full-domain (time, lat,
    lon) forecast stack, one step per forecast day, uncropped. Left uncropped
    deliberately: src/features/build_features.py::build_forecast_panel() crops each day's
    slice itself (via crop_partner_convention, with its own shape sanity check against the
    static ERA5-derived grid) -- a single place responsible for cropping, rather than
    cropping twice."""
    with xr.open_dataset(partner_files[variable]) as ds:
        return ds[list(ds.data_vars)[0]].load()
