"""Bounding-box validation and cropping against the shared ERA5/partner grid.

Ported verbatim from soil_moisture_pipeline/src/data_acquisition/aoi_crop.py (not
imported -- standalone pipeline, same precedent). bbox is always [north, west, south,
east], matching this project's ERA5/partner download convention.
"""
import numpy as np
import xarray as xr

from src.domain import AREA


def validate_bbox(bbox: list) -> None:
    if len(bbox) != 4:
        raise ValueError(f"bbox must be [north, west, south, east], got {bbox}")
    north, west, south, east = bbox
    if not (north > south):
        raise ValueError(f"bbox north ({north}) must be greater than south ({south})")
    if not (east > west):
        raise ValueError(f"bbox east ({east}) must be greater than west ({west})")
    domain_north, domain_west, domain_south, domain_east = AREA
    if not (domain_south <= south and north <= domain_north and domain_west <= west and east <= domain_east):
        raise ValueError(
            f"bbox {bbox} falls outside the supported Myanmar domain {AREA} "
            "-- this model was only trained on Myanmar; terrain/soil/land-cover "
            "covariates aren't available elsewhere."
        )


def crop_to_bbox(da: xr.DataArray, bbox: list) -> xr.DataArray:
    """Crop a (..., latitude, longitude) DataArray to bbox = [north, west, south, east].
    Assumes latitude is descending (north -> south), matching this project's ERA5 grid.
    For the partner's own raw grids (native `lat`/`lon` dims), use
    src/data_acquisition/partner_raw_readers.py::crop_partner_convention() instead."""
    north, west, south, east = bbox
    return da.sel(latitude=slice(north, south), longitude=slice(west, east))


def bbox_pixel_mask(lat: np.ndarray, lon: np.ndarray, bbox: list) -> np.ndarray:
    """Boolean (H,W) mask, True where the grid cell falls inside bbox = [north, west, south, east]."""
    north, west, south, east = bbox
    lat_mask = (lat >= south) & (lat <= north)
    lon_mask = (lon >= west) & (lon <= east)
    return lat_mask[:, None] & lon_mask[None, :]
