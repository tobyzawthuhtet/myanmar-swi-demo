"""Writes a single-band float32 GeoTIFF.

Ported verbatim from soil_moisture_pipeline/src/outputs/geotiff_writer.py. CRS is built
from a proj4 string, NOT rasterio.crs.CRS.from_epsg(4326) -- this machine has a documented
local PROJ-database version mismatch that makes the EPSG-lookup path raise
"DATABASE.LAYOUT.VERSION.MINOR" errors. The proj4-string path sidesteps it entirely.
"""
import numpy as np
import rasterio
from rasterio.crs import CRS
from rasterio.transform import from_bounds

WGS84_PROJ4 = "+proj=longlat +datum=WGS84 +no_defs"


def write_geotiff(array: np.ndarray, bbox: list, path: str, *, nodata: float = np.nan) -> None:
    """array: (H,W), north-to-south row order (row 0 = northernmost), matching this
    project's ERA5/partner grid convention throughout. bbox = [north, west, south, east]."""
    north, west, south, east = bbox
    height, width = array.shape
    transform = from_bounds(west, south, east, north, width, height)
    crs = CRS.from_proj4(WGS84_PROJ4)

    with rasterio.open(
        path, "w", driver="GTiff", height=height, width=width, count=1,
        dtype="float32", crs=crs, transform=transform, nodata=nodata, compress="lzw",
    ) as dst:
        dst.write(array.astype(np.float32), 1)
