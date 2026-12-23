"""Land-cover coarsening: 300m Copernicus C3S LCCS classes -> 8 coarse groups.

Ported verbatim from soil_moisture_pipeline/src/features/land_cover.py (itself ported
verbatim from ml_experiments/aurora_soil_moisture/notebooks/regional_prediction_maps.ipynb's
coarse_group()) -- the exact bucketing already validated there, not redesigned.
"""
import numpy as np
import xarray as xr


def coarse_group(name: str) -> str:
    if name.startswith("cropland") or name == "mosaic_cropland":
        return "Cropland"
    if name.startswith("tree_") or name in ("mosaic_tree_and_shrub", "mosaic_natural_vegetation"):
        return "Forest"
    if name.startswith("shrubland") or name == "mosaic_herbaceous":
        return "Shrub/Grassland-adjacent"
    if name == "grassland":
        return "Grassland"
    if "water" in name or "flooded" in name:
        return "Water/Wetland"
    if name == "urban":
        return "Urban"
    if name.startswith("bare") or name.startswith("sparse"):
        return "Bare/Sparse"
    return "Other"


def land_cover_group_grid(
    lc_da: xr.DataArray, class_name_map: dict, target_lat: np.ndarray, target_lon: np.ndarray,
) -> np.ndarray:
    """Nearest-neighbor-sample the 300m LCCS grid at each target (ERA5/partner) grid
    point, then bucket every sampled class into one of the 8 coarse groups. Returns a
    (H,W) array of group-name strings matching target_lat x target_lon."""
    lc_at_target = lc_da.sel(
        lat=xr.DataArray(target_lat, dims="latitude"),
        lon=xr.DataArray(target_lon, dims="longitude"),
        method="nearest",
    ).values
    return np.vectorize(lambda class_id: coarse_group(class_name_map[class_id]))(lc_at_target)
