"""A second, partner-independent weather reading for the demo: ECMWF ERA5 reanalysis
temperature (2t), on the same grid and covering the same dates as the Aurora SWI model's
demo window. Not used by the model itself -- shown alongside the partner's own same-day
temperature as a step toward a demo that doesn't depend on the (now-retired) partner feed
at all.

Rainfall (tp) is deliberately NOT exposed here yet: the cached tp.nc (see
jobs/fill_tp_gap_for_demo.py) holds only the 00 UTC sample of ERA5's forecast-accumulated
total_precipitation field, which resets at 06/18 UTC -- so it's really a ~6h (overnight)
accumulation, not a calendar-day total. Smoke-tested against the partner's own daily
rainfall and found off by roughly an order of magnitude (e.g. 0.0-0.5mm vs. the partner's
11-30mm for the same towns/dates) -- confirming it is not a like-for-like comparison.
Fixing it means summing the correctly de-accumulated hourly steps for a true calendar-day
total, not done yet.
"""
import os
import sys

import pandas as pd
import xarray as xr

APP_DIR = os.path.dirname(os.path.abspath(__file__))
PIPELINE_ROOT = os.path.join(APP_DIR, "pipeline")
if PIPELINE_ROOT not in sys.path:
    sys.path.insert(0, PIPELINE_ROOT)

from src.data_acquisition.aoi_crop import crop_to_bbox  # noqa: E402

_cache = {}


def _t2m_grid(era5_surface_dir):
    if "t2m" not in _cache:
        _cache["t2m"] = xr.open_dataset(os.path.join(era5_surface_dir, "2t.nc"))["t2m"]
    return _cache["t2m"]


def era5_reanalysis_means(era5_surface_dir: str, date, bbox: list):
    """{"t2m_mean_c": float} for `date` (exact calendar-date match, no nearest-neighbor
    fallback) cropped to bbox = [north, west, south, east], or None if `date` isn't in the
    cached ERA5 record."""
    t2m = _t2m_grid(era5_surface_dir)
    target = pd.Timestamp(date).normalize()
    if target not in pd.to_datetime(t2m["valid_time"].values):
        return None
    t2m_day = crop_to_bbox(t2m.sel(valid_time=target), bbox)
    return {"t2m_mean_c": float(t2m_day.mean()) - 273.15}
