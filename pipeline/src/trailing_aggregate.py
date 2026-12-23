"""Trailing (backward-looking) weekly-style aggregate for the Aurora-embedding pipeline.

This is NOT the partner's own weekly-product definition (the mean of the NEXT 7 forecast
days -- see partner_swi_pixel_pipeline/src/forecast/weekly_aggregate.py for that). A
forward-looking weekly aggregate is structurally impossible here: an Aurora embedding only
exists for a real, already-elapsed date (needs real ERA5 analysis data), and regenerating
one for a future date via Aurora's own autoregressive rollout was tried and confirmed
clearly worse than a trivial persistence baseline (see src/features/aurora_embeddings.py's
module docstring) -- so it was dropped, and this pipeline has no forecast mode at all.

What this module produces instead: the mean of this model's own predictions over the last
N (default 7) real, already-elapsed dates that have complete weather + target + Aurora
embedding coverage, ending at a chosen date -- a retrospective/nowcast weekly mean, not a
forecast. Per an explicit decision, its output variables are named IDENTICALLY to the
sibling no-Aurora pipeline's own weekly product (`soil_water_index_weekly`,
`p_amount_weekly`, `temp_weekly_avg`, `windspeed_weekly_avg`) so the two are structurally
interchangeable -- the backward-vs-forward distinction lives in each variable's own
`description` text and the file's `days covered`/`end_date` attributes instead of the name
(see TRAILING_WEEKLY_VARIABLE_METADATA below), so read the file's own attributes, not just
its variable name, before treating one as the other.
"""
import warnings
from typing import Dict, Tuple

import numpy as np
import pandas as pd
import xarray as xr

from src.data_acquisition import partner_grid_archive
from src.data_acquisition.partner_raw_readers import crop_partner_convention
from src.domain import TARGET_VALID_RANGE
from src.model.train import real_training_dates

TRAILING_DAYS = 7

# name -> (unit, long_name, description), one entry per file written by
# src/outputs/netcdf_writer.py::write_trailing_weekly_files(). Variable NAMES match
# partner_swi_pixel_pipeline/src/forecast/weekly_aggregate.py::WEEKLY_VARIABLE_METADATA's
# own 4 variables exactly (soil_water_index_weekly, p_amount_weekly, temp_weekly_avg,
# windspeed_weekly_avg), per an explicit decision to keep this pipeline's output
# structurally identical to that sibling's. The distinction that pipeline's window is
# forward (next 7 forecast days) and THIS one is backward (last N already-elapsed real
# days) -- structurally impossible to make forward here, since an Aurora embedding never
# exists for a future date -- is carried entirely in each variable's own `description`
# text and the file's `days covered`/`end_date` attributes instead of the name, so it is
# still discoverable by anyone who opens the file, even though the name alone no longer
# signals it.
TRAILING_WEEKLY_VARIABLE_METADATA = {
    "soil_water_index_weekly": (
        "-", "Soil Water Index",
        "Mean of this model's own predicted SWI over the TRAILING window ending at "
        "end_date (see the file's `days covered` attribute) -- NOT the partner's own "
        "weekly product (mean of the NEXT 7 forecast days, produced instead by "
        "partner_swi_pixel_pipeline/run_weekly_forecast.py). An Aurora embedding only "
        "exists for an already-elapsed date, so this pipeline has no forward-looking "
        "weekly mode at all; despite sharing this variable's name with that sibling's "
        "file, the window here runs backward, not forward.",
    ),
    "p_amount_weekly": (
        "mm", "Trailing weekly total rainfall",
        "Sum of the partner's real daily p_amount over the TRAILING window ending at "
        "end_date (see `days covered`) -- a real reading, never modeled. Backward-looking, "
        "not the partner's own forward-looking weekly product; see soil_water_index_weekly's "
        "description for why.",
    ),
    "temp_weekly_avg": (
        # "°C", not "degrees C" -- the reference partner file's own weekly-product unit
        # spelling for this variable specifically differs from its daily-product spelling
        # (WEATHER_COLS_UNITS uses "degrees C"); matched here for the same reason the
        # no-Aurora sibling's WEEKLY_VARIABLE_METADATA does.
        "°C", "Average temperature over the trailing window",
        "Mean of the daily (t_max + t_min) / 2 over the TRAILING window ending at end_date "
        "(see `days covered`) -- a real reading, never modeled. Backward-looking, not the "
        "partner's own forward-looking weekly product; see soil_water_index_weekly's "
        "description for why.",
    ),
    "windspeed_weekly_avg": (
        # long_name is None -- the reference partner file has no long_name for this
        # variable either (confirmed live against Weather Impact Files/myanmar_forecast.
        # windspeed_weekly_avg...nc), same as the no-Aurora sibling's own WEEKLY_VARIABLE_
        # METADATA. Every other variable here does have one, matching the reference too.
        "m/s", None,
        "Mean of the partner's real daily windspeed over the TRAILING window ending at "
        "end_date (see `days covered`) -- a real reading, never modeled. Backward-looking, "
        "not the partner's own forward-looking weekly product; see soil_water_index_weekly's "
        "description for why.",
    ),
}


def trailing_window(
    end_date, raw_dir: str, aurora_embeddings_cache_root: str, n_days: int = TRAILING_DAYS,
) -> Tuple[pd.DatetimeIndex, str]:
    """The last `n_days` real calendar dates, ending at (and including) `end_date`, that
    have complete weather + target + Aurora embedding coverage (the same intersection
    training uses -- see src/model/train.py::real_training_dates()). Returns the window,
    oldest first, and a `"YYYY-MM-DD to YYYY-MM-DD (trailing N days)"` label. Raises if
    `end_date` itself isn't eligible, or if fewer than `n_days` eligible dates exist at or
    before it -- both real, actionable limitations (an archive gap or an embedding cache
    that hasn't been refreshed far enough back), not bugs to silently paper over."""
    end_date = pd.Timestamp(end_date).normalize()
    eligible = real_training_dates(raw_dir, aurora_embeddings_cache_root)
    if end_date not in eligible:
        raise ValueError(
            f"{end_date.date()} does not have complete weather + target + Aurora embedding "
            f"coverage under {raw_dir} / {aurora_embeddings_cache_root} -- it cannot anchor a "
            "trailing window. If it has already elapsed, refresh the embedding cache first: "
            "python scripts/refresh_aurora_embeddings.py."
        )
    at_or_before = [d for d in eligible if d <= end_date]
    if len(at_or_before) < n_days:
        raise ValueError(
            f"Only {len(at_or_before)} eligible real date(s) exist at or before "
            f"{end_date.date()}, fewer than the {n_days} a trailing window needs. Pick a "
            "later end_date, or grow the archive/embedding cache first."
        )
    window = pd.DatetimeIndex(at_or_before[-n_days:])
    label = f"{window[0].date()} to {window[-1].date()} (trailing {n_days} real days, not a forecast)"
    return window, label


def aggregate_trailing_weekly(daily_stack: np.ndarray) -> np.ndarray:
    """(n_dates, H, W) daily SWI -> (H, W) trailing-mean raster, clipped to the documented
    [-1, 2] range; pixels NaN on every day stay NaN. src/run_trailing_weekly.py then applies
    the partner's own fill convention (src/outputs/partner_fill.py) to the prediction."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # all-NaN (non-land, in every window day) columns are expected
        mean = np.nanmean(daily_stack, axis=0)
    return np.clip(mean, *TARGET_VALID_RANGE)


def trailing_weather_rasters(
    window: pd.DatetimeIndex, bbox: list, raw_dir: str,
) -> Tuple[Dict[str, np.ndarray], np.ndarray, np.ndarray]:
    """Trailing p_amount (sum), windspeed (mean) and temperature (mean of daily
    (t_max+t_min)/2) over `window`, read straight from the archived daily partner grids --
    real readings, not model output, so (unlike soil_water_index_weekly) there is no
    actual/difference counterpart for these. Uses the FULL-domain grids (not the
    land-masked model panel), so ocean pixels stay populated -- same convention as
    partner_swi_pixel_pipeline/src/forecast/weekly_aggregate.py::weekly_weather_rasters(),
    adapted for a trailing (already-archived) window instead of a forecast one: each day is
    read individually via partner_grid_archive rather than sliced from one multi-day
    forecast file, since there is no such file for already-elapsed dates. Every date in
    `window` is guaranteed to have these variables archived (real_training_dates() requires
    all of WEATHER_COLS), so no missing-day handling is needed here, unlike the forecast
    sibling. Returns ({name: (H,W) array}, lat, lon) cropped to bbox -- names match that
    sibling's own weekly variables exactly (see TRAILING_WEEKLY_VARIABLE_METADATA's module-
    level comment for why, and where the backward/forward distinction actually lives)."""
    def stack(variable: str) -> xr.DataArray:
        grids = [crop_partner_convention(partner_grid_archive.load_grid_for_date(day, raw_dir, variable), bbox) for day in window]
        return xr.concat(grids, dim=pd.Index(window, name="time"))

    p_amount, windspeed, t_max, t_min = (stack(v) for v in ("p_amount", "windspeed", "t_max", "t_min"))
    rasters = {
        "p_amount_weekly": p_amount.sum("time").values,
        "windspeed_weekly_avg": windspeed.mean("time").values,
        "temp_weekly_avg": ((t_max + t_min) / 2.0).mean("time").values,
    }
    return rasters, p_amount["lat"].values, p_amount["lon"].values
