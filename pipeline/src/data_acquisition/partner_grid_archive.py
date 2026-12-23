"""Indexes and reads the raw whole-Myanmar partner (Weather Impact) grid archive already
retained under crop_advisory_engine/data/raw/{variable}.*.nc by the project's existing
daily weather-ingestion cron (crop_advisory_engine/src/crop_advisory_engine/
weather_ingestion.py) -- this module never fetches anything itself, it only reads what's
already on disk (see src/forecast/partner_client.py for the live-fetch counterpart the
forecast path uses instead).

Every variable this pipeline uses (including Soil_water_index, its target) is downloaded
through the same whole-Myanmar-grid endpoint (crop_advisory_engine/src/crop_advisory_
engine/partner_api.py) and written in the same convention -- confirmed live on real files:
dims (time, lat, lon), one data variable (named after the variable code, lowercased for
Soil_water_index -> "soil_water_index"), global attrs unit/modeldate/description. One
reader here serves every variable this pipeline needs.

The partner is re-issued at least daily (sometimes several times in quick succession --
confirmed live from file timestamps), so the same real calendar date is often covered by
multiple overlapping files at different lead times. This applies the same "shortest lead
wins" rule partner_swi_pipeline/src/data/panel.py::_load_deduped_variable already
established for the township-aggregated case, directly over raw files instead of DB rows.
"""
import glob
import os
from dataclasses import dataclass
from typing import Dict, List, Optional

import pandas as pd
import xarray as xr


@dataclass(frozen=True)
class GridRef:
    """One real calendar date's canonical (shortest-lead) grid location for one variable."""
    path: str
    modeldate: pd.Timestamp
    lead_days: int
    time_index: int


def _iter_raw_files(raw_dir: str, variable: str) -> List[str]:
    return sorted(glob.glob(os.path.join(raw_dir, f"{variable}.*.nc")))


# In-process cache, keyed by (raw_dir, variable, today) -- building an index means opening
# every one of that variable's raw files (dozens, growing daily); a single CLI run
# (feasibility check + build_panel, or a training loop over many real dates) would
# otherwise rebuild the same variable's index from scratch on every call. Safe within one
# process lifetime (the archive doesn't change mid-run); mirrors src/model/predict.py's
# own load_model() caching pattern, including an explicit clear_cache() for tests/
# long-running processes that need to see newly-written files.
_index_cache: Dict[tuple, Dict[pd.Timestamp, "GridRef"]] = {}


def clear_cache() -> None:
    _index_cache.clear()


def build_date_index(
    raw_dir: str, variable: str, *, today: Optional[pd.Timestamp] = None,
) -> Dict[pd.Timestamp, GridRef]:
    """Scans every cached raw file for `variable` and returns, for every real,
    ALREADY-ELAPSED calendar date covered by at least one file, the GridRef with the
    shortest lead time (the issuance closest to that date -- the most accurate available
    reading, and this project's established tie-break convention).

    Every value in every raw file is itself a forecast relative to that file's own
    `modeldate` -- there is no separate "true observation" feed. A date that has not yet
    elapsed therefore has no real grounding at all, no matter how short its lead time is
    (a file issued today necessarily has the *shortest possible* lead for its own future
    forecast days, which would otherwise make them look like the best available "ground
    truth" and silently leak un-realized forecast values into training/backtest data).
    `today` defaults to the real current date; injectable purely so tests don't depend on
    wall-clock time.

    Cheap: only opens each file's header/coordinates (`xr.open_dataset` is lazy; nothing
    here calls `.load()` on the data variable itself), not its ~2MB payload.
    """
    today = (today if today is not None else pd.Timestamp.now()).normalize()
    cache_key = (raw_dir, variable, today)
    if cache_key in _index_cache:
        return _index_cache[cache_key]

    best: Dict[pd.Timestamp, GridRef] = {}
    for path in _iter_raw_files(raw_dir, variable):
        with xr.open_dataset(path) as ds:
            modeldate = pd.Timestamp(ds.attrs["modeldate"])
            times = pd.to_datetime(ds["time"].values)
        for idx, t in enumerate(times):
            date = t.normalize()
            if date > today:
                continue  # not yet elapsed -- a forecast value, not a real reading
            lead_days = (date - modeldate.normalize()).days
            if lead_days < 0:
                continue  # a stray step at/before the file's own issuance -- not a forecast day
            current = best.get(date)
            if current is None or lead_days < current.lead_days:
                best[date] = GridRef(path=path, modeldate=modeldate, lead_days=lead_days, time_index=idx)
    _index_cache[cache_key] = best
    return best


def available_dates(raw_dir: str, variable: str, *, today: Optional[pd.Timestamp] = None) -> List[pd.Timestamp]:
    return sorted(build_date_index(raw_dir, variable, today=today).keys())


def load_grid(ref: GridRef, data_var: Optional[str] = None) -> xr.DataArray:
    """Loads the single (lat,lon) grid `ref` points at, in the partner's own native
    lat/lon dims (crop with src/data_acquisition/partner_raw_readers.py::
    crop_partner_convention() afterward)."""
    with xr.open_dataset(ref.path) as ds:
        var_name = data_var or list(ds.data_vars)[0]
        return ds[var_name].isel(time=ref.time_index).load()


def load_grid_for_date(
    date, raw_dir: str, variable: str, *, index: Optional[Dict[pd.Timestamp, GridRef]] = None,
) -> Optional[xr.DataArray]:
    """Returns the canonical (shortest-lead) grid for `date`, or None if no cached raw
    file covers it at all. Pass a precomputed `index` (from build_date_index()) when
    calling this in a loop over many dates -- rescanning the whole archive per date is
    wasteful otherwise."""
    date = pd.Timestamp(date).normalize()
    index = index if index is not None else build_date_index(raw_dir, variable)
    ref = index.get(date)
    return load_grid(ref) if ref is not None else None
