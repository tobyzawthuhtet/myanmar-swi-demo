"""Reads pre-computed Aurora encoder embeddings (produced by ml_experiments/
aurora_soil_moisture/src/stages/extract_aurora_embeddings.py, refreshed into this
pipeline's own cache via scripts/refresh_aurora_embeddings.py) as a per-pixel grid.

Deliberately read-only here -- this module never runs the Aurora model itself (that needs
torch/cdsapi/a live ERA5 pressure-level download, kept in ml_experiments/
aurora_soil_moisture/ where those heavy dependencies already live). Ported from
partner_swi_pipeline/src/features/aurora_embeddings.py, adapted for genuinely pixel-based
consumption: the cached embedding is already a full-domain [D,H,W] grid (same grid as
ERA5/the partner's own grid), so this pipeline just crops it to bbox like every other
per-pixel feature (see src/features/build_features.py) instead of centroid-sampling it
per township the way partner_swi_pipeline does -- simpler, and loses no information.

**Real, load-bearing limitation, not a footnote**: an embedding only exists for a real
calendar date that already has ERA5 *analysis* data (i.e., already elapsed, past ERA5's
~7-day latency) -- there is no way to get one for a forecast-lead date (today or the
future). This was confirmed to be a hard limit, not just an inconvenience to work around:
regenerating an embedding for a future date via Aurora's own autoregressive rollout was
tried and tested clearly worse than a trivial persistence baseline (rollout embedding vs.
real: mean per-channel Pearson r=0.49; persistence baseline vs. real: r=0.93 -- see the
project plan's Milestone-1 result) and was dropped as a result. src/features/
build_features.py drops any date without a cached embedding; src/feasibility.py rejects
an inference request for a date that can't have one, with an actionable message. Forecast-
lead prediction is instead served entirely by the sibling partner_swi_pixel_pipeline/
(no Aurora needed there -- the partner's own forecast grid is already pixel-gridded).
"""
import os
from typing import Optional

import numpy as np
import pandas as pd
import xarray as xr


def load_embedding_manifest(cache_root: str) -> pd.DataFrame:
    manifest_path = os.path.join(cache_root, "manifest.csv")
    if not os.path.exists(manifest_path):
        return pd.DataFrame(columns=["valid_time", "file", "date"])
    manifest = pd.read_csv(manifest_path)
    manifest["date"] = pd.to_datetime(manifest["valid_time"]).dt.normalize()
    return manifest


def cached_embedding_dates(cache_root: str) -> set:
    """Every real calendar date that already has a cached embedding -- used by
    build_panel() to know which dates to keep, and by feasibility checks to give an
    actionable "not available" error rather than a confusing downstream failure."""
    manifest = load_embedding_manifest(cache_root)
    return set(manifest["date"])


def load_embedding_grid(cache_root: str, date) -> Optional[xr.DataArray]:
    """Loads the cached embedding for `date` as an xr.DataArray with dims
    (channel, lat, lon) -- full Myanmar domain, uncropped -- or None if no embedding is
    cached for that date. Crop with src/data_acquisition/partner_raw_readers.py::
    crop_partner_convention() (same native lat/lon dim names as every partner grid)."""
    date = pd.Timestamp(date).normalize()
    manifest = load_embedding_manifest(cache_root)
    row = manifest[manifest["date"] == date]
    if row.empty:
        return None
    npz = np.load(os.path.join(cache_root, row.iloc[0]["file"]))
    embedding, lat, lon = npz["embedding"], npz["lat"], npz["lon"]
    return xr.DataArray(
        embedding, dims=("channel", "lat", "lon"),
        coords={"channel": np.arange(embedding.shape[0]), "lat": lat, "lon": lon},
    )
