"""Assembles a per-pixel feature panel for one real, already-elapsed (date, bbox)
request: partner's own same-day weather grids + antecedent weather + static covariates +
256-dim Aurora embedding grid + land cover + month.

Ported structurally from partner_swi_pixel_pipeline/src/features/build_features.py (same
static-covariate loading, same partner-grid cropping/sanity-check pattern, same antecedent-
weather block -- SWI is a soil-water balance, so the last weeks of rain matter, not just
today's) -- the only addition beyond that sibling is the Aurora embedding block. No
forecast_panel() here: this pipeline has no forecast mode (see src/domain.py's module
docstring). The days BEFORE a request's first day always come from the on-disk archive
(_load_archive_history()); a gap in the archive shortens a window, it never breaks it.
"""
import os
import warnings
from dataclasses import dataclass
from typing import Dict, Optional

import numpy as np
import pandas as pd
import xarray as xr

from src.data_acquisition import partner_grid_archive
from src.data_acquisition.aoi_crop import crop_to_bbox
from src.data_acquisition.partner_raw_readers import crop_partner_convention
from src.domain import (
    ANTECEDENT_COLS, ANTECEDENT_HISTORY_DAYS, ANTECEDENT_SPECS, EMBEDDING_COLS, STATIC_COLS,
    TARGET_VARIABLE, TARGET_VARIABLE_CODE, WEATHER_COLS,
)
from src.features import aurora_embeddings
from src.features.antecedent import add_antecedent_features
from src.features.land_cover import land_cover_group_grid


@dataclass
class PanelResult:
    panel: pd.DataFrame           # one row per land pixel; columns = WEATHER_COLS + STATIC_COLS + EMBEDDING_COLS + month/land_cover_group[/swi]
    land_mask: np.ndarray         # (H,W) bool, cropped to the request bbox
    lat: np.ndarray               # (H,) cropped latitude coordinates
    lon: np.ndarray               # (W,) cropped longitude coordinates
    ground_truth_available: bool  # True iff "swi" is a real (non-requested) column in panel


@dataclass
class StaticPanelInputs:
    land_mask: np.ndarray
    lat: np.ndarray
    lon: np.ndarray
    elevation_m: np.ndarray
    soilgrids_aoi: dict
    land_cover_group: np.ndarray
    pixel_lat_grid: np.ndarray
    pixel_lon_grid: np.ndarray


def _static_paths(aurora_sm_data_root: str) -> dict:
    return {
        "static_root": os.path.join(aurora_sm_data_root, "era5_raw_seasonal", "static"),
        "soilgrids_path": os.path.join(aurora_sm_data_root, "soilgrids", "myanmar_soilgrids_0-5cm.npz"),
        "land_cover_dir": os.path.join(aurora_sm_data_root, "land_cover", "extracted"),
    }


def _find_land_cover_file(land_cover_dir: str) -> str:
    matches = [f for f in os.listdir(land_cover_dir) if f.startswith("C3S-LC-L4-LCCS-Map") and f.endswith(".nc")]
    if not matches:
        raise FileNotFoundError(f"No C3S-LC-L4-LCCS-Map*.nc file found under {land_cover_dir}")
    return os.path.join(land_cover_dir, sorted(matches)[0])


def load_static_panel_inputs(bbox: list, aurora_sm_data_root: str) -> StaticPanelInputs:
    """Ported unchanged from partner_swi_pixel_pipeline/src/features/build_features.py."""
    paths = _static_paths(aurora_sm_data_root)

    lsm_full = xr.open_dataset(os.path.join(paths["static_root"], "lsm.nc"))["lsm"].isel(valid_time=0)
    lsm_aoi = crop_to_bbox(lsm_full, bbox)
    land_mask = (lsm_aoi.values > 0.5)
    lat = lsm_aoi["latitude"].values
    lon = lsm_aoi["longitude"].values
    if land_mask.sum() == 0:
        raise ValueError(f"No land pixels found within bbox {bbox} -- check the coordinates.")

    z_full = xr.open_dataset(os.path.join(paths["static_root"], "z.nc"))["z"].isel(valid_time=0)
    elevation_m = crop_to_bbox(z_full, bbox).values / 9.80665

    soilgrids_full = np.load(paths["soilgrids_path"])
    full_lat = lsm_full["latitude"].values
    full_lon = lsm_full["longitude"].values
    lat_row_mask = np.isin(full_lat, lat)
    lon_col_mask = np.isin(full_lon, lon)
    soilgrids_aoi = {
        var: soilgrids_full[var][np.ix_(lat_row_mask, lon_col_mask)]
        for var in ("clay", "silt", "soc")
    }

    lc_path = _find_land_cover_file(paths["land_cover_dir"])
    lc_da = xr.open_dataset(lc_path)["lccs_class"].isel(time=0)
    class_name_map = dict(zip(lc_da.attrs["flag_values"], lc_da.attrs["flag_meanings"].split()))
    land_cover_group = land_cover_group_grid(lc_da, class_name_map, lat, lon)

    pixel_lat_grid = np.broadcast_to(lat[:, None], land_mask.shape)
    pixel_lon_grid = np.broadcast_to(lon[None, :], land_mask.shape)

    return StaticPanelInputs(
        land_mask=land_mask, lat=lat, lon=lon, elevation_m=elevation_m,
        soilgrids_aoi=soilgrids_aoi, land_cover_group=land_cover_group,
        pixel_lat_grid=pixel_lat_grid, pixel_lon_grid=pixel_lon_grid,
    )


def _cropped_values(da: xr.DataArray, bbox: list, expected_shape: tuple, source: str) -> np.ndarray:
    """Crops a partner-native (lat,lon) grid to bbox and checks it lines up with the
    ERA5-derived static grid's shape -- a cheap sanity check, not a resampling step."""
    cropped = crop_partner_convention(da, bbox)
    if cropped.shape != expected_shape:
        raise ValueError(
            f"{source} grid cropped to bbox {bbox} has shape {cropped.shape}, expected "
            f"{expected_shape} (the static ERA5-derived grid's shape) -- the partner's "
            "grid may no longer match the ERA5 grid this pipeline assumes."
        )
    return cropped.values


def _cropped_embedding_values(da: xr.DataArray, target_lat: np.ndarray, target_lon: np.ndarray) -> np.ndarray:
    """Aligns the cached embedding grid to the exact target (lat,lon) grid via nearest-
    neighbor sampling -- deliberately NOT the slice-based crop_partner_convention() every
    other partner grid uses. Confirmed live: the embedding's cached lat/lon round-trip
    through PyTorch as float32 (e.g. a stored "18.5" is exact, but the ERA5-derived static
    grid's equivalent value is float64 `18.49999999999985`), and that sub-millidegree drift
    is enough to make slice-boundary inclusion inconsistent between the two grids (a real,
    reproduced bug: cropping to the same bbox gave the embedding one extra row AND column
    vs. the static grid's shape). Nearest-neighbor sampling against the target grid's own
    exact coordinates (the same technique src/features/land_cover.py::
    land_cover_group_grid() already uses for a similar cross-source alignment problem)
    sidesteps float-precision boundary matching entirely and guarantees the output shape
    always matches target_lat x target_lon. Returns (D, H, W)."""
    return da.sel(
        lat=xr.DataArray(target_lat, dims="latitude"),
        lon=xr.DataArray(target_lon, dims="longitude"),
        method="nearest",
    ).values


def _load_archive_history(
    first_day: pd.Timestamp, bbox: list, land_mask: np.ndarray, raw_dir: str,
) -> Dict[str, pd.DataFrame]:
    """The archived daily weather for the ANTECEDENT_HISTORY_DAYS days strictly before
    `first_day`, as {variable: wide DataFrame (index = date, columns = pixel id)} over the
    request's land pixels -- ported unchanged from partner_swi_pixel_pipeline/src/features/
    build_features.py (same "shortest lead wins" archive reading, same pixel id scheme as
    src/features/antecedent.py::pixel_id())."""
    row_idx, col_idx = np.where(land_mask)
    columns = row_idx * 1000 + col_idx
    first_day = pd.Timestamp(first_day).normalize()
    days = pd.date_range(first_day - pd.Timedelta(days=ANTECEDENT_HISTORY_DAYS), first_day - pd.Timedelta(days=1))
    history = {}
    for variable in dict.fromkeys(v for v, _ in ANTECEDENT_SPECS):
        index = partner_grid_archive.build_date_index(raw_dir, variable)
        rows, present = [], []
        for day in days:
            grid = partner_grid_archive.load_grid_for_date(day, raw_dir, variable, index=index)
            if grid is not None:
                rows.append(_cropped_values(grid, bbox, land_mask.shape, variable)[land_mask])
                present.append(day)
        history[variable] = pd.DataFrame(
            np.vstack(rows) if rows else np.empty((0, len(columns))),
            index=pd.DatetimeIndex(present), columns=columns,
        )
        if len(present) < ANTECEDENT_HISTORY_DAYS // 2:
            warnings.warn(
                f"Only {len(present)} of the {ANTECEDENT_HISTORY_DAYS} days before {first_day.date()} are archived "
                f"for '{variable}' under {raw_dir}: its antecedent features are computed from a short window, "
                "so predictions will be less reliable than usual.",
                stacklevel=3,
            )
    return history


def build_panel(
    target_date: pd.Timestamp, bbox: list, aurora_sm_data_root: str, raw_dir: str,
    aurora_embeddings_cache_root: str, *, include_target: bool = True, with_antecedent: bool = True,
) -> PanelResult:
    static = load_static_panel_inputs(bbox, aurora_sm_data_root)
    land_mask, lat, lon = static.land_mask, static.lat, static.lon

    weather_at_date = {}
    for col in WEATHER_COLS:
        grid = partner_grid_archive.load_grid_for_date(target_date, raw_dir, col)
        if grid is None:
            raise ValueError(
                f"No cached partner grid for '{col}' on {target_date.date()} under {raw_dir} "
                "-- this pipeline only reads the archive the shared daily ingestion cron has "
                "already built; there is no separate 'fetch missing historical data' step."
            )
        weather_at_date[col] = _cropped_values(grid, bbox, land_mask.shape, col)[land_mask]

    embedding_grid = aurora_embeddings.load_embedding_grid(aurora_embeddings_cache_root, target_date)
    if embedding_grid is None:
        raise ValueError(
            f"No cached Aurora embedding for {target_date.date()} under "
            f"{aurora_embeddings_cache_root} -- run scripts/refresh_aurora_embeddings.py "
            "first (only possible for a real, already-elapsed date; see "
            "src/features/aurora_embeddings.py)."
        )
    embedding_values = _cropped_embedding_values(embedding_grid, lat, lon)  # (D,H,W)
    embedding_at_pixels = embedding_values[:, land_mask].T  # (n_pixels, D)

    row_idx, col_idx = np.where(land_mask)   # row-major order, matches boolean-mask indexing above
    panel = pd.DataFrame({
        "pixel_row": row_idx,
        "pixel_col": col_idx,
        **weather_at_date,
        "elevation": static.elevation_m[land_mask],
        "clay": static.soilgrids_aoi["clay"][land_mask],
        "silt": static.soilgrids_aoi["silt"][land_mask],
        "soc": static.soilgrids_aoi["soc"][land_mask],
        "pixel_lat": static.pixel_lat_grid[land_mask],
        "pixel_lon": static.pixel_lon_grid[land_mask],
        "land_cover_group": static.land_cover_group[land_mask],
        "month": target_date.month,
        **{col: embedding_at_pixels[:, i] for i, col in enumerate(EMBEDDING_COLS)},
    })

    ground_truth_available = False
    if include_target:
        target_grid = partner_grid_archive.load_grid_for_date(target_date, raw_dir, TARGET_VARIABLE_CODE)
        if target_grid is not None:
            panel[TARGET_VARIABLE] = _cropped_values(target_grid, bbox, land_mask.shape, TARGET_VARIABLE_CODE)[land_mask]
            ground_truth_available = True

    panel = panel.dropna(subset=WEATHER_COLS + STATIC_COLS + EMBEDDING_COLS)
    if panel.empty:
        raise ValueError(f"All pixels dropped after requiring complete features for {target_date.date()} in bbox {bbox}.")

    if with_antecedent:
        history = _load_archive_history(target_date, bbox, land_mask, raw_dir)
        panel = add_antecedent_features(panel.assign(date=target_date), "date", history).drop(columns="date")

    return PanelResult(panel=panel, land_mask=land_mask, lat=lat, lon=lon, ground_truth_available=ground_truth_available)


def build_X(df: pd.DataFrame, trained_columns: Optional[list] = None) -> pd.DataFrame:
    antecedent = [c for c in ANTECEDENT_COLS if c in df.columns]  # absent only on hand-built test panels / old artifacts
    X = pd.concat([
        df[WEATHER_COLS + STATIC_COLS + EMBEDDING_COLS + antecedent],
        pd.get_dummies(df["month"], prefix="month"),
        pd.get_dummies(df["land_cover_group"], prefix="lc"),
    ], axis=1)
    if trained_columns is not None:
        X = X.reindex(columns=trained_columns, fill_value=0)
    return X
