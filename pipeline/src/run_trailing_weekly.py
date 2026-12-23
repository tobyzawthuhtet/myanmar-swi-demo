"""Importable core of the trailing (backward-looking) weekly-style aggregate: predicts SWI
independently for each of the last N (default 7) real, already-elapsed dates with complete
weather + target + Aurora embedding coverage, then averages them.

See src/trailing_aggregate.py's module docstring for why this is NOT the partner's own
forward-looking weekly product, and why no forward version is possible with this model.
"""
import json
import os
from dataclasses import asdict, dataclass
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from src.data_acquisition import partner_grid_archive
from src.data_acquisition.partner_raw_readers import crop_partner_convention
from src.domain import AREA, TARGET_VALID_RANGE, TARGET_VARIABLE_CODE
from src.feasibility import validate_request
from src.features.build_features import build_panel
from src.model import predict as predict_module
from src.model.train import real_training_dates
from src.outputs.geotiff_writer import write_geotiff
from src.outputs.map_renderer import render_prediction_map
from src.outputs.netcdf_writer import write_trailing_weekly_files
from src.outputs.partner_fill import REAL, apply_partner_fill, fill_classes_for
from src.paths import AURORA_EMBEDDINGS_CACHE_ROOT, AURORA_SM_DATA_ROOT, PROJECT_ROOT, REPO_ROOT
from src.trailing_aggregate import (
    TRAILING_DAYS, TRAILING_WEEKLY_VARIABLE_METADATA, aggregate_trailing_weekly, trailing_weather_rasters,
    trailing_window,
)

DEFAULT_MODEL_PATH = os.path.join(PROJECT_ROOT, "data", "models", "partner_swi_aurora_model.joblib")
DEFAULT_OUTPUT_ROOT = os.path.join(PROJECT_ROOT, "data", "outputs")
DEFAULT_RAW_DIR = os.path.join(REPO_ROOT, "data", "raw")


@dataclass
class TrailingWeeklyResult:
    end_date: str
    days_covered: str
    window_dates: List[str]
    bbox: List[float]
    netcdf_paths: Dict[str, str]
    geotiff_path: str
    map_path: str
    variables_included: List[str]
    ground_truth_available: bool
    summary: dict


def _output_dir(end_date: pd.Timestamp, bbox: list, output_root: str) -> str:
    bbox_str = "_".join(f"{v:.2f}" for v in bbox)
    return os.path.join(output_root, f"trailing_weekly_{end_date.date()}_{bbox_str}")


def _scatter_to_grid(values: np.ndarray, land_mask: np.ndarray, row_idx: np.ndarray, col_idx: np.ndarray) -> np.ndarray:
    grid = np.full(land_mask.shape, np.nan, dtype=np.float32)
    grid[row_idx, col_idx] = values
    return grid


def run_trailing_weekly(
    bbox: Optional[list] = None,
    *,
    end_date: Optional[str] = None,
    n_days: int = TRAILING_DAYS,
    output_root: Optional[str] = None,
    model_path: Optional[str] = None,
    raw_dir: Optional[str] = None,
    aurora_embeddings_cache_root: Optional[str] = None,
) -> TrailingWeeklyResult:
    """`end_date` (default: the most recent eligible real date) anchors the window; the
    window itself is the last `n_days` real dates ending at it (src/trailing_aggregate.py).
    `bbox` defaults to the full Myanmar domain (AREA)."""
    bbox = bbox or AREA
    output_root = output_root or DEFAULT_OUTPUT_ROOT
    model_path = model_path or DEFAULT_MODEL_PATH
    raw_dir = raw_dir or DEFAULT_RAW_DIR
    aurora_embeddings_cache_root = aurora_embeddings_cache_root or AURORA_EMBEDDINGS_CACHE_ROOT

    eligible = real_training_dates(raw_dir, aurora_embeddings_cache_root)
    if not eligible:
        raise ValueError(
            f"No real date has complete weather + target + Aurora embedding coverage under "
            f"{raw_dir} / {aurora_embeddings_cache_root} -- nothing to aggregate. Run "
            "scripts/refresh_aurora_embeddings.py first."
        )
    end_ts = pd.Timestamp(end_date).normalize() if end_date else eligible[-1]
    window, days_covered = trailing_window(end_ts, raw_dir, aurora_embeddings_cache_root, n_days)

    artifact = predict_module.load_model(model_path)

    predicted_frames, actual_frames = [], []
    land_mask = lat = lon = None
    for day in window:
        validate_request(day, bbox, raw_dir, aurora_embeddings_cache_root)
        panel_result = build_panel(day, bbox, AURORA_SM_DATA_ROOT, raw_dir, aurora_embeddings_cache_root, include_target=True)
        panel = panel_result.panel
        land_mask, lat, lon = panel_result.land_mask, panel_result.lat, panel_result.lon
        row_idx, col_idx = panel["pixel_row"].values, panel["pixel_col"].values
        predicted_frames.append(_scatter_to_grid(predict_module.predict(artifact, panel), land_mask, row_idx, col_idx))
        if panel_result.ground_truth_available:
            # The partner's own full grid for the day (ocean/fixed pixels included), not just
            # the model's land pixels -- so `actual` is exactly what the partner holds.
            target_grid = partner_grid_archive.load_grid_for_date(day, raw_dir, TARGET_VARIABLE_CODE)
            actual_frames.append(crop_partner_convention(target_grid, bbox).values)

    fill_classes = fill_classes_for(lat, lon)
    scored = (fill_classes == REAL) & land_mask  # pixels the partner holds real values for AND the model predicted
    weekly_predicted = apply_partner_fill(aggregate_trailing_weekly(np.stack(predicted_frames)), fill_classes)

    ground_truth_available = len(actual_frames) == len(window)  # partial actuals would bias the mean -- all or nothing
    weekly_actual = weekly_diff = None
    if ground_truth_available:
        weekly_actual = aggregate_trailing_weekly(np.stack(actual_frames))  # same clip/nanmean treatment as the prediction
        weekly_diff = weekly_predicted - weekly_actual

    # Trailing rain/wind/temperature -- real archived readings (never modeled), aggregated
    # over the same window as the SWI mean above. Full-domain rasters (not land-masked), so
    # ocean pixels stay populated like the SWI raster's own -1.0 fill convention nearby.
    weather_rasters, weather_lat, weather_lon = trailing_weather_rasters(window, bbox, raw_dir)
    if weather_rasters["p_amount_weekly"].shape != land_mask.shape:
        # Same shape-mismatch guard build_features.py::_cropped_values() already applies to
        # every other partner grid -- fail loudly rather than silently mislabeling a raster
        # with the wrong (lat, lon) coordinates below.
        raise ValueError(
            f"Trailing weather rasters have shape {weather_rasters['p_amount_weekly'].shape}, "
            f"expected {land_mask.shape} (the static ERA5-derived grid's shape)."
        )

    # The same 4 variables, under the SAME NAMES, as partner_swi_pixel_pipeline's weekly
    # product (SWI + rain + temp + wind), one file each -- per an explicit decision to keep
    # this pipeline's output structurally identical to that sibling's. See
    # src/trailing_aggregate.py::TRAILING_WEEKLY_VARIABLE_METADATA's module-level comment
    # for where the backward (this pipeline) vs. forward (that sibling) distinction actually
    # lives, since the name alone no longer signals it.
    rasters = {"soil_water_index_weekly": weekly_predicted, **weather_rasters}
    variables = {name: (array, *TRAILING_WEEKLY_VARIABLE_METADATA[name]) for name, array in rasters.items()}
    if ground_truth_available:
        variables["actual_soil_water_index_weekly"] = (
            weekly_actual, "-", "Soil Water Index (trailing actual mean)",
            "Mean of the partner's real daily SWI over the same TRAILING window as "
            "soil_water_index_weekly -- a real reading, never modeled.",
        )
        variables["difference_soil_water_index_weekly"] = (
            weekly_diff, "-", "Soil Water Index (trailing prediction minus actual)",
            "soil_water_index_weekly minus actual_soil_water_index_weekly.",
        )

    out_dir = _output_dir(end_ts, bbox, output_root)
    os.makedirs(out_dir, exist_ok=True)

    netcdf_paths = write_trailing_weekly_files(variables, lat, lon, end_ts, days_covered, out_dir)

    geotiff_path = os.path.join(out_dir, f"swi_trailing_weekly_{end_ts.date()}.tif")
    write_geotiff(weekly_predicted, bbox, geotiff_path)

    map_path = os.path.join(out_dir, f"map_trailing_weekly_{end_ts.date()}.png")
    render_prediction_map(
        np.where(fill_classes == REAL, weekly_predicted, np.nan), end_ts, map_path,
        title=f"Aurora-embedding model: trailing {n_days}-day mean SWI (NOT a forecast)\n{days_covered}",
    )

    land_values = weekly_predicted[scored]
    summary = {
        "end_date": str(end_ts.date()),
        "days_covered": days_covered,
        "window_dates": [str(d.date()) for d in window],
        "n_land_pixels": int(land_mask.sum()),
        "n_scored_pixels": int(scored.sum()),
        "mean_predicted_swi_trailing": float(np.nanmean(land_values)) if land_values.size else None,
        "ground_truth_available": ground_truth_available,
        "trailing_weather_means_over_grid": {name: float(np.nanmean(array)) for name, array in weather_rasters.items()},
    }
    if ground_truth_available:
        diff = weekly_diff[scored]
        summary["rmse_vs_trailing_actual_mean"] = float(np.sqrt(np.nanmean(diff ** 2)))
        summary["bias_vs_trailing_actual_mean"] = float(np.nanmean(diff))

    result = TrailingWeeklyResult(
        end_date=str(end_ts.date()), days_covered=days_covered, window_dates=[str(d.date()) for d in window],
        bbox=bbox, netcdf_paths=netcdf_paths, geotiff_path=geotiff_path, map_path=map_path,
        variables_included=list(variables), ground_truth_available=ground_truth_available, summary=summary,
    )
    with open(os.path.join(out_dir, "request_metadata.json"), "w") as handle:
        json.dump({**asdict(result), "model_version": artifact.get("version")}, handle, indent=2)
    return result
