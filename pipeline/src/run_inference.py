"""Importable core of the historical/backtest inference pipeline (no forecast mode --
see src/domain.py's module docstring): feasibility check -> feature build (partner
weather + Aurora embedding, straight from on-disk archives, no live fetch) -> predict ->
write outputs.
"""
import json
import os
from dataclasses import asdict, dataclass
from typing import List, Optional

import numpy as np
import pandas as pd

from src.data_acquisition import partner_grid_archive
from src.data_acquisition.partner_raw_readers import crop_partner_convention
from src.domain import TARGET_VARIABLE_CODE, WEATHER_COLS_UNITS
from src.feasibility import validate_request
from src.features.build_features import build_panel
from src.model import predict as predict_module
from src.outputs.geotiff_writer import write_geotiff
from src.outputs.map_renderer import render_comparison_maps, render_prediction_map
from src.outputs.netcdf_writer import historical_bundle_description, write_bundle_netcdf
from src.outputs.partner_fill import apply_partner_fill, fill_classes_for
from src.paths import AURORA_EMBEDDINGS_CACHE_ROOT, AURORA_SM_DATA_ROOT, PROJECT_ROOT, REPO_ROOT

DEFAULT_MODEL_PATH = os.path.join(PROJECT_ROOT, "data", "models", "partner_swi_aurora_model.joblib")
DEFAULT_OUTPUT_ROOT = os.path.join(PROJECT_ROOT, "data", "outputs")
DEFAULT_RAW_DIR = os.path.join(REPO_ROOT, "data", "raw")


@dataclass
class InferenceResult:
    date: str
    bbox: List[float]
    geotiff_path: str
    netcdf_path: str
    map_paths: List[str]
    ground_truth_available: bool
    summary: dict


def _output_dir(date: pd.Timestamp, bbox: list, output_root: str) -> str:
    bbox_str = "_".join(f"{v:.2f}" for v in bbox)
    return os.path.join(output_root, f"{date.date()}_{bbox_str}")


def _scatter_to_grid(values: np.ndarray, land_mask: np.ndarray, row_idx: np.ndarray, col_idx: np.ndarray) -> np.ndarray:
    grid = np.full(land_mask.shape, np.nan, dtype=np.float32)
    grid[row_idx, col_idx] = values
    return grid


def run_inference(
    date: str,
    bbox: list,
    *,
    output_root: Optional[str] = None,
    model_path: Optional[str] = None,
    raw_dir: Optional[str] = None,
    aurora_embeddings_cache_root: Optional[str] = None,
) -> InferenceResult:
    target_date = pd.Timestamp(date).normalize()
    output_root = output_root or DEFAULT_OUTPUT_ROOT
    model_path = model_path or DEFAULT_MODEL_PATH
    raw_dir = raw_dir or DEFAULT_RAW_DIR
    aurora_embeddings_cache_root = aurora_embeddings_cache_root or AURORA_EMBEDDINGS_CACHE_ROOT

    validate_request(target_date, bbox, raw_dir, aurora_embeddings_cache_root)

    panel_result = build_panel(
        target_date, bbox, AURORA_SM_DATA_ROOT, raw_dir, aurora_embeddings_cache_root, include_target=True,
    )
    panel = panel_result.panel
    land_mask, lat, lon = panel_result.land_mask, panel_result.lat, panel_result.lon

    artifact = predict_module.load_model(model_path)
    predicted_values = predict_module.predict(artifact, panel)

    row_idx = panel["pixel_row"].values
    col_idx = panel["pixel_col"].values
    predicted_grid = _scatter_to_grid(predicted_values, land_mask, row_idx, col_idx)

    actual_grid = None
    if panel_result.ground_truth_available:
        actual_grid = _scatter_to_grid(panel["swi"].values, land_mask, row_idx, col_idx)

    out_dir = _output_dir(target_date, bbox, output_root)
    os.makedirs(out_dir, exist_ok=True)

    geotiff_path = os.path.join(out_dir, f"swi_predicted_{target_date.date()}.tif")
    write_geotiff(predicted_grid, bbox, geotiff_path)

    # One single NetCDF for the whole request: this pipeline's own SWI prediction
    # (+actual/difference where real ground truth exists) plus every partner weather
    # variable already used to produce it -- each as its own data variable in the same
    # file, rather than a separate file per variable (an earlier design; consolidated per
    # explicit user decision, same as partner_swi_pixel_pipeline).
    #
    # SWI follows the partner's own fill convention (src/outputs/partner_fill.py);
    # actual/weather are the partner's own full grids for the bbox (ocean included), exactly
    # as its daily files hold them -- not just the land pixels the model uses.
    fill_classes = fill_classes_for(lat, lon)
    swi_filled = apply_partner_fill(predicted_grid, fill_classes)
    variables = {"soil_water_index": (swi_filled, "-", "Soil Water Index")}
    if actual_grid is not None:
        target_grid = partner_grid_archive.load_grid_for_date(target_date, raw_dir, TARGET_VARIABLE_CODE)
        actual_full = crop_partner_convention(target_grid, bbox).values
        variables["actual_soil_water_index"] = (actual_full, "-", "Soil Water Index (partner, actual)")
        variables["difference_soil_water_index"] = (swi_filled - actual_full, "-", "Soil Water Index (predicted minus actual)")
    for variable, unit in WEATHER_COLS_UNITS.items():
        grid = partner_grid_archive.load_grid_for_date(target_date, raw_dir, variable)
        variables[variable] = (crop_partner_convention(grid, bbox).values, unit)

    netcdf_path = os.path.join(out_dir, f"swi_bundle_{target_date.date()}.nc")
    write_bundle_netcdf(
        variables, lat, lon, [target_date], target_date.strftime("%Y-%m-%d %H:%M"), netcdf_path,
        description=historical_bundle_description(target_date),
    )

    if actual_grid is not None:
        map_paths = render_comparison_maps(predicted_grid, actual_grid, target_date, out_dir)
    else:
        predicted_map_path = os.path.join(out_dir, f"map_predicted_{target_date.date()}.png")
        render_prediction_map(predicted_grid, target_date, predicted_map_path)
        map_paths = [predicted_map_path]

    valid_predicted = predicted_values[~np.isnan(predicted_values)]
    summary = {
        "mean_predicted_swi": float(np.mean(valid_predicted)) if len(valid_predicted) else None,
        "n_land_pixels": int(land_mask.sum()),
        "ground_truth_available": panel_result.ground_truth_available,
    }
    if panel_result.ground_truth_available:
        error = panel["swi"].values - predicted_values
        summary["rmse"] = float(np.sqrt(np.mean(error ** 2)))
        summary["bias"] = float(np.mean(error))

    result = InferenceResult(
        date=str(target_date.date()), bbox=bbox, geotiff_path=geotiff_path, netcdf_path=netcdf_path,
        map_paths=map_paths, ground_truth_available=panel_result.ground_truth_available, summary=summary,
    )
    with open(os.path.join(out_dir, "request_metadata.json"), "w") as handle:
        json.dump({**asdict(result), "model_version": artifact.get("version")}, handle, indent=2)

    return result
