"""Per-pixel climatology of the target, used as the model's baseline: the model is trained on
the ANOMALY (swi - climatology) and predicts climatology + anomaly.

Why: ~91% of the partner SWI's variance is a near-static spatial pattern (each pixel's own
level), which terrain/soil/land-cover features cannot reconstruct well (the previous model
memorised it through pixel_lat/pixel_lon and generalised poorly to new dates). Handing the model
that pattern as a baseline leaves it only the weather-driven departure to learn.

Pixels are keyed by their own coordinates (rounded to 0.1 deg), not by row/col, so the same
climatology applies to any bbox crop of the domain.
"""
import numpy as np
import pandas as pd

from src.domain import TARGET_VARIABLE


def pixel_key(panel: pd.DataFrame) -> np.ndarray:
    """Integer key per pixel from its lat/lon. Rounded to 0.1 deg first: float32-vs-float64
    coordinates of the same pixel differ in the last bits and must not split into two keys."""
    lat10 = np.rint(panel["pixel_lat"].to_numpy(dtype=np.float64) * 10).astype(np.int64)
    lon10 = np.rint(panel["pixel_lon"].to_numpy(dtype=np.float64) * 10).astype(np.int64)
    return lat10 * 10_000 + lon10


def fit_climatology(panel: pd.DataFrame) -> pd.Series:
    """Mean target per pixel over every date in `panel`, indexed by pixel_key."""
    return panel.groupby(pixel_key(panel))[TARGET_VARIABLE].mean().rename("climatology")


def climatology_for(panel: pd.DataFrame, climatology: pd.Series) -> np.ndarray:
    """The climatology value for each row of `panel`. A pixel the climatology never saw
    (not present in training) falls back to the mean over all pixels -- a neutral baseline, so
    the model's anomaly alone decides the value there."""
    values = pd.Series(pixel_key(panel)).map(climatology).to_numpy(dtype=np.float64)
    return np.where(np.isnan(values), float(climatology.mean()), values)
