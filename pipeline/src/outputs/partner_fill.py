"""Applies the partner's own static SWI fill convention (config/partner_swi_fill_mask.npz) to
a predicted SWI raster. Ported verbatim from partner_swi_pixel_pipeline/src/outputs/
partner_fill.py (this pipeline stays standalone); the mask file is a copy of that pipeline's,
built there by scripts/build_partner_fill_mask.py -- rebuild there and copy here if the
partner's grid/mask ever changes.

The model predicts on ERA5's land mask; the partner's mask differs at the edges. This makes
every output pixel follow the partner's convention instead:
  - partner ocean/no-soil  -> -1.0
  - partner fixed pixels   -> 2.0
  - partner real pixels the model didn't predict (ERA5 calls them ocean; mostly coastal)
    -> the nearest predicted pixel's value
  - everything else        -> the model's own prediction
"""
import os
from functools import lru_cache

import numpy as np
from scipy.ndimage import distance_transform_edt

from src.paths import PROJECT_ROOT

FILL_MASK_PATH = os.path.join(PROJECT_ROOT, "config", "partner_swi_fill_mask.npz")
REAL, OCEAN, FIXED_2 = 0, 1, 2
OCEAN_VALUE, FIXED_VALUE = -1.0, 2.0


@lru_cache(maxsize=1)
def _full_mask():
    archive = np.load(FILL_MASK_PATH)
    return archive["classes"], archive["lat"], archive["lon"]


def fill_classes_for(lat: np.ndarray, lon: np.ndarray) -> np.ndarray:
    """The mask's classes on the (lat, lon) grid of a request, matched by nearest coordinate
    (float32/float64 coordinate noise must not shift a row or column)."""
    classes, full_lat, full_lon = _full_mask()
    rows = np.abs(full_lat[None, :] - np.asarray(lat, dtype=np.float64)[:, None]).argmin(axis=1)
    cols = np.abs(full_lon[None, :] - np.asarray(lon, dtype=np.float64)[:, None]).argmin(axis=1)
    return classes[np.ix_(rows, cols)]


def apply_partner_fill(predicted: np.ndarray, classes: np.ndarray) -> np.ndarray:
    """`predicted` is (H, W) with NaN wherever the model made no prediction. Returns a dense
    float64 raster in the partner's convention (see module docstring)."""
    out = np.asarray(predicted, dtype=np.float64).copy()
    have = ~np.isnan(out)
    need = (classes == REAL) & ~have
    if need.any() and have.any():
        _, (ri, ci) = distance_transform_edt(~have, return_indices=True)
        out[need] = out[ri[need], ci[need]]
    out[classes == OCEAN] = OCEAN_VALUE
    out[classes == FIXED_2] = FIXED_VALUE
    return out
