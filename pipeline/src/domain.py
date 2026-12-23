"""Shared constants for the pixel-based, Aurora-embeddings partner-SWI pipeline.

Sibling to partner_swi_pixel_pipeline/ (same target, same weather/static features), plus
256-dim Aurora foundation-model embeddings as extra per-pixel features -- see
src/features/aurora_embeddings.py. Historical/backtest only: an Aurora embedding only
exists for an already-elapsed real date (needs real ERA5 analysis data, not a forecast
rollout -- confirmed empirically not worth pursuing, see the project plan's Milestone-1
result), so this pipeline has no forecast mode at all, unlike partner_swi_pixel_pipeline.
"""

# [north, west, south, east] -- the full Myanmar domain, matches partner_swi_pixel_pipeline
# and the partner's own grid extent.
AREA = [29.0, 92.0, 9.2, 102.0]

# (height, width) of the shared 0.1-degree grid over AREA.
GRID_SHAPE = (199, 101)

# The partner's own same-day weather variables -- identical to
# partner_swi_pixel_pipeline/src/domain.py::WEATHER_COLS (same validated feature set).
WEATHER_COLS = [
    "p_amount", "t_max", "t_min", "windspeed", "max_windgust",
    "rh_max", "rh_min", "p_chance", "p_max", "p_min",
]

# Static (non-weather) covariates: elevation + SoilGrids topsoil texture/organic-carbon +
# this pixel's own lat/lon (see partner_swi_pixel_pipeline/src/domain.py's docstring on
# why pixel_lat/pixel_lon are included -- partner_swi_pipeline found the township-level
# analogue to be the single biggest lever for spatial generalization).
STATIC_COLS = ["elevation", "clay", "silt", "soc", "pixel_lat", "pixel_lon"]

# Pooled Aurora encoder embeddings (256-dim, per pixel), one column per channel -- see
# src/features/aurora_embeddings.py. Ported from partner_swi_pipeline/src/domain.py::
# EMBEDDING_COLS -- same real, load-bearing limitation carries over unchanged: an
# embedding only exists for a real, already-elapsed calendar date, never a forecast-lead
# one. src/features/build_features.py drops any row whose date lacks one; src/
# feasibility.py rejects an inference request for a date that structurally can never have
# one (any forecast-lead/future date) -- there is no rollout-based workaround here (tried
# and dropped, see the project plan).
EMBEDDING_DIM = 256
EMBEDDING_COLS = [f"emb_{i}" for i in range(EMBEDDING_DIM)]

# Antecedent weather: trailing means of a few WEATHER_COLS over the days up to and including
# the target day, per pixel -- ported from partner_swi_pixel_pipeline/src/domain.py, same
# reasoning: SWI is a soil-water *balance*, so the last weeks of rain/humidity/temperature
# matter, not just today's, and a model given same-day weather only cannot see that.
ANTECEDENT_SPECS = [("p_amount", 3), ("p_amount", 7), ("p_amount", 14), ("rh_max", 7), ("t_max", 7)]
ANTECEDENT_COLS = [f"{variable}_m{days}d" for variable, days in ANTECEDENT_SPECS]
ANTECEDENT_HISTORY_DAYS = max(days for _, days in ANTECEDENT_SPECS) - 1

# Coarse land-cover buckets produced by src/features/land_cover.py::coarse_group().
LAND_COVER_GROUPS = [
    "Cropland", "Forest", "Shrub/Grassland-adjacent", "Grassland",
    "Water/Wetland", "Urban", "Bare/Sparse", "Other",
]

# The partner's own raw-grid variable code and the target column name used throughout
# this pipeline's panels.
TARGET_VARIABLE_CODE = "Soil_water_index"
TARGET_VARIABLE = "swi"

# Inclusive boundary values are fill/no-soil, not real readings.
TARGET_VALID_RANGE = (-1.0, 2.0)

# Unit string for each WEATHER_COLS variable, copied verbatim from a real partner raw
# file's own `unit` global attribute -- ported from partner_swi_pixel_pipeline/src/
# domain.py::WEATHER_COLS_UNITS (identical feature set). Used to mirror these variables
# alongside the SWI prediction (src/run_inference.py): every value is already a real
# partner reading used as a model feature, never modeled or derived.
WEATHER_COLS_UNITS = {
    "p_amount": "mm",
    "t_max": "degrees C",
    "t_min": "degrees C",
    "windspeed": "m/s",
    "max_windgust": "m/s",
    "rh_max": "%",
    "rh_min": "%",
    "p_chance": "%",
    "p_max": "mm",
    "p_min": "mm",
}
