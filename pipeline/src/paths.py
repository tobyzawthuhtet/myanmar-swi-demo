"""Project-root resolution, so no other module hardcodes an absolute path.

Duplicated from soil_moisture_pipeline/src/paths.py (not imported) -- this pipeline stays
standalone rather than depending on a sibling pipeline, same precedent already established
between soil_moisture_pipeline and partner_swi_pipeline.
"""
import os
import sys

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REPO_ROOT = os.path.dirname(PROJECT_ROOT)

# The core production package (partner API client, .env-backed settings) -- needed for
# both the raw-archive reader (data_raw_dir) and the live forecast fetch (partner_api).
# Same precedent as soil_moisture_pipeline/src/paths.py and partner_swi_pipeline/src/
# paths.py: that's stable, real production code, imported directly rather than duplicated.
CROP_ADVISORY_ENGINE_SRC = os.path.join(REPO_ROOT, "src")
if CROP_ADVISORY_ENGINE_SRC not in sys.path:
    sys.path.insert(0, CROP_ADVISORY_ENGINE_SRC)

# Read-only cache shared with the aurora_soil_moisture sandbox: elevation/SoilGrids/
# land-cover statics this pipeline reuses for terrain/soil covariates (same static
# covariates soil_moisture_pipeline uses -- same grid, same source). This pipeline never
# writes into this directory.
AURORA_SM_DATA_ROOT = os.path.normpath(
    os.path.join(PROJECT_ROOT, "..", "ml_experiments", "data", "aurora_soil_moisture")
)

# This pipeline's own cache of pre-computed Aurora embeddings (see
# src/features/aurora_embeddings.py) -- unlike AURORA_SM_DATA_ROOT above, this is
# writable/owned by this pipeline (refreshed via scripts/refresh_aurora_embeddings.py),
# not the read-only ml_experiments/ sandbox. Ported convention from partner_swi_pipeline/
# src/paths.py::AURORA_EMBEDDINGS_CACHE_ROOT.
AURORA_EMBEDDINGS_CACHE_ROOT = os.path.join(PROJECT_ROOT, "data", "aurora_embeddings_cache")
