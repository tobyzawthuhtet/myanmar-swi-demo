"""Validates a (date, bbox) request before any feature build is attempted.

Two independent requirements, mirroring partner_swi_pipeline/src/feasibility.py: (1) the
partner's own same-day weather must already be archived for this date (see
partner_swi_pixel_pipeline/src/feasibility.py -- same reasoning, no separate "fetch
missing data" step exists), and (2) a real Aurora embedding must already be cached for
this date -- a permanent, structural constraint for ANY date that hasn't already elapsed
(needs real ERA5 analysis data, not a forecast rollout; regenerating one via Aurora's own
autoregressive rollout was tried and dropped, see the project plan's Milestone-1 result),
not just "not refreshed yet."
"""
from typing import List

import pandas as pd

from src.data_acquisition import partner_grid_archive
from src.data_acquisition.aoi_crop import validate_bbox
from src.domain import WEATHER_COLS
from src.features.aurora_embeddings import cached_embedding_dates


def validate_request(date: pd.Timestamp, bbox: list, raw_dir: str, aurora_embeddings_cache_root: str) -> None:
    validate_bbox(bbox)
    target = pd.Timestamp(date).normalize()

    missing: List[str] = [
        variable for variable in WEATHER_COLS
        if target not in partner_grid_archive.available_dates(raw_dir, variable)
    ]
    if missing:
        raise ValueError(
            f"Requested date {target.date()} is not covered by the cached raw partner-grid "
            f"archive under {raw_dir} for: {missing}. This pipeline only reads what the "
            "shared daily ingestion cron has already archived."
        )

    if target not in cached_embedding_dates(aurora_embeddings_cache_root):
        raise ValueError(
            f"No Aurora embedding cached for {target.date()} under "
            f"{aurora_embeddings_cache_root}. If this date has already elapsed (not a "
            "forecast-lead/future date), refresh the cache first: "
            "python scripts/refresh_aurora_embeddings.py. If it's a forecast-lead/future "
            "date, no embedding can ever exist for it -- this pipeline only predicts for "
            "real, already-elapsed dates; use the sibling partner_swi_pixel_pipeline/ for "
            "forecast-lead requests instead."
        )
