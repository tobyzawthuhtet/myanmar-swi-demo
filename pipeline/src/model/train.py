"""Trains the pixel-based, Aurora-embedding partner-SWI regressor on every real (pixel,
date) row with complete feature+target+embedding coverage -- no holdout, this is the
production artifact (see scripts/train_model.py for the honest 3-way validation reported
before this final fit).

Same reduced-capacity hyperparameters as partner_swi_pixel_pipeline/ and
partner_swi_pipeline/ -- appropriate given a real-date archive of a few dozen dates,
further narrowed here by embedding availability (embeddings only exist for already-
elapsed dates that scripts/refresh_aurora_embeddings.py has processed).

The model learns the ANOMALY swi - (per-pixel climatology), and predict() adds the
climatology back (see src/model/climatology.py) -- ported from partner_swi_pixel_pipeline/
after the same fix there took held-out R2 from 0.28 to 0.56: ~91% of SWI's variance is a
near-static spatial pattern the model otherwise ends up memorizing via pixel_lat/pixel_lon
instead of learning from weather (or, here, from weather + Aurora embeddings). Features
also include antecedent trailing means of rain/humidity/temperature
(src/features/antecedent.py), computed here over the whole training panel.
"""
import os
from datetime import datetime, timezone
from typing import Optional, Tuple

import joblib
import pandas as pd
import sklearn
from sklearn.ensemble import HistGradientBoostingRegressor

from src.data_acquisition import partner_grid_archive
from src.domain import (
    ANTECEDENT_COLS, ANTECEDENT_SPECS, AREA, EMBEDDING_COLS, GRID_SHAPE, STATIC_COLS, TARGET_VARIABLE,
    TARGET_VARIABLE_CODE, WEATHER_COLS,
)
from src.features import aurora_embeddings
from src.features.antecedent import add_antecedent_features
from src.features.build_features import build_X, build_panel
from src.model.climatology import climatology_for, fit_climatology

DEFAULT_HGBR_KWARGS = dict(max_iter=60, max_depth=4, learning_rate=0.1, random_state=0)


def real_training_dates(raw_dir: str, aurora_embeddings_cache_root: str) -> list:
    """Every real calendar date with complete archive coverage of every WEATHER_COLS
    feature AND the target AND a cached Aurora embedding -- the intersection of all three,
    since a training row needs all of them."""
    date_sets = [set(partner_grid_archive.available_dates(raw_dir, v)) for v in WEATHER_COLS + [TARGET_VARIABLE_CODE]]
    date_sets.append(aurora_embeddings.cached_embedding_dates(aurora_embeddings_cache_root))
    return sorted(set.intersection(*date_sets)) if date_sets else []


def build_full_training_panel(
    aurora_sm_data_root: str, raw_dir: str, aurora_embeddings_cache_root: str, *, end_date: Optional[pd.Timestamp] = None,
) -> pd.DataFrame:
    """Every land pixel, every real calendar date with complete feature+target+embedding
    coverage, over the full Myanmar domain (AREA). `end_date` (inclusive) leaves out later
    dates -- used to train on the past only so later archived/embedded dates stay a clean
    held-out set once scripts/refresh_aurora_embeddings.py has grown past it."""
    real_dates = real_training_dates(raw_dir, aurora_embeddings_cache_root)
    if end_date is not None:
        real_dates = [d for d in real_dates if d <= pd.Timestamp(end_date)]
    if not real_dates:
        raise ValueError(
            f"No real calendar date has complete cached coverage of weather+target under "
            f"{raw_dir} and an Aurora embedding under {aurora_embeddings_cache_root} -- "
            "nothing to train on yet. Run scripts/refresh_aurora_embeddings.py first."
        )

    frames = []
    for date in real_dates:
        panel_result = build_panel(
            date, AREA, aurora_sm_data_root, raw_dir, aurora_embeddings_cache_root,
            include_target=True, with_antecedent=False,
        )
        if not panel_result.ground_truth_available:
            continue  # shouldn't happen given the intersection above, but stay defensive
        frames.append(panel_result.panel.assign(date=pd.Timestamp(date)))
    # Antecedent windows over the whole multi-date panel, once -- same reasoning as
    # partner_swi_pixel_pipeline/src/model/train.py: a window never crosses the panel's end,
    # so nothing leaks from later dates.
    panel = add_antecedent_features(pd.concat(frames, ignore_index=True), "date")
    return panel.dropna(subset=[TARGET_VARIABLE]).reset_index(drop=True)


def train(panel: pd.DataFrame, **hgbr_kwargs) -> Tuple[HistGradientBoostingRegressor, list, pd.Series]:
    """Fits the anomaly model. Returns (model, trained_columns, climatology); predict()
    needs all three (the climatology is stored in the artifact next to the model)."""
    missing = [c for c in ANTECEDENT_COLS if c not in panel.columns]
    if missing:
        raise ValueError(f"Training panel lacks the antecedent feature columns {missing} -- build it with build_full_training_panel().")
    kwargs = {**DEFAULT_HGBR_KWARGS, **hgbr_kwargs}
    climatology = fit_climatology(panel)
    X_train = build_X(panel)
    y_train = panel[TARGET_VARIABLE].values - climatology_for(panel, climatology)
    model = HistGradientBoostingRegressor(**kwargs)
    model.fit(X_train.values, y_train)
    return model, list(X_train.columns), climatology


def save_artifact(model, trained_columns: list, panel: pd.DataFrame, path: str, *, climatology: pd.Series) -> dict:
    metadata = {
        "model": model,
        "version": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "trained_columns": trained_columns,
        "climatology": climatology,  # per-pixel mean SWI keyed by climatology.pixel_key(); predict() adds it back
        "antecedent_specs": ANTECEDENT_SPECS,
        "weather_cols": WEATHER_COLS,
        "static_cols": STATIC_COLS,
        "embedding_dim": len(EMBEDDING_COLS),
        "land_cover_groups": sorted(panel["land_cover_group"].unique().tolist()),
        "months_seen": sorted(panel["month"].unique().tolist()),
        "training_area": AREA,
        "grid_shape": GRID_SHAPE,
        "n_rows": len(panel),
        "n_dates": int(panel["date"].nunique()),
        "training_date_range": [str(pd.Timestamp(panel["date"].min()).date()), str(pd.Timestamp(panel["date"].max()).date())],
        "sklearn_version": sklearn.__version__,
        "target": (
            "partner API Soil_water_index (real, -1..2 scale, 0=wilting point, "
            "1=field capacity), pixel-based, Aurora-embedding features -- already-elapsed "
            "dates only, no forecast mode"
        ),
        "feature_doc": (
            "build_X(df) = concat(df[weather_cols+static_cols+embedding_cols+antecedent cols], "
            "get_dummies(month, prefix='month'), get_dummies(land_cover_group, prefix='lc')), "
            "reindexed against trained_columns (fill_value=0) at inference time. The model "
            "predicts swi - climatology; predict() returns clip(climatology + model output, -1, 2)."
        ),
        "caveat": (
            f"Trained on only {len(panel):,} pixel-rows from {panel['date'].nunique()} real "
            "calendar dates -- narrower than the sibling partner_swi_pixel_pipeline/ (no "
            "Aurora), since every training date here also needs a cached Aurora embedding. "
            "Treat validation metrics as provisional; retrain periodically as "
            "scripts/refresh_aurora_embeddings.py grows the embedding cache."
        ),
    }
    os.makedirs(os.path.dirname(path), exist_ok=True)
    joblib.dump(metadata, path)
    return metadata
