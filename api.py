"""Live REST API for the Myanmar SWI MVP demo -- same prediction code and bundled data as
app.py, exposed as JSON over HTTP instead of a Streamlit UI. Deployed separately (Streamlit
Community Cloud only runs Streamlit apps, not arbitrary ASGI services) but from this same
repo, so there's no second copy of the model/data to keep in sync.

Run locally: uvicorn api:app --reload
"""
import json
import os
import sys
from typing import List, Optional

import pandas as pd
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

APP_DIR = os.path.dirname(os.path.abspath(__file__))
PIPELINE_ROOT = os.path.join(APP_DIR, "pipeline")
sys.path.insert(0, PIPELINE_ROOT)

from src.data_acquisition import partner_grid_archive  # noqa: E402
from src.features.aurora_embeddings import cached_embedding_dates  # noqa: E402
from src.features.build_features import build_panel  # noqa: E402
from src.model import predict as pm  # noqa: E402

from era5_weather import era5_reanalysis_means  # noqa: E402

DATA_ROOT = os.path.join(APP_DIR, "data")
RAW_DIR = os.path.join(DATA_ROOT, "raw")
AURORA_SM_DATA_ROOT = os.path.join(DATA_ROOT, "aurora_soil_moisture")
ERA5_SURFACE_DIR = os.path.join(AURORA_SM_DATA_ROOT, "era5_raw_seasonal", "surface")
EMBEDDINGS_CACHE_ROOT = os.path.join(DATA_ROOT, "aurora_embeddings_cache")
MODEL_PATH = os.path.join(DATA_ROOT, "partner_swi_aurora_model.joblib")

app = FastAPI(
    title="Myanmar SWI MVP API",
    description="Aurora-embedding Soil Water Index model, re-run per request over a frozen "
                 "historical snapshot (not a live weather feed -- see /dates for the fixed "
                 "range this snapshot covers).",
)
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])


class RootInfo(BaseModel):
    service: str
    docs: str
    endpoints: List[str]


class Township(BaseModel):
    area_code: str
    name: str
    lat_min: float
    lat_max: float
    lon_min: float
    lon_max: float


class DatesInfo(BaseModel):
    count: int
    min: str = Field(description="Earliest available date, YYYY-MM-DD.")
    max: str = Field(description="Latest available date, YYYY-MM-DD.")
    dates: List[str] = Field(description="Every date in the frozen snapshot, YYYY-MM-DD.")


class Era5Reanalysis(BaseModel):
    t2m_mean_c: float = Field(description="ECMWF ERA5 reanalysis 2m temperature, township mean, degrees C.")


class Pixel(BaseModel):
    lat: float
    lon: float
    predicted_swi: float


class PredictResponse(BaseModel):
    township: str
    date: str = Field(description="YYYY-MM-DD.")
    n_pixels: int = Field(description="Number of 0.1-degree land pixels modeled within the township's bounding box.")
    predicted_swi_mean: float = Field(description="Model's predicted Soil Water Index, township mean "
                                                    "(0 = wilting point, 1 = field capacity).")
    ground_truth_swi_mean: Optional[float] = Field(
        description="The partner's own archived SWI for this township/date, township mean -- None if unavailable.")
    rainfall_mm_mean: float = Field(
        description="The partner's own archived same-day rainfall (p_amount), township mean, mm. Also one of "
                     "the model's input features, not a prediction.")
    t_max_c_mean: float = Field(
        description="The partner's own archived same-day max temperature, township mean, degrees C. Also one of "
                     "the model's input features, not a prediction.")
    t_min_c_mean: float = Field(
        description="The partner's own archived same-day min temperature, township mean, degrees C. Also one of "
                     "the model's input features, not a prediction.")
    era5_reanalysis: Optional[Era5Reanalysis] = Field(
        description="A second, partner-independent reading from ECMWF ERA5 reanalysis -- None if this date "
                     "falls outside ERA5's cached coverage.")
    pixels: List[Pixel] = Field(description="Per-pixel predicted SWI across the township's bounding box.")

_cache = {}


def _loaded():
    if not _cache:
        _cache["artifact"] = pm.load_model(MODEL_PATH)
        with open(os.path.join(APP_DIR, "townships.json")) as fh:
            _cache["townships"] = json.load(fh)
        raw_dates = set(partner_grid_archive.available_dates(RAW_DIR, "Soil_water_index"))
        embedded_dates = cached_embedding_dates(EMBEDDINGS_CACHE_ROOT)
        _cache["dates"] = sorted(raw_dates & embedded_dates)
    return _cache["artifact"], _cache["townships"], _cache["dates"]


@app.get("/", response_model=RootInfo)
def root():
    """Service info and a pointer to the other endpoints."""
    return {"service": "myanmar-swi-demo-api", "docs": "/docs", "endpoints": ["/townships", "/dates", "/predict"]}


@app.get("/townships", response_model=List[Township])
def list_townships():
    """The 5 townships this demo covers, with their bounding boxes -- pass one's `name` to
    `/predict`."""
    _, towns, _ = _loaded()
    return towns


@app.get("/dates", response_model=DatesInfo)
def list_dates():
    """Every date available in this frozen historical snapshot -- pass one to `/predict`.
    Not a live feed: this list never grows."""
    _, _, dates = _loaded()
    return {"count": len(dates), "min": str(dates[0].date()), "max": str(dates[-1].date()),
            "dates": [str(d.date()) for d in dates]}


@app.get("/predict", response_model=PredictResponse)
def predict(
    township: str = Query(..., description="One of /townships' `name` values, e.g. 'Bago'.", examples=["Bago"]),
    date: str = Query(..., description="One of /dates' dates, YYYY-MM-DD.", examples=["2026-09-20"]),
):
    """Runs the real Aurora-embedding SWI model for one township and date from the frozen
    snapshot, returning the predicted SWI, the partner's archived ground truth and weather
    readings, a second ERA5 reanalysis temperature reading, and per-pixel predictions."""
    artifact, towns, dates = _loaded()
    town = next((t for t in towns if t["name"].lower() == township.lower()), None)
    if town is None:
        raise HTTPException(404, f"Unknown township '{township}'. Options: {[t['name'] for t in towns]}")
    try:
        d = pd.Timestamp(date)
    except ValueError:
        raise HTTPException(400, f"Bad date '{date}', expected YYYY-MM-DD")
    if d not in dates:
        raise HTTPException(
            400, f"No data for {date}. Available: {dates[0].date()} to {dates[-1].date()} "
                 "(see /dates for the full list -- this is a frozen snapshot, not live).")

    bbox_list = [town["lat_max"], town["lon_min"], town["lat_min"], town["lon_max"]]  # [N, W, S, E]
    pr = build_panel(d, bbox_list, AURORA_SM_DATA_ROOT, RAW_DIR, EMBEDDINGS_CACHE_ROOT, include_target=True)
    panel = pr.panel.copy()
    panel["predicted_swi"] = pm.predict(artifact, panel)

    mean_pred = float(panel["predicted_swi"].mean())
    ground_truth = None
    if "swi" in panel.columns and panel["swi"].notna().any():
        ground_truth = float(panel["swi"].mean())

    pixels = panel[["pixel_lat", "pixel_lon", "predicted_swi"]].rename(
        columns={"pixel_lat": "lat", "pixel_lon": "lon"}).to_dict(orient="records")

    return {
        "township": town["name"],
        "date": str(d.date()),
        "n_pixels": len(panel),
        "predicted_swi_mean": mean_pred,
        "ground_truth_swi_mean": ground_truth,
        # The partner's own archived same-day readings for this township/date (also what the
        # SWI model takes as input) -- not a model prediction.
        "rainfall_mm_mean": float(panel["p_amount"].mean()),
        "t_max_c_mean": float(panel["t_max"].mean()),
        "t_min_c_mean": float(panel["t_min"].mean()),
        # A second, partner-independent temperature reading from ECMWF ERA5 reanalysis --
        # None if this date falls outside ERA5's cached coverage. No rainfall field here
        # yet: see era5_weather.py's docstring for why that's deliberately left out.
        "era5_reanalysis": era5_reanalysis_means(ERA5_SURFACE_DIR, d, bbox_list),
        "pixels": pixels,
    }
