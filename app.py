"""Live MVP demo: Aurora-embedding Soil Water Index model, re-run on request over a frozen
historical snapshot (no partner API / live weather feed -- that data source has since shut
down; this demonstrates the model working on the archived data already collected).

Self-contained: everything this needs (model, embeddings, weather archive slice, static
covariates) ships in the `data/` folder next to this file -- see README.md in this directory
for how that folder is built (jobs/export_demo_bundle.py, run once on the HPC cluster).

Pick a township and a date (only dates actually present in the bundled snapshot are
offered); on each pick, this builds a feature panel for that township's small bounding box
and runs the real model -- the same code path as `run_inference.py`, just without its
file-writing side effects, so each interaction is a genuine model run, not a lookup into a
precomputed table.
"""
import json
import os
import sys

import pandas as pd
import streamlit as st

APP_DIR = os.path.dirname(os.path.abspath(__file__))
PIPELINE_ROOT = os.path.join(APP_DIR, "pipeline")  # the vendored partner_swi_aurora_pipeline/src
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

st.set_page_config(page_title="Myanmar Soil Water Index -- MVP demo", layout="wide")
st.title("Soil Water Index -- Aurora-embedding model (MVP demo)")
st.caption(
    "Demonstrates the trained model running end-to-end on a frozen historical snapshot of "
    "archived weather data. Not a live feed: dates are limited to what was archived before "
    "this snapshot was taken, and this is a proof-of-concept, not a production forecast."
)


@st.cache_resource
def load_model():
    return pm.load_model(MODEL_PATH)


@st.cache_data
def available_dates():
    # Raw-archive dates alone aren't enough: each raw file spans multiple internal
    # forecast-lead dates, so the bundled raw dir exposes a few dates past the embeddings
    # cache's actual coverage. Only offer dates that have both.
    raw_dates = set(partner_grid_archive.available_dates(RAW_DIR, "Soil_water_index"))
    embedded_dates = cached_embedding_dates(EMBEDDINGS_CACHE_ROOT)
    return sorted(raw_dates & embedded_dates)


@st.cache_data
def townships():
    with open(os.path.join(APP_DIR, "townships.json")) as fh:
        return json.load(fh)


@st.cache_data(show_spinner="Running the model for this township and date...")
def run_prediction(bbox, date_str):
    artifact = load_model()
    date = pd.Timestamp(date_str)
    bbox_list = [bbox["lat_max"], bbox["lon_min"], bbox["lat_min"], bbox["lon_max"]]  # [N, W, S, E]
    pr = build_panel(date, bbox_list, AURORA_SM_DATA_ROOT, RAW_DIR, EMBEDDINGS_CACHE_ROOT, include_target=True)
    panel = pr.panel.copy()
    panel["predicted_swi"] = pm.predict(artifact, panel)
    return panel


towns = townships()
dates = available_dates()

col1, col2 = st.columns(2)
with col1:
    town_name = st.selectbox("Township", [t["name"] for t in towns])
with col2:
    date = st.select_slider("Date (from the archived snapshot)", options=[str(d.date()) for d in dates],
                            value=str(dates[-1].date()))

town = next(t for t in towns if t["name"] == town_name)

try:
    panel = run_prediction(town, date)
except ValueError as exc:
    st.error(f"No archived weather data for {town_name} on {date}: {exc}")
    st.stop()

mean_pred = float(panel["predicted_swi"].mean())
n_pixels = len(panel)

m1, m2, m3 = st.columns(3)
m1.metric("Predicted SWI (township mean)", f"{mean_pred:.3f}")
m1.caption("0 = wilting point, 1 = field capacity")
m2.metric("Pixels modeled", n_pixels)
if "swi" in panel.columns and panel["swi"].notna().any():
    actual = float(panel["swi"].mean())
    m3.metric("Archived SWI (ground truth)", f"{actual:.3f}", delta=f"{mean_pred - actual:+.3f}")
else:
    m3.metric("Archived SWI (ground truth)", "n/a")

w1, w2, w3 = st.columns(3)
w1.metric("Rainfall (township mean)", f"{panel['p_amount'].mean():.1f} mm")
w2.metric("Max temperature (township mean)", f"{panel['t_max'].mean():.1f} \u00b0C")
w3.metric("Min temperature (township mean)", f"{panel['t_min'].mean():.1f} \u00b0C")
st.caption(
    "Rainfall and temperature above are the partner's own archived same-day readings for "
    "this township and date (also the same values the SWI model takes as input) -- not a "
    "model prediction."
)

bbox_list = [town["lat_max"], town["lon_min"], town["lat_min"], town["lon_max"]]  # [N, W, S, E]
era5 = era5_reanalysis_means(ERA5_SURFACE_DIR, date, bbox_list)
if era5 is not None:
    st.metric("ERA5 temperature (township mean)", f"{era5['t2m_mean_c']:.1f} \u00b0C")
    st.caption(
        "A second, partner-independent reading: ECMWF ERA5 reanalysis temperature for the "
        "same township and date, not sourced from the (now-retired) partner feed at all. "
        "(ERA5 rainfall isn't shown yet -- the cached value turned out to be a ~6h window, "
        "not a true daily total; see era5_weather.py.)"
    )

st.subheader("Per-pixel predicted SWI")
st.map(panel.rename(columns={"pixel_lat": "lat", "pixel_lon": "lon"})[["lat", "lon", "predicted_swi"]],
       latitude="lat", longitude="lon", size=20)

with st.expander("What this is (and isn't)"):
    st.markdown(
        "- The model, data, and code here are the real pipeline -- this page calls the "
        "same prediction function the production CLI does, on every pick.\n"
        "- The **data is frozen**: it's a copy of the archived historical record, not a "
        "live weather feed (the original partner data source has since been retired). "
        "That's why only a fixed set of dates is offered.\n"
        "- This is an MVP proof-of-concept for a handful of townships, not the full-country, "
        "continuously-updated production service."
    )
