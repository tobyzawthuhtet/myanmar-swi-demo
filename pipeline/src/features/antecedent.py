"""Antecedent-weather features: per-pixel trailing means of a few partner weather variables
(src/domain.py::ANTECEDENT_SPECS) over the calendar days up to and including each row's own day.

Pure pandas/numpy, no I/O -- the callers (src/features/build_features.py for inference,
src/model/train.py for training) decide where the surrounding days come from:
  training    -- the training panel itself (every real date, all pixels);
  inference   -- the panel's own day(s) plus `history`, the days just before them, read from the
                 on-disk raw archive (build_features._load_archive_history()).
Both go through add_antecedent_features(), so a feature means the same thing in both places.
"""
from typing import Dict, Optional

import numpy as np
import pandas as pd

from src.domain import ANTECEDENT_SPECS

PIXEL_ID_MULTIPLIER = 1000  # pixel_row * 1000 + pixel_col; grids here are at most 199 x 101


def pixel_id(panel: pd.DataFrame) -> np.ndarray:
    """One integer per pixel WITHIN a request's cropped grid (same for every day of it)."""
    return panel["pixel_row"].to_numpy() * PIXEL_ID_MULTIPLIER + panel["pixel_col"].to_numpy()


def antecedent_col_name(variable: str, days: int) -> str:
    return f"{variable}_m{days}d"


def add_antecedent_features(
    panel: pd.DataFrame, date_col: str, history: Optional[Dict[str, pd.DataFrame]] = None,
) -> pd.DataFrame:
    """Returns `panel` plus one column per ANTECEDENT_SPECS entry.

    `date_col` names the panel's datetime column (`date` in training, `forecast_date` for a
    forecast panel). `history` maps a source variable to a wide DataFrame (index = earlier
    dates, columns = pixel ids from pixel_id()); it supplies days before the panel's own and
    is ignored for any date the panel already covers. A window averages the days that exist in
    the calendar window [d - days + 1, d] and skips the missing ones."""
    if panel.empty:
        return panel.assign(**{antecedent_col_name(v, d): np.nan for v, d in ANTECEDENT_SPECS})

    dates = pd.DatetimeIndex(pd.to_datetime(panel[date_col])).normalize()
    pids = pixel_id(panel)
    new_cols = {}
    for variable in dict.fromkeys(v for v, _ in ANTECEDENT_SPECS):  # each source variable once, in order
        own = pd.DataFrame({"date": dates, "pid": pids, "v": panel[variable].to_numpy()}).pivot(
            index="date", columns="pid", values="v",
        )
        wide = own
        if history is not None and variable in history:
            earlier = history[variable]
            earlier = earlier[~earlier.index.isin(own.index)]
            wide = pd.concat([earlier, own]).sort_index()
        calendar = pd.date_range(wide.index.min(), wide.index.max())
        wide = wide.reindex(calendar)
        date_pos = wide.index.get_indexer(dates)
        col_pos = wide.columns.get_indexer(pids)
        for var, days in ANTECEDENT_SPECS:
            if var != variable:
                continue
            rolled = wide.rolling(days, min_periods=1).mean().to_numpy()
            new_cols[antecedent_col_name(var, days)] = rolled[date_pos, col_pos]
    return panel.assign(**new_cols)
