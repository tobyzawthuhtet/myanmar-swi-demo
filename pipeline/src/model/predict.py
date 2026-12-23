"""Loads the persisted model artifact and predicts.

load_model() and its module-level cache are ported verbatim from partner_swi_pixel_pipeline/
src/model/predict.py; predict() adds the stored per-pixel climatology back to the model's
anomaly output and clips to the documented SWI range (same fix as that sibling)."""
from pathlib import Path
from typing import Optional, Tuple

import joblib
import numpy as np
import pandas as pd

from src.domain import ANTECEDENT_COLS, TARGET_VALID_RANGE
from src.features.build_features import build_X
from src.model.climatology import climatology_for

_cache: Optional[Tuple[Path, dict]] = None


def clear_cache() -> None:
    global _cache
    _cache = None


def load_model(path: str) -> dict:
    global _cache
    resolved = Path(path)
    if _cache is not None and _cache[0] == resolved:
        return _cache[1]
    if not resolved.exists():
        raise FileNotFoundError(
            f"No trained model artifact at {resolved}. Run `python scripts/train_model.py` first."
        )
    artifact = joblib.load(resolved)
    _cache = (resolved, artifact)
    return artifact


def predict(artifact: dict, panel: pd.DataFrame) -> np.ndarray:
    """SWI for every row of `panel`, in the partner's [-1, 2] range. Artifacts trained
    before the anomaly design have no "climatology" and predict SWI directly."""
    needed = [c for c in ANTECEDENT_COLS if c in artifact["trained_columns"]]
    missing = [c for c in needed if c not in panel.columns]
    if missing:
        # build_X would otherwise reindex them in as zeros, silently.
        raise ValueError(f"Panel lacks the antecedent feature columns {missing} the model was trained with.")
    X = build_X(panel, trained_columns=artifact["trained_columns"])
    values = artifact["model"].predict(X.values)
    climatology = artifact.get("climatology")
    if climatology is not None:
        values = values + climatology_for(panel, climatology)
    return np.clip(values, *TARGET_VALID_RANGE)
