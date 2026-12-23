"""Renders prediction (and, when ground truth is available, actual/difference) maps as PNGs.

Ported from soil_moisture_pipeline/src/outputs/map_renderer.py, retitled for this
pipeline's target (partner Soil Water Index, not ERA5 swvl1).
"""
import os

import matplotlib

matplotlib.use("Agg")  # non-interactive: this runs from a CLI, not a notebook

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def render_prediction_map(predicted: np.ndarray, date: pd.Timestamp, path: str, *, title: str = None) -> None:
    fig, ax = plt.subplots(figsize=(6, 6))
    im = ax.imshow(predicted, cmap="YlGnBu")
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_title(title or f"Predicted Soil Water Index -- {date.date()}")
    fig.colorbar(im, ax=ax, shrink=0.8, label="SWI")
    plt.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def render_comparison_maps(predicted: np.ndarray, actual: np.ndarray, date: pd.Timestamp, out_dir: str) -> list:
    difference = predicted - actual
    vmin = float(np.nanmin([np.nanmin(predicted), np.nanmin(actual)]))
    vmax = float(np.nanmax([np.nanmax(predicted), np.nanmax(actual)]))
    diff_abs_max = float(np.nanmax(np.abs(difference)))
    diff_abs_max = diff_abs_max if diff_abs_max > 0 else 1e-6

    paths = []
    for name, array, kwargs in [
        ("actual", actual, {"vmin": vmin, "vmax": vmax, "cmap": "YlGnBu"}),
        ("predicted", predicted, {"vmin": vmin, "vmax": vmax, "cmap": "YlGnBu"}),
        ("difference", difference, {"vmin": -diff_abs_max, "vmax": diff_abs_max, "cmap": "RdBu_r"}),
    ]:
        fig, ax = plt.subplots(figsize=(6, 6))
        im = ax.imshow(array, **kwargs)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_title(f"{name.capitalize()} Soil Water Index -- {date.date()}")
        fig.colorbar(im, ax=ax, shrink=0.8, label="SWI" if name != "difference" else "difference")
        plt.tight_layout()
        out_path = os.path.join(out_dir, f"map_{name}_{date.date()}.png")
        fig.savefig(out_path, dpi=150)
        plt.close(fig)
        paths.append(out_path)
    return paths
