"""Load the decision calendar and align the daily news scores to each close."""
from pathlib import Path

import numpy as np
import pandas as pd

from .panel import load_panel

DATA = Path(__file__).resolve().parent / "data"
ROLE_NAMES = ("impulse", "stress", "evidence")


def dataset(data_dir=DATA):
    data_dir = Path(data_dir)
    panel = load_panel(data_dir / "daily_features.csv.gz")
    roles = pd.read_csv(data_dir / "roles.csv.gz", parse_dates=["date"],
                        float_precision="round_trip").set_index("date")
    if roles.index.has_duplicates or roles.index.hasnans or not roles.index.is_monotonic_increasing:
        raise ValueError("Role dates must be unique and chronological")
    dates = pd.DatetimeIndex(panel.date)
    roles = roles.loc[dates[0]:dates[-1], list(ROLE_NAMES)]
    if not roles.index.equals(dates):
        raise ValueError("Expected one news score on every decision date")
    scores = roles.to_numpy(dtype=float)
    if (not np.isfinite(scores).all() or np.any(np.abs(scores) > 1)
            or np.any(scores[:, 1:] < 0)):
        raise ValueError("Expected impulse in [-1, 1] and stress/evidence in [0, 1]")
    return panel, roles


def inputs(scaler, frame, roles):
    """Append impulse × evidence, stress × evidence, and evidence to the scaled state."""
    values = roles.loc[frame.date, list(ROLE_NAMES)].to_numpy(dtype=float)
    evidence = values[:, 2:3]
    return np.ascontiguousarray(np.column_stack(
        (scaler.transform(frame), values[:, :2] * evidence, evidence)
    ))
