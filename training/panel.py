"""Read daily observations and select settled trading windows."""
from pathlib import Path

import numpy as np
import pandas as pd

from .features import BASE_FEATURES, FEATURE_NAMES, NEWS_FEATURES

DATE_COLUMNS = ("date", "entry_date", "exit_date")
PANEL_COLUMNS = (*DATE_COLUMNS, "risky_return", "news_count", "same_day_count", *FEATURE_NAMES)


def load_panel(path: str | Path, *, require_lexicon=True) -> pd.DataFrame:
    panel = pd.read_csv(path, float_precision="round_trip")
    required = set(PANEL_COLUMNS) if require_lexicon else set(PANEL_COLUMNS).difference(NEWS_FEATURES)
    missing = required.difference(panel.columns)
    if missing:
        raise ValueError(f"Missing panel columns: {sorted(missing)}")
    for key in DATE_COLUMNS:
        panel[key] = pd.to_datetime(panel[key], format="%Y-%m-%d", errors="raise")
    validate_panel(panel, require_lexicon=require_lexicon)
    return panel


def validate_panel(panel: pd.DataFrame, *, require_lexicon=True) -> None:
    if panel.empty or panel.date.isna().any() or panel.date.duplicated().any() or not panel.date.is_monotonic_increasing:
        raise ValueError("Decision dates must be unique, chronological and nonempty")
    names = FEATURE_NAMES if require_lexicon else BASE_FEATURES
    if not np.isfinite(panel.loc[:, list(names)].to_numpy(dtype=float)).all():
        raise ValueError("All decision features must be finite")
    if (panel.date >= panel.entry_date).any() or (panel.entry_date >= panel.exit_date).any():
        raise ValueError("Expected decision close, next open, then settlement open")
    if not np.array_equal(panel.entry_date.iloc[:-1].to_numpy(), panel.date.iloc[1:].to_numpy()):
        raise ValueError("A row is missing from the trading session sequence")
    if not np.array_equal(panel.exit_date.iloc[:-1].to_numpy(), panel.entry_date.iloc[1:].to_numpy(), equal_nan=True):
        raise ValueError("Settlement does not agree with the next entry")
    settled = panel.exit_date.notna()
    if (panel.risky_return.notna() != settled).any() or panel.loc[settled, "entry_date"].isna().any():
        raise ValueError("Each settled interval requires an entry and return")
    returns = panel.loc[settled, "risky_return"]
    if not np.isfinite(returns).all() or (returns <= -1).any():
        raise ValueError("Index returns must be finite and greater than -100%")
    counts = panel[["news_count", "same_day_count"]].to_numpy(dtype=float)
    if (not np.isfinite(counts).all() or (counts < 1).any() or (counts != np.floor(counts)).any()
            or (panel.same_day_count > panel.news_count).any()):
        raise ValueError("Every session needs at least one fresh news article")
    if not ((panel.event_present == 1) & (panel.event_age == 0)).all():
        raise ValueError("Daily news observations must be present and fresh")
    if not np.allclose(panel.event_count, np.log1p(panel.news_count), rtol=0, atol=1e-12):
        raise ValueError("News totals do not match the observation")
    if require_lexicon and ((panel.loc[:, list(NEWS_FEATURES)].abs() > 1).any().any() or (panel.lex_uncertainty < 0).any()):
        raise ValueError("Dictionary scores exceed their valid range")


def training_window(panel: pd.DataFrame, through) -> pd.DataFrame:
    """Training uses only rewards that have fully settled by the cutoff (inclusive)."""
    selected = panel.loc[panel.exit_date <= pd.Timestamp(through)].copy()
    if selected.empty:
        raise ValueError("No settled training observations before the cutoff")
    return selected


def backtest_window(panel: pd.DataFrame, start, end) -> pd.DataFrame:
    """Filter on entry and settlement dates, allowing a prior-day decision to open the window."""
    window = panel.loc[(panel.entry_date >= pd.Timestamp(start)) & (panel.exit_date <= pd.Timestamp(end))].copy()
    if window.empty:
        raise ValueError("The requested backtest has no settled observations")
    return window
