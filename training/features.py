"""Ordered A3CD observations and training-period normalization."""
from dataclasses import dataclass
import numpy as np
import pandas as pd

MARKET_FEATURES = (
    "market_ret_1", "market_ret_5", "market_ret_20", "market_ret_63", "market_ret_126",
    "market_vol_20", "market_vol_63", "market_sma200_gap", "market_drawdown_63",
    "market_intraday_range", "market_overnight_gap",
)
MACRO_FEATURES = (
    "macro_real_gdp_yoy", "macro_core_cpi_yoy", "macro_unemployment_yoy_change",
    "macro_fedfunds", "macro_term_spread", "macro_credit_spread", "macro_gdp_age_days",
)
NEWS_FEATURES = ("lex_growth", "lex_inflation", "lex_policy", "lex_uncertainty")
BASE_FEATURES = MARKET_FEATURES + MACRO_FEATURES + ("event_present", "event_age", "event_count")
FEATURE_NAMES = BASE_FEATURES + NEWS_FEATURES


@dataclass
class Scaler:
    """Use the training median and robust scale, retaining absolute dictionary scores."""
    names: list[str]
    centers: np.ndarray
    scales: np.ndarray

    def __post_init__(self):
        if tuple(self.names) not in (FEATURE_NAMES, BASE_FEATURES):
            raise ValueError("Scaler feature order does not match the A3CD observation schema")
        self.centers = np.asarray(self.centers, dtype=float)
        self.scales = np.asarray(self.scales, dtype=float)
        if self.centers.shape != (len(self.names),) or self.scales.shape != self.centers.shape:
            raise ValueError("Scaler must contain one center and scale per feature")
        if not np.isfinite(self.centers).all() or not np.isfinite(self.scales).all() or (self.scales <= 0).any():
            raise ValueError("Invalid scaler statistics")

    @classmethod
    def fit(cls, training: pd.DataFrame, names=FEATURE_NAMES):
        values = training.loc[:, list(names)].astype(float)
        if values.empty or not np.isfinite(values.to_numpy()).all():
            raise ValueError("Training features must be finite and nonempty")
        centers = values.median()
        scales = (values.quantile(.75) - values.quantile(.25)) / 1.349
        scales = scales.where(scales > 1e-8, values.std(ddof=0))
        scales = scales.where(scales > 1e-8, 1.0)
        for name in set(("event_present", *NEWS_FEATURES)).intersection(names):
            centers[name], scales[name] = 0.0, 1.0
        return cls(list(names), centers.to_numpy(), scales.to_numpy())

    def transform(self, frame: pd.DataFrame) -> np.ndarray:
        values = frame.loc[:, self.names].to_numpy(dtype=float)
        if not np.isfinite(values).all():
            raise ValueError("Observations must contain only finite numeric features")
        return np.ascontiguousarray(np.clip((values - self.centers) / self.scales, -5.0, 5.0))

    def to_dict(self):
        return {"names": list(self.names), "centers": self.centers.tolist(), "scales": self.scales.tolist()}

    @classmethod
    def from_dict(cls, values):
        return cls(list(values["names"]), values["centers"], values["scales"])
