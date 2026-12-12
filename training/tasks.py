"""Dated single-index MetaTrader tasks, with next-open execution on each clock.

A block has 64 *shared decision closes* followed by five settlement bars. Each of
the four views starts its decision at the same historical close. Macro releases,
news and coverage stay at their original as-of dates. This tests conditional
price perturbations; the transformed news/price combination is synthetic.
"""
from dataclasses import dataclass

import numpy as np
import pandas as pd

from .dataset import inputs
from .panel import training_window
from .features import MARKET_FEATURES, Scaler


VIEWS = ("original", "shock", "inverse_trend", "stride4")
HORIZONS = (1, 1, 1, 4)
BAR_COLUMNS = ["open", "high", "low", "close"]


@dataclass(frozen=True)
class MarketTasks:
    """Rows are aligned across views; date and position arrays refer to the real panel."""

    x: np.ndarray
    next_x: np.ndarray
    returns: np.ndarray
    prior_returns: np.ndarray
    terminal: np.ndarray
    valid: np.ndarray
    dates: np.ndarray
    positions: np.ndarray
    next_dates: np.ndarray
    entry_dates: np.ndarray
    exit_dates: np.ndarray

    def aligned(self):
        """Flatten blocks into chronological (row, view, feature) training arrays."""
        blocks, _, length = self.returns.shape
        common = self.valid.all(axis=1).ravel()

        def flatten(array):
            rows = array.swapaxes(1, 2)
            return np.ascontiguousarray(rows.reshape((-1,) + rows.shape[2:])[common])

        return {
            "x": flatten(self.x), "x_next": flatten(self.next_x),
            "returns": flatten(self.returns), "prior_returns": flatten(self.prior_returns),
            "terminal": flatten(self.terminal), "dates": self.dates.ravel()[common],
            "positions": self.positions.ravel()[common],
            "block_ids": np.repeat(np.arange(blocks), length)[common],
            "entry_dates": flatten(self.entry_dates), "exit_dates": flatten(self.exit_dates),
            "next_dates": flatten(self.next_dates),
        }


def load_bars(path):
    """Read daily price-index bars with one row per trading session."""
    raw = pd.read_csv(path, float_precision="round_trip", parse_dates=["date"]).set_index("date")
    bars = raw.loc[:, BAR_COLUMNS].astype(float)
    if (bars.empty or bars.index.hasnans or bars.index.has_duplicates
            or not bars.index.is_monotonic_increasing or not np.isfinite(bars).all().all()
            or (bars.low <= 0).any() or (bars.low > bars[["open", "close"]].min(axis=1)).any()
            or (bars.high < bars[["open", "close"]].max(axis=1)).any()):
        raise ValueError("Daily bars must be positive chronological OHLC quotes")
    return bars


def transformed_bars(raw, first, view):
    """Apply the modification starting on first. Earlier bars are genuine warmup.

    For the shock, O'_t/C'_(t-1) is the original observed overnight gap. The
    close-to-close log gain flips sign when positive and above the trailing
    64-day 90th percentile, measured strictly before t. Preserve wick lengths
    relative to the body. Consequently today's shock never changes today's open.

    For the inverse trend, map each level p to C_(first-1)^2 / p and exchange
    high and low. This reverses signed log growth while keeping news in calendar
    order. Cross-sectional top movers and backwards market time in the paper
    require adaptations for the single index and dated external information.
    """
    if view == "original":
        return raw
    start = raw.index.get_loc(first)
    if not isinstance(start, (int, np.integer)) or start < 66:
        raise ValueError("A unique start and at least 66 warmup bars are required")
    out = raw.copy()
    original = raw.iloc[start:]
    anchor = raw.close.iloc[start - 1]
    if view == "inverse_trend":
        out.iloc[start:] = anchor**2 / original[["open", "low", "high", "close"]].to_numpy()
    elif view == "shock":
        previous = raw.close.shift(1)
        cc = np.log(raw.close / previous)
        threshold = cc.shift(1).rolling(64).quantile(.90)
        selected = (cc > 0) & (cc > threshold)
        growth = cc.mask(selected, -cc).iloc[start:].to_numpy()
        close = anchor * np.exp(np.cumsum(growth))
        opening = np.r_[anchor, close[:-1]] * (original.open / previous.iloc[start:]).to_numpy()
        high = np.maximum(opening, close) * (original.high / original[["open", "close"]].max(axis=1)).to_numpy()
        low = np.minimum(opening, close) * (original.low / original[["open", "close"]].min(axis=1)).to_numpy()
        out.iloc[start:] = np.column_stack((opening, high, low, close))
    else:
        raise ValueError(f"Unsupported price transformation {view}")
    return out


def trailing_bars(raw, stride):
    """At t return the OHLC for [t-stride+1,t]. Adjacent bars in a phase are stride apart."""
    if stride == 1:
        return raw
    return pd.DataFrame({
        "open": raw.open.shift(stride - 1), "high": raw.high.rolling(stride).max(),
        "low": raw.low.rolling(stride).min(), "close": raw.close,
    }, index=raw.index)


def technical_features(raw, stride=1):
    """Rebuild the original eleven indicators on each causally ending bar clock."""
    bars = trailing_bars(raw, stride)
    phases = []
    for phase in range(stride):
        day = bars.iloc[phase::stride]
        log_ret = np.log(day.close / day.close.shift())
        cols = {f"market_ret_{window}": np.log(day.close / day.close.shift(window))
                for window in (1, 5, 20, 63, 126)}
        # The same annual volatility unit holds for a 1- or 4-session bar.
        for window in (20, 63):
            cols[f"market_vol_{window}"] = log_ret.rolling(window).std() * np.sqrt(252 / stride)
        cols["market_sma200_gap"] = day.close / day.close.rolling(200).mean() - 1
        cols["market_drawdown_63"] = day.close / day.close.rolling(63).max() - 1
        cols["market_intraday_range"] = np.log(day.high / day.low)
        cols["market_overnight_gap"] = np.log(day.open / day.close.shift())
        phases.append(pd.DataFrame(cols, index=day.index))
    return pd.concat(phases).sort_index().loc[:, list(MARKET_FEATURES)]


def build_tasks(panel, roles, bars, cutoff, length=64, recent_blocks=2):
    """Create disjoint fully settled tasks fitted through an inclusive ISO date.

    Blocks are anchored at the latest eligible settlement with unused oldest
    remainder discarded. The scaler sees only original observations from rows
    whose returns settled strictly before the first recent task. The extra five source bars give every common anchor
    its next decision state and both opening prices, including the stride-4
    view. No cross-block bootstrap is permitted. Prior returns are used solely
    in reward settlement for calculating the drifted pretrade allocation.
    """
    if int(length) != length or length < 5:
        raise ValueError("Task length must be an integer of at least five")
    length = int(length)
    cutoff = pd.Timestamp(cutoff)
    history = training_window(panel, cutoff)
    raw = bars.loc[:cutoff]
    # Exogenous data is needed at the successor close, but not at the exit open.
    source_dates = panel.loc[panel.date <= cutoff, "date"]
    end = min(raw.index[-1], source_dates.iloc[-1])
    dates = pd.DatetimeIndex(source_dates[source_dates <= end])
    raw_idx = raw.index.get_indexer(dates)
    if (raw_idx < 0).any() or not np.all(np.diff(raw_idx) == 1):
        raise ValueError("Non-consecutive panel and raw market clocks")
    if raw_idx[0] < 801:
        raise ValueError("Insufficient left history for 200 compressed bars")

    span = length + max(HORIZONS) + 1
    blocks = len(dates) // span
    if type(recent_blocks) is not int or recent_blocks < 1 or blocks <= recent_blocks:
        raise ValueError("Need at least one early task and the reserved recent tasks")
    starts = np.arange(len(dates) - blocks * span, len(dates), span)
    first_recent_date = dates[starts[-recent_blocks]]
    scaler = Scaler.fit(history.loc[history.exit_date < first_recent_date])
    index_by_date = panel.set_index("date", drop=False)
    by_date = pd.Series(np.arange(len(panel)), index=pd.DatetimeIndex(panel.date))
    original_features = technical_features(raw)
    compressed_features = technical_features(raw, stride=4)
    np.testing.assert_allclose(original_features.loc[dates].to_numpy(),
                               index_by_date.loc[dates, list(MARKET_FEATURES)].to_numpy(),
                               rtol=2e-9, atol=2e-11, err_msg="Published and reconstructed market observations differ")
    stores = {key: [] for key in ("x", "next_x", "returns", "prior_returns", "terminal",
                                  "next_dates", "entry_dates", "exit_dates")}
    all_dates, all_positions = [], []
    anchor_ids = np.arange(length)
    for start in starts:
        block_dates = dates[start:start + span]
        panel_block = index_by_date.loc[block_dates].reset_index(drop=True)
        raw_start = raw_idx[start]
        block_raw = raw.iloc[raw_start - 201:raw_start + span]
        anchors = block_dates[:length]
        all_dates.append(anchors.to_numpy())
        all_positions.append(by_date.loc[anchors].to_numpy())
        views = {key: [] for key in stores}
        for name, horizon in zip(VIEWS, HORIZONS):
            if name == "stride4":
                observed = compressed_features.loc[block_dates]
                prices = block_raw
            elif name == "original":
                observed = original_features.loc[block_dates]
                prices = block_raw
            else:
                prices = transformed_bars(block_raw, anchors[0], name)
                observed = technical_features(prices).loc[block_dates]
            frame = panel_block
            if name != "original":
                frame = panel_block.copy()
                frame.loc[:, list(MARKET_FEATURES)] = observed.to_numpy()
            x = inputs(scaler, frame, roles)
            loc = prices.index.get_indexer(anchors)
            entry = loc + 1
            exit_at = entry + horizon
            opens = prices.open.to_numpy()
            r = opens[exit_at] / opens[entry] - 1
            if name == "original":
                np.testing.assert_allclose(r, frame.risky_return.iloc[:length].to_numpy(),
                                           rtol=1e-8, atol=2e-11)
                # The original transitions use exactly the same published values as the baseline.
                r = frame.risky_return.iloc[:length].to_numpy()
            values = {
                "x": x[anchor_ids], "next_x": x[anchor_ids + horizon],
                "returns": r, "prior_returns": opens[entry] / opens[entry - horizon] - 1,
                "terminal": anchor_ids + horizon >= length,
                "entry_dates": prices.index[entry].to_numpy(), "exit_dates": prices.index[exit_at].to_numpy(),
                "next_dates": block_dates[anchor_ids + horizon].to_numpy(),
            }
            for key, value in values.items():
                views[key].append(value)
        for key in stores:
            stores[key].append(np.stack(views[key]))
    arrays = {key: np.stack(rows) for key, rows in stores.items()}
    for key in ("x", "next_x", "returns", "prior_returns"):
        arrays[key] = arrays[key].astype(np.float32)
        if not np.isfinite(arrays[key]).all():
            raise ValueError(f"Nonfinite values in {key}")
    return MarketTasks(**arrays, valid=np.ones_like(arrays["terminal"]), dates=np.stack(all_dates),
                       positions=np.stack(all_positions)), scaler
