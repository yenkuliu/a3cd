"""Continuous open-to-open portfolio evaluation, including position drift and trading fees."""
import numpy as np
import pandas as pd

from training.policy import POSITIONS, rebalance_factor


def ledger(frame, probabilities, fee):
    """Account opens in cash. Each target is a fraction of equity left after the fee."""
    if len(frame) == 0 or probabilities.shape != (len(frame), 3, 3):
        raise ValueError("Expected one three-by-three policy table per market close")
    market = frame.risky_return.to_numpy(dtype=float)
    if not np.isfinite(market).all() or (market <= -1.).any():
        raise ValueError("Open-to-open returns must be settled and greater than -100%")
    prior_index = 0
    indices = np.empty(len(frame), dtype=int)
    for i, votes in enumerate(probabilities):
        indices[i] = prior_index
        prior_index = int(votes[prior_index].argmax())
    selected = probabilities[np.arange(len(frame)), indices]
    target = POSITIONS[selected.argmax(axis=1)]
    gross = 1. + target * market
    pretrade = np.r_[0., (target * (1. + market) / gross)[:-1]]
    after_fee = rebalance_factor(target, pretrade, fee)
    net_return = after_fee * gross - 1.
    result = frame[["date", "entry_date", "exit_date"]].reset_index(drop=True).rename(columns={"date": "decision_date"})
    turnover = np.abs(after_fee * target - pretrade)
    result = result.assign(previous_target=POSITIONS[indices], target=target, pretrade=pretrade,
                           risky_return=market, turnover=turnover, fee=fee * turnover,
                           net_return=net_return, wealth=np.cumprod(1. + net_return))
    result[["p_cash", "p_half", "p_full"]] = selected
    return result


def metrics(rows):
    """Performance over the supplied contiguous portion of a ledger, retaining carried positions."""
    net = rows.net_return.to_numpy()
    wealth = np.cumprod(1. + net)
    peak = np.maximum.accumulate(np.r_[1., wealth])[1:]
    volatility = np.std(net, ddof=1) if len(net) > 1 else 0.
    return {"sessions": len(net), "net_return": wealth[-1] - 1.,
            "sharpe": np.sqrt(252.) * np.mean(net) / volatility if volatility > 1e-12 else 0.,
            "max_drawdown": np.min(wealth / peak - 1.)}


def period_summary(results):
    report = [dict(period="continuous", **metrics(results))]
    for year, group in results.groupby(results.entry_date.dt.year):
        report.append(dict(period=str(year), **metrics(group)))
    return pd.DataFrame(report).set_index("period")
