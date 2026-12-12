"""Produce the offline browser model, including causal routing history for news replacements."""
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import pandas as pd

from training.features import FEATURE_NAMES
from .policy import ARCHITECTURE, METHODS


def _actor(weights):
    w, b, head, head_bias = weights
    return {"input": w.T.tolist(), "bias": b.tolist(),
            "output": head[:, :3].T.tolist(), "outBias": head_bias[:3].tolist()}


def _seed(model):
    if hasattr(model, "_weights"):
        return _actor(model._weights)
    if not model.net.split:
        raise ValueError("The browser requires a split market/news encoder")
    tensors = {k: v.detach().cpu().numpy() for k, v in model.state_dict().items()}
    exported = {"cut": model.news_start, "scale": model.config.residual_scale,
                "layers": [tensors[f"net.layers.{i}"].tolist() for i in range(len(model.net.layers))]}
    if model.anchored:
        exported["anchor"] = _actor([tensors["anchor_" + k] for k in ("w", "b", "h", "c")])
    return exported


def export_browser(path, quote_path, bank, frame, roles, raw, routing, ledger):
    """Restrict editable news dates to the last evaluation year; retain the full baseline curve."""
    year = ledger.entry_date.iloc[-1].year
    if year != 2026:
        raise ValueError("The web client and sample stories use 2026")
    annual = ledger.entry_date.dt.year.eq(year).to_numpy()
    editable = np.flatnonzero(ledger.decision_date.dt.year.eq(year))
    if not len(editable):
        raise ValueError("Missing news decision dates for the browser")
    first = int(editable[0])
    year_start = int(np.flatnonzero(annual)[0])
    if first != year_start + 1:
        raise ValueError("Include the preceding year's final close to carry positions into January")
    config = bank.config
    params = config["routing"]
    history_start = max(0, routing.settled[first] - params["window"])
    quotes = pd.read_csv(quote_path, parse_dates=["date"], float_precision="round_trip").set_index("date")
    if (not quotes.index.is_unique or not quotes.index.is_monotonic_increasing
            or not np.isfinite(quotes[["open", "close"]]).all().all()
            or (quotes[["open", "close"]] <= 0).any().any()):
        raise ValueError("Expected positive, finite opening and closing prices on unique chronological dates")
    observations = frame[list(FEATURE_NAMES)].to_numpy()
    signals = roles.loc[frame.date, ["impulse", "stress", "evidence"]].to_numpy()
    previous_return = np.r_[0., ledger.risky_return.to_numpy()[:-1]]
    days = []
    for i in editable:
        row = ledger.iloc[i]
        prior = row.previous_target
        days.append(dict(date=row.decision_date.date().isoformat(), entryDate=row.entry_date.date().isoformat(),
                         exitDate=row.exit_date.date().isoformat(), decisionClose=quotes.at[row.decision_date, "close"],
                         entryOpen=quotes.at[row.entry_date, "open"], exitOpen=quotes.at[row.exit_date, "open"],
                         prior=prior, pretrade=row.pretrade, newsCount=int(frame.news_count.iloc[i]),
                         raw=observations[i].tolist(), roles=signals[i].tolist(),
                         weights=routing.weights[i, int(2 * prior)].tolist(), rawVotes=raw[i].tolist(),
                         settledStop=int(routing.settled[i] - history_start), previousReturn=previous_return[i],
                         marketReturn=row.risky_return))
    last_quote = quotes.loc[days[0]["date"]:days[-1]["date"], "open"]
    # These pre-January, per-prior rewards let the browser recompute the next closes'
    # weights after a story changes an expert's counterfactual trade.
    tape = dict(dates=[ledger.entry_date.iloc[0].date().isoformat(), *ledger.exit_date.dt.strftime("%Y-%m-%d")],
                wealth=[1., *ledger.wealth], yearStart=year_start, firstEditable=first,
                historyOffset=int(first - history_start), payoffs=routing.advantages[history_start:routing.settled[-1]].tolist(),
                targets=ledger.loc[annual, "target"].tolist(),
                votes=ledger.loc[annual, ["p_cash", "p_half", "p_full"]].to_numpy().tolist(),
                params={k: v for k, v in params.items() if k != "vote_power"})
    bundle = dict(version=1, architecture=ARCHITECTURE, methods=METHODS, seeds=config["seeds"],
                  fee=config["fee"], performance=tape, votePower=params["vote_power"],
                  trainedThrough=config["trainedThrough"], features=FEATURE_NAMES,
                  scalers={m: scaler.to_dict() for m, scaler in bank.scalers.items()},
                  models={m: [_seed(p) for p in ensemble] for m, ensemble in bank.ensembles.items()},
                  days=days, opens=[{"date": day.date().isoformat(), "open": value} for day, value in last_quote.items()])
    contents = json.dumps(bundle, separators=(",", ":"), allow_nan=False) + "\n"
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as handle:
        temp = Path(handle.name)
        try:
            handle.write(contents)
            handle.close()
            temp.chmod(path.stat().st_mode & 0o777 if path.exists() else 0o644)
            temp.replace(path)
        finally:
            temp.unlink(missing_ok=True)
