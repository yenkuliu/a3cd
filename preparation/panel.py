"""Build an A3CD panel from daily OHLC, dated FRED-QD releases and timestamped news groups."""
import argparse
import json
import re
from datetime import datetime, time, timedelta
from pathlib import Path
from tempfile import NamedTemporaryFile
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from training.panel import PANEL_COLUMNS, validate_panel
from .lexicon import score_documents

NY = ZoneInfo("America/New_York")
SERIES = {
    "macro_real_gdp_yoy": ("GDPC1", "log_growth"),
    "macro_core_cpi_yoy": ("CPILFESL", "log_growth"),
    "macro_unemployment_yoy_change": ("UNRATE", "difference"),
    "macro_fedfunds": ("FEDFUNDS", "level"),
    "macro_term_spread": ("GS10TB3Mx", "level"),
    "macro_credit_spread": ("BAA10YM", "level"),
}
VINTAGE_FILE = re.compile(r"(?:FRED-QD_(\d{4})m(\d{1,2})|(\d{4})-(\d{2})-qd)\.csv", re.I)


def _session(value):
    stamp = pd.Timestamp(value)
    if pd.isna(stamp) or stamp.tz is not None or stamp != stamp.normalize():
        raise ValueError(f"Expected a local session date: {value!r}")
    return stamp


def _published(value):
    stamp = pd.Timestamp(value)
    if pd.isna(stamp) or stamp.tz is None:
        raise ValueError(f"News timestamps need a UTC offset: {value!r}")
    return stamp.tz_convert(NY)


def score_group(day, articles, previous_cutoff=None):
    """Score the supplied daily briefings, checking availability by noon in New York."""
    day = _session(day)
    cutoff = pd.Timestamp(datetime.combine(day.date(), time(12), NY))
    same_day = 0
    texts = []
    for article in articles:
        publication = _published(article["published_at"]) if article.get("published_at") else None
        if publication is not None:
            available = publication
            if article.get("date") and _session(article["date"]).date() != publication.date():
                raise ValueError("Article date disagrees with its publication timestamp")
            same_day += int(publication.date() == day.date())
        else:
            # A date-only release first qualifies after its entire publication day has passed.
            next_day = _session(article["date"]).date() + timedelta(days=1)
            available = pd.Timestamp(datetime.combine(next_day, time(), NY))
        for key in ("available_by", "modified_at", "last_modified_at", "updated_at"):
            if article.get(key):
                available = max(available, _published(article[key]))
        if available > cutoff or (previous_cutoff is not None and available <= previous_cutoff):
            raise ValueError(f"News falls outside the availability window ending {cutoff}")
        title = article["title"]
        if not title.strip():
            raise ValueError("Each news item needs a headline")
        texts.append(title + ". " + article.get("excerpt", ""))
    if same_day < 1:
        raise ValueError(f"No same-day timestamped news by noon on {day.date()}")
    scores = score_documents(texts)
    return {
        "date": day, "news_count": len(texts), "same_day_count": same_day,
        "event_present": 1.0, "event_age": 0.0, "event_count": np.log1p(len(texts)),
        **{"lex_" + name: value for name, value in scores.items()},
    }


def iter_groups(path):
    """Yield the daily feature row and its ordered, availability-checked articles."""
    seen_urls = set()
    previous_cutoff = None
    with Path(path).open(encoding="utf-8") as stream:
        for line in stream:
            if not line.strip():
                continue
            group = json.loads(line)
            day = _session(group["decision_date"])
            cutoff = pd.Timestamp(datetime.combine(day.date(), time(12), NY))
            if previous_cutoff is not None and cutoff <= previous_cutoff:
                raise ValueError("News groups must be chronological and unique")
            if group.get("cutoff") and _published(group["cutoff"]) != cutoff:
                raise ValueError(f"Unexpected cutoff for {day.date()}")
            for article in group["articles"]:
                url = article.get("url")
                if url and url in seen_urls:
                    raise ValueError(f"Duplicate news item on {day.date()}")
                if url:
                    seen_urls.add(url)
            yield score_group(day, group["articles"], previous_cutoff), group["articles"]
            previous_cutoff = cutoff
    if previous_cutoff is None:
        raise ValueError("No news groups supplied")


def _vintage_row(path, month):
    raw = pd.read_csv(path, dtype=str, encoding="utf-8-sig")
    is_observation = raw["sasdate"].str.fullmatch(r"\d{1,2}/\d{1,2}/\d{4}", na=False)
    quarters = raw.loc[is_observation].copy()
    quarters.index = pd.to_datetime(quarters["sasdate"], format="%m/%d/%Y").dt.to_period("Q")
    if quarters.index.has_duplicates:
        raise ValueError(f"Duplicate quarter in {path.name}")
    eligible_from = (month + 2).start_time
    row = {"eligible_from": eligible_from}
    for feature, (series, how) in SERIES.items():
        values = pd.to_numeric(quarters[series], errors="coerce").dropna().sort_index()
        if values.empty:
            raise ValueError(f"No published {series} in {path.name}")
        latest = values.index[-1]
        if latest.end_time.normalize() > month.end_time.normalize():
            raise ValueError(f"Future quarter in {path.name}")
        value = values.iloc[-1]
        if how != "level":
            if latest - 4 not in values.index:
                raise ValueError(f"Missing year-ago {series} in {path.name}")
            old = values.loc[latest - 4]
            value = 100 * np.log(value / old) if how == "log_growth" else value - old
        row[feature] = value
        if series == "GDPC1":
            row["gdp_quarter_end"] = latest.end_time.normalize()
    return row


def read_vintages(directory):
    rows = []
    for path in sorted(Path(directory).glob("*.csv")):
        match = VINTAGE_FILE.fullmatch(path.name)
        if match:
            year, month = (match[1], match[2]) if match[1] else (match[3], match[4])
            rows.append(_vintage_row(path, pd.Period(year=int(year), month=int(month), freq="M")))
    if not rows:
        raise ValueError("No monthly FRED-QD release files found")
    frame = pd.DataFrame(rows).sort_values("eligible_from")
    if frame.eligible_from.duplicated().any():
        raise ValueError("More than one FRED-QD snapshot for a vintage month")
    return frame


def read_market(path):
    cols = ["date", "open", "high", "low", "close"]
    prices = pd.read_csv(path, usecols=cols, float_precision="round_trip")
    if prices.empty:
        raise ValueError("No OHLC observations supplied")
    prices["date"] = prices["date"].map(_session)
    q = prices[["open", "high", "low", "close"]].astype(float)
    if (not np.isfinite(q.to_numpy()).all() or (q <= 0).any().any()
            or (q.low > q[["open", "close"]].min(axis=1)).any()
            or (q.high < q[["open", "close"]].max(axis=1)).any()):
        raise ValueError("Invalid OHLC observations")
    if not prices.date.is_monotonic_increasing or prices.date.duplicated().any():
        raise ValueError("OHLC dates must be unique and chronological")

    frame = prices[["date"]].copy()
    one_day = np.log(q.close / q.close.shift(1))
    for window in (1, 5, 20, 63, 126):
        frame[f"market_ret_{window}"] = np.log(q.close / q.close.shift(window))
    for window in (20, 63):
        frame[f"market_vol_{window}"] = one_day.rolling(window).std(ddof=1) * np.sqrt(252)
    frame["market_sma200_gap"] = q.close / q.close.rolling(200).mean() - 1
    frame["market_drawdown_63"] = q.close / q.close.rolling(63).max() - 1
    frame["market_intraday_range"] = np.log(q.high / q.low)
    frame["market_overnight_gap"] = np.log(q.open / q.close.shift(1))
    frame["entry_date"] = frame.date.shift(-1)
    frame["exit_date"] = frame.date.shift(-2)
    frame["risky_return"] = q.open.shift(-2) / q.open.shift(-1) - 1
    return frame


def prepare_panel(quotes, vintages, news):
    market = read_market(quotes)
    groups = pd.DataFrame(row for row, _ in iter_groups(news))
    sessions = market.date[market.date.between(groups.date.iloc[0], groups.date.iloc[-1])]
    if not np.array_equal(sessions.to_numpy(), groups.date.to_numpy()):
        raise ValueError("Require one news group for each consecutive market decision date")
    frame = market.merge(groups, on="date", validate="one_to_one", sort=False)
    frame = pd.merge_asof(frame, read_vintages(vintages), left_on="date", right_on="eligible_from")
    frame["macro_gdp_age_days"] = (frame.date - frame.gdp_quarter_end).dt.days
    result = frame.loc[:, list(PANEL_COLUMNS)]
    validate_panel(result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("quotes", "vintages", "news", "output"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    args = parser.parse_args()
    if not args.output.name.endswith((".csv", ".csv.gz")):
        parser.error("output must end with .csv or .csv.gz")
    result = prepare_panel(args.quotes, args.vintages, args.news)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with NamedTemporaryFile(dir=args.output.parent, delete=False) as stream:
            temporary = Path(stream.name)
            compression = {"method": "gzip", "mtime": 0} if args.output.suffix == ".gz" else None
            result.to_csv(stream, index=False, float_format="%.17g", compression=compression)
        temporary.replace(args.output)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    print(f"Wrote {len(result):,} decision rows to {args.output}")


if __name__ == "__main__":
    main()
