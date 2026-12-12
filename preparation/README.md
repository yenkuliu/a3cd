# Market and news observations

The included feature panel and daily language-model scores can be used directly for fitting and replay. To prepare a different period, supply three inputs.

| Input | Format and timing |
| --- | --- |
| Index quotes | CSV with `date,open,high,low,close` and one row per trading session in chronological order. Supply 200 preceding sessions for rolling statistics and two following opens to settle the last decision. |
| FRED-QD vintages | A directory of extracted monthly CSV snapshots named `FRED-QD_YYYYmM.csv` or `YYYY-MM-qd.csv`. Each file needs `sasdate`, `GDPC1`, `CPILFESL`, `UNRATE`, `FEDFUNDS`, `GS10TB3Mx` and `BAA10YM`. A vintage becomes eligible on the first day of the second month after its label. Year-over-year transformations use two quarters from the same vintage, four quarters apart. |
| News groups | Chronological JSONL with one group per decision day. Each group has a `decision_date` and an ordered `articles` list. Articles have a `title`, optional `excerpt` and `url`, and a timestamp with a UTC offset in `published_at`. Date-only releases may supply `date` and first become eligible the following day. An `available_by` or update timestamp can delay eligibility. Each group needs at least one same-day article published by noon New York time. |

Example news group (fictional):

```json
{"decision_date":"2026-01-05","articles":[{"title":"The central bank cut interest rates.","excerpt":"","published_at":"2026-01-05T08:30:00-05:00"}]}
```

Generate the panel and the daily Ollama roles from the repository root:

```sh
python -m preparation.panel --quotes inputs/quotes.csv --vintages inputs/qd \
  --news inputs/news.jsonl --output outputs/daily_features.csv.gz

python -m preparation.roles --news inputs/news.jsonl --output outputs/roles.csv.gz
```

The role scorer uses the pinned [Ollama configuration](../demo/scorer/method.json) on localhost. It scores each day's ordered titles and excerpts together and caches successful responses by method and input hash. Rerunning the command reuses those responses. See [demo setup](../demo/README.md) for the required model identity. The lexicon keeps each day's strongest positive and negative match per channel and subtracts the two. In the example above, the policy-stance score is −0.5.

## Data sources

The packaged panel covers 2,113 trading sessions from July 2, 2018 to November 25, 2026. Its news signals summarize 4,461 dated items from Wall Street Breakfast, FT News Briefing, BBC Business Daily, the Federal Reserve Board, the US Bureau of Economic Analysis and corporate wire releases. Published feature files contain numerical scores and counts. The demo also includes authored fictional scenarios.

Daily prices use the S&P 500 price index. Macro observations use historical FRED-QD vintages from the Federal Reserve Bank of St. Louis. The GDP age feature counts days from the observed quarter end to the decision date. [S&P 500 index series](https://finance.yahoo.com/quote/%5EGSPC/history/) · [FRED-QD vintages](https://www.stlouisfed.org/research/economists/mccracken/fred-databases)

## Export news for the browser

The demo includes its model and news bundles. To rebuild the browser dictionary and its daily evidence from your source text, generate the model bundle first and then run:

```sh
python -m preparation.browser_news --news inputs/news.jsonl --output outputs/news.json
```

The exporter checks every eligible date's article count and lexicon scores against the model before writing the JSON file.
