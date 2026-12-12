# A3CD with Dynamic Expert Routing

A3CD chooses a daily S&P 500 allocation of **0%, 50%, or 100%**. A base actor reads market conditions, macroeconomic releases and the day's news. A router can shift part of its vote to other policies using the outcomes of trades that have already settled.

![A3CD architecture showing the policy bank, evidence-weighted news inputs and routing from settled trades](demo/dist/assets/architecture.png)

## Try the newsroom

From the repository root, start the local server with Python 3:

```sh
python3 demo/serve.py
```

Open [A3CD Newsroom](http://127.0.0.1:8765/). Choose one of 15 fictional stories or write your own. The story replaces all news on its publication date. Click a stage of the interactive diagram to inspect the scores and expert votes, then read the **2026 cumulative net return** to see the effect on the portfolio. The 226 selectable publication dates run from January 2 through November 24, 2026.

The demo includes the fitted weights and recorded scores for the examples and runs offline with the Python standard library. Custom headlines can use local Ollama for a fresh semantic score. When the scorer is unavailable, the app uses dictionary signals and marks the semantic inputs as unavailable. [Demo setup](demo/README.md)

## Replay the fitted policy

The Python training and backtest use Python 3.12, NumPy, pandas and PyTorch. From the repository root:

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m a3cd_router backtest --ledger outputs/ledger.csv
```

Each ledger row records the decision date, entry and settlement dates, target, action probabilities, turnover, net return and wealth. The policy observes the close, trades at the next open and marks the position at the following open. The account pays five basis points on stock traded, earns zero interest on cash and uses a price index that excludes dividends.

| Historical replay | Settled intervals | Cumulative net return |
| --- | ---: | ---: |
| January 2, 2024 – November 27, 2026 | 729 | +82.07% |
| January 2 – November 27, 2026, carrying the position and router history into January | 227 | +9.61% |

These figures describe a retrospective backtest with the supplied checkpoints fitted through December 31, 2023. The default command reports both periods. Passing `--start` opens a new account with an empty routing history.

## How the policy works

1. **Encode the close.** Eleven market features, seven FRED-QD features and seven news coverage and dictionary features describe the session. Ollama supplies three more inputs: short-term market impact multiplied by evidence, systemic stress multiplied by evidence, and evidence itself. Each learned policy also conditions on the previous target holding.
2. **Get expert votes.** The bank contains a hybrid A3CD base policy, hybrid PPO, three MetaTrader-style policies and a fixed buy-and-hold policy. Each of the five learned experts averages the probabilities from three fitted seeds. The MetaTrader variants use four market views, a bounded residual over an A3CD anchor, or real-market training, depending on the expert.
3. **Route using settled trades.** For each alternative and previous holding, the router compares the utility of its proposed trades with that of the base policy over the latest 24 settled intervals. Transaction costs, downside and estimation uncertainty reduce the scores. With fewer than ten observations or no positive score, the base policy receives the entire vote. As evidence accumulates, eligible alternatives share up to 30.83% of the vote.
4. **Choose a holding.** The router sharpens the alternative policies' action probabilities, combines them with the base distribution, and selects the allocation with the largest weighted vote. Each account carries its own holdings and updates its routing history as new outcomes settle.

[Architecture figure (PDF)](demo/dist/assets/architecture.pdf) · [Routing configuration](checkpoints/config.json) · [Policy implementation](a3cd_router/policy.py)

## Train and evaluate

```sh
python -m training.fit --output outputs/fitted
python -m a3cd_router backtest --checkpoints outputs/fitted --ledger outputs/fitted-ledger.csv
```

A full fit produces fifteen checkpoints and their training curves. The base A3CD uses three asynchronous workers, so a fresh fit can differ with thread scheduling even when the seeds match. Use the supplied checkpoints to reproduce the table above. To regenerate the browser bundle from those checkpoints:

```sh
python -m a3cd_router export-demo --output demo/dist/model-data.json
```

[Training methods and controls](training/README.md) · [Prepare a new dataset](preparation/README.md)

## Verify

```sh
python -m unittest discover -s tests
node demo/tools/verify_news.mjs
```

The Python checks cover the historical allocation path, return accounting and the decision-time news cutoff. The browser-model check requires Node.js 22 or later and exercises the news examples and their allocation changes.
