# Training the experts

Run from the repository root after installing the Python dependencies. The default fit trains three seeds for each of the five learned experts. Buy-and-hold always assigns probability one to full equity.

```sh
python -m training.fit --output artifacts/fitted
```

For a single-seed run, append `--seeds 191`. Each method directory contains a fitted scaler, a NumPy checkpoint and a learning curve for each seed. The root `config.json` carries the cutoff, seeds, expert order and routing parameters. Choose a new output directory for each fit.

| Expert | Inputs and training |
| --- | --- |
| Hybrid A3CD | Market, macro, dictionary and evidence-weighted language signals. Three asynchronous workers collect 24-step rollouts. For every observed interval, the actor evaluates the immediate rewards of all three allocations and samples the trajectory used for its continuation estimate. |
| Hybrid PPO | The same state and three allocations. Eight rollout lanes, generalized advantage estimates and clipped policy updates, with a budget of 13,824 environment transitions. |
| MetaTrader Full | Separate market/macro and gated news projections. The critic learns across four aligned market views with a worst-case Bellman target. A final adaptation stage uses the two most recent training blocks. |
| MetaTrader Joint Soft | A frozen, earlier-trained A3CD anchor plus a bounded learned residual. A quarter of the gap between the nominal and worst-view target enters the critic update. |
| MetaTrader Real Only | The MetaTrader actor and adaptation schedule trained on the original price path. |

The training cutoff is December 31, 2023. Only returns settled by the cutoff enter the objectives. The packaged checkpoints use seeds 191, 223 and 251. The A3CD incumbent applies updates as workers finish, so thread scheduling affects newly fitted weights even with fixed seeds. Use the bundled checkpoints for the published replay.

## Data and preprocessing

- `data/daily_features.csv.gz` contains the market close date, entry and settlement dates, open-to-open simple return, news counts and 25 observed features. The prepared panel runs from July 2, 2018 through November 25, 2026.
- `data/roles.csv.gz` holds the daily language model scores aligned to these closes. The network receives impulse × evidence, stress × evidence and evidence as three additional inputs. Its final conditioning input is the previous target allocation.
- `data/market_tasks.npz` contains 20 chronological blocks. Each block has 64 aligned decision dates across the observed, positive-shock reversal, inverse-trend and four-session views. Every view carries the original dated news and macro releases. `task_scaler.json` contains the robust scaler fitted before the first recent block. `task_manifest.json` records file hashes and the settlement cutoff.

To build the four market views from daily index bars as part of a fit, supply a CSV with columns `date,open,high,low,close`. It must use the panel’s trading calendar and include at least 801 sessions before the first panel date for the 200-bar indicator on the four-session clock. The untransformed technical features and realized returns are checked against the panel. For another period, supply a prepared feature panel and aligned role scores with the same filenames and columns under `--data`.

```sh
python -m training.fit --output artifacts/rebuilt --data training/data --ohlc /path/to/ohlc.csv --cutoff 2023-12-31
```
