# A3CD Newsroom

Replace the news available to the policy on a historical trading day with one fictional article. The simulator reruns the decision and subsequent portfolio path on the same market prices. It supports Traditional Chinese and English.

## Run locally

From the repository root:

```sh
python3 demo/serve.py
```

Open [A3CD Newsroom](http://127.0.0.1:8765/). Use `--port` to choose a different local port. The server and the 15 sample stories work without network access or Python packages. The browser loads all fonts and model assets from the server.

On macOS you can also double-click `launch.command`. Keep its terminal window open while using the demo.

## Use the simulator

1. Choose a sample to run it immediately, or select **Write your own**. For a custom scenario, choose a date, enter a headline, optionally add a summary, and select **Simulate replacement**. The lexicon recognizes English text.
2. Read the two target holdings in **Allocation decision**. The chart in the upper right shows the original and replacement policies’ cumulative net returns through November 27, 2026, together with their difference in percentage points.
3. Open **Model trace** and select a region of the interactive diagram to see news features, individual expert probabilities, the weighted vote, or the target allocation. **Play diagram** replays the sequence. The [architecture figure](dist/assets/architecture.pdf) shows the policy heads and routing equations.

The 226 eligible publication dates span January 2 through November 24, 2026. Publication is assumed to precede the noon Eastern cutoff. A single story replaces the entire bundle for that date. At the next open the strategy trades to the target and pays a five-basis-point fee on the amount traded. Later trading days use their historical news and the simulated account’s evolving holdings and settled expert scores. The 2026 chart includes the position carried into the first session. The separate 2024–26 value covers the entire available account history.

## News scoring

Each packaged sample includes the three Ollama labels for its exact headline and summary. The browser verifies the input digest before applying those labels. Custom text receives a live semantic score when the local Ollama API at `127.0.0.1:11434` reports the runtime and model digest specified in [the scorer configuration](scorer/method.json). The supplied configuration uses `llama3.1:latest`. With the scorer unavailable, the simulator uses the article’s lexicon and coverage features and masks the three semantic inputs. The news panel identifies the scoring mode.

## Files

| Path | Purpose |
| --- | --- |
| `dist/model-data.json` | Expert weights, feature scalers, replay inputs, fee and routing configuration |
| `dist/assets/news.json` | Lexicon expressions and historical article coverage and signals |
| `dist/assets/scenarios.json` | Fictional stories and their verified single-article scores |
| `dist/model.js`, `dist/performance.js` | Expert inference, routing, execution and account replay |
| `dist/news.js`, `scorer/method.json` | Lexicon matching, semantic scoring and input verification |
| `dist/flow.js`, `dist/schematic.js` | Interactive decision trace |
| `dist/fonts/` | Locally served typefaces and their licenses |

## Verify the samples

Run `node demo/tools/verify_news.mjs` with Node.js 22 or newer. It checks the eligible dates, lexicon, recorded article scores, allocations, and the effect of holding semantic inputs fixed.

To refresh the sample scores with the pinned local Ollama installation, run `python3 demo/cache_scenarios.py`. The updater verifies the resulting decisions before replacing the sample file.
