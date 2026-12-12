"""Replay a fitted expert bank or export its browser bundle."""
import argparse
from pathlib import Path

import pandas as pd
import torch

from training.dataset import dataset
from training.panel import backtest_window
from .backtest import ledger, period_summary
from .export import export_browser
from .policy import ExpertBank, route


ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("backtest", "export-demo"), default="backtest", nargs="?")
    parser.add_argument("--data", type=Path, default=ROOT / "training/data", help="panel and news role directory")
    parser.add_argument("--checkpoints", type=Path, default=ROOT / "checkpoints")
    parser.add_argument("--start", help="start a fresh account at or after this entry date (inclusive)")
    parser.add_argument("--end", help="last settlement date (inclusive)")
    parser.add_argument("--ledger", type=Path, help="save all daily positions, votes, fees and returns as CSV")
    parser.add_argument("--output", type=Path, help="destination for export-demo (default: demo/dist/model-data.json)")
    parser.add_argument("--quotes", type=Path, default=ROOT / "data/quotes.csv.gz", help="execution quotes for export-demo")
    args = parser.parse_args()
    if args.output and args.action != "export-demo":
        parser.error("--output is for export-demo; use --ledger to save a backtest")
    torch.set_num_threads(1)
    bank = ExpertBank.load(args.checkpoints)
    panel, roles = dataset(args.data)
    cutoff = pd.Timestamp(bank.config["trainedThrough"])
    start = pd.Timestamp(args.start) if args.start else cutoff + pd.Timedelta(days=1)
    if start <= cutoff:
        parser.error("The backtest entry date must be after the model's training cutoff")
    end = pd.Timestamp(args.end) if args.end else panel.exit_date.max()
    frame = backtest_window(panel, start, end)
    raw = bank.votes(frame, roles)
    routing = route(frame, raw, bank.config)
    results = ledger(frame, routing.votes, bank.config["fee"])
    if args.ledger:
        args.ledger.parent.mkdir(parents=True, exist_ok=True)
        results.to_csv(args.ledger, index=False)
    if args.action == "export-demo":
        path = args.output or ROOT / "demo/dist/model-data.json"
        export_browser(path, args.quotes, bank, frame, roles, raw, routing, results)
        print("Browser bundle:", path)
    print(period_summary(results).to_string(float_format=lambda x: f"{x:.6f}"))


if __name__ == "__main__":
    main()
