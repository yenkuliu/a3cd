"""Fit the five learned expert ensembles on returns settled by the training cutoff."""
import argparse
from dataclasses import fields
from datetime import date
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
import torch

from .a3cd import TrainingConfig, train
from .dataset import DATA, dataset, inputs
from .features import Scaler
from .meta_policy import MetaConfig, fit_policy
from .panel import training_window
from .ppo import PPOSettings, train_ppo
from .tasks import MarketTasks, build_tasks, load_bars

ROOT = Path(__file__).resolve().parents[1]
METHODS = ("hybrid_a3cd", "full", "joint_soft", "real_only", "hybrid_ppo", "buy_hold")


def write_json(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, allow_nan=False, indent=2) + "\n")


def prepared_tasks(data_dir, cutoff):
    manifest_path = data_dir / "task_manifest.json"
    if not manifest_path.is_file():
        raise ValueError("Supply --ohlc to build market tasks for this dataset")
    manifest = json.loads(manifest_path.read_text())
    if manifest["trainedThrough"] != cutoff:
        raise ValueError("Supply --ohlc to build market tasks for a different cutoff")
    for filename, expected in manifest["sha256"].items():
        digest = hashlib.sha256((data_dir / filename).read_bytes()).hexdigest()
        if digest != expected:
            raise ValueError(f"{filename} differs from the prepared tasks; rebuild with --ohlc")
    with np.load(data_dir / "market_tasks.npz", allow_pickle=False) as arrays:
        tasks = MarketTasks(**{field.name: arrays[field.name] for field in fields(MarketTasks)})
    scaler = Scaler.from_dict(json.loads((data_dir / "task_scaler.json").read_text()))
    return tasks, scaler


def fit(output, config, data_dir, cutoff, seeds, ohlc=None):
    output = Path(output).resolve()
    if output.exists():
        raise FileExistsError(f"Choose a new checkpoint directory: {output}")
    if not seeds or len(set(seeds)) != len(seeds) or any(seed < 0 for seed in seeds):
        raise ValueError("Supply distinct nonnegative seeds")
    if tuple(config["methods"]) != METHODS:
        raise ValueError("The routing configuration must contain the six expert policies in serving order")
    if config["fee"] != TrainingConfig().cost_bps / 10000:
        raise ValueError("Router and expert training must use the same transaction fee")
    cutoff = date.fromisoformat(cutoff).isoformat()
    panel, roles = dataset(data_dir)
    history = training_window(panel, cutoff)
    base_scaler = Scaler.fit(history)
    base_x = inputs(base_scaler, history, roles)
    base_returns = history.risky_return.to_numpy()
    if ohlc is None:
        tasks, task_scaler = prepared_tasks(Path(data_dir), cutoff)
    else:
        tasks, task_scaler = build_tasks(panel, roles, load_bars(ohlc), cutoff)
    # Reserve the two most recent blocks for MetaTrader fine-tuning.
    recent_start = pd.Timestamp(tasks.dates[-2, 0])
    source = history.loc[history.exit_date < recent_start]
    source_x = inputs(task_scaler, source, roles)
    source_returns = source.risky_return.to_numpy()
    torch.set_num_threads(1)
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as temporary:
        root = Path(temporary) / "checkpoints"
        root.mkdir()
        write_json(root / "config.json", {**config, "trainedThrough": cutoff, "seeds": list(seeds)})
        for method in METHODS[:-1]:
            home = root / method
            home.mkdir()
            scaler = base_scaler if method.startswith("hybrid_") else task_scaler
            write_json(home / "scaler.json", scaler.to_dict())
        for seed in seeds:
            anchor, anchor_history = train(source_x, source_returns, seed=seed, config=TrainingConfig(workers=1))
            pd.DataFrame(anchor_history).to_csv(root / "joint_soft" / f"anchor-curve-{seed}.csv.gz", index=False)
            for method in METHODS[:-1]:
                if method == "hybrid_a3cd":
                    policy, trace = train(base_x, base_returns, seed=seed)
                elif method == "hybrid_ppo":
                    policy = train_ppo(base_x, base_returns, seed=seed, settings=PPOSettings())
                    trace = policy.history
                else:
                    cfg = MetaConfig(augment=method != "real_only", tail_weight=.25 if method == "joint_soft" else 1.)
                    policy, trace = fit_policy(
                        tasks.x, tasks.next_x, tasks.returns, seed=seed, config=cfg,
                        terminal=tasks.terminal, valid=tasks.valid, prior_returns=tasks.prior_returns,
                        news_start=18, anchor_weights=anchor._weights if method == "joint_soft" else None,
                    )
                policy.save(root / method / f"seed-{seed}.npz")
                pd.DataFrame(trace).to_csv(root / method / f"curve-{seed}.csv.gz", index=False)
                print(f"Fitted {method} / seed {seed}", flush=True)
        root.rename(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="new directory for checkpoints and training curves")
    parser.add_argument("--config", type=Path, default=ROOT / "checkpoints/config.json")
    parser.add_argument("--data", type=Path, default=DATA, help="folder containing the feature panel and daily role scores")
    parser.add_argument("--cutoff", help="last permitted settlement date (YYYY-MM-DD)")
    parser.add_argument("--seeds", nargs="+", type=int, help="independent seeds for each learned policy")
    parser.add_argument("--ohlc", type=Path, help="daily price-index OHLC CSV for rebuilding the four market views")
    args = parser.parse_args()
    config = json.loads(args.config.read_text())
    fit(args.output, config, args.data, args.cutoff or config["trainedThrough"],
        args.seeds or config["seeds"], args.ohlc)


if __name__ == "__main__":
    main()
