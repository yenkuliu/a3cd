"""Seed ensembles and position-specific routing from settled counterfactual returns."""
from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np

from training.dataset import inputs
from training.features import Scaler
from training.meta_policy import MetaPolicy
from training.policy import Policy, POSITIONS, rebalance_factor
from training.ppo import load_ppo


ARCHITECTURE = "dynamic-expert-routing"
METHODS = ("hybrid_a3cd", "full", "joint_soft", "real_only", "hybrid_ppo", "buy_hold")


@dataclass(frozen=True)
class ExpertBank:
    """Learned experts supply action distributions for each possible previous target."""

    config: dict
    scalers: dict
    ensembles: dict

    @classmethod
    def load(cls, directory):
        directory = Path(directory)
        config = json.loads((directory / "config.json").read_text())
        if config["architecture"] != ARCHITECTURE or tuple(config["methods"]) != METHODS:
            raise ValueError("Incompatible expert bank configuration")
        seeds = config["seeds"]
        if not seeds or len(set(seeds)) != len(seeds):
            raise ValueError("Expert seeds must be distinct and nonempty")
        scalers, ensembles = {}, {}
        for method in METHODS[:-1]:
            folder = directory / method
            scalers[method] = Scaler.from_dict(json.loads((folder / "scaler.json").read_text()))
            loader = {"hybrid_a3cd": Policy.load, "hybrid_ppo": load_ppo}.get(method, MetaPolicy.load)
            ensembles[method] = [loader(folder / f"seed-{seed}.npz") for seed in seeds]
        return cls(config, scalers, ensembles)

    def votes(self, frame, roles):
        """Build [session, previous target, expert, action] probabilities."""
        votes = []
        for name, ensemble in self.ensembles.items():
            observations = inputs(self.scalers[name], frame, roles)
            votes.append(np.mean([p.probability_table(observations) for p in ensemble], axis=0))
        votes.append(np.broadcast_to([0., 0., 1.], (len(frame), 3, 3)))
        return np.stack(votes, axis=2)


@dataclass(frozen=True)
class Routing:
    votes: np.ndarray
    weights: np.ndarray
    advantages: np.ndarray
    settled: np.ndarray


def route(frame, expert_votes, config):
    """Compute mixtures at each close. A payoff can enter its window at the exit open."""
    params = config["routing"]
    fee = config["fee"]
    if (expert_votes.shape != (len(frame), 3, len(METHODS), 3)
            or not np.isfinite(expert_votes).all() or np.any(expert_votes < 0.)
            or not np.allclose(expert_votes.sum(axis=-1), 1., rtol=0., atol=1e-7)):
        raise ValueError("Expected normalized probabilities for every date, prior, expert and action")
    if not 1 <= params["minimum"] <= params["window"] or not 0 <= fee < 1:
        raise ValueError("Invalid routing window or fee")
    if (not np.isfinite(list(params.values())).all() or not 0 <= params["cap"] <= 1
            or params["edge_bps"] <= 0 or params["caution"] < 0 or params["downside"] < 0
            or params["vote_power"] < 1):
        raise ValueError("Invalid routing parameters")
    dates = frame[["date", "entry_date", "exit_date"]].to_numpy(dtype="datetime64[ns]")
    if (not len(dates) or np.isnat(dates).any() or (dates[:, 1:] <= dates[:, :-1]).any()
            or not np.array_equal(dates[1:, 1], dates[:-1, 2]) or (dates[1:, 0] <= dates[:-1, 0]).any()):
        raise ValueError("Supply consecutive, ordered decision closes and execution opens")
    settled = np.searchsorted(dates[:, 2], dates[:, 0], side="right")
    returns = frame.risky_return.to_numpy(dtype=float, copy=True)
    # Ignore outcomes that have not settled at even the last decision.
    returns[settled[-1]:] = 0.
    if not np.isfinite(returns).all() or np.any(returns <= -1):
        raise ValueError("Invalid settled market return")
    prior = POSITIONS[None, :, None]
    last_return = np.r_[0., returns[:-1]][:, None, None]
    pretrade = prior * (1. + last_return) / (1. + prior * last_return)
    actions = POSITIONS[expert_votes.argmax(axis=-1)]
    log_growth = (np.log(rebalance_factor(actions, pretrade, fee))
                  + np.log1p(actions * returns[:, None, None]))
    utility = log_growth + params["downside"] * np.minimum(log_growth, 0.)
    advantages = utility[:, :, 1:] - utility[:, :, :1]

    start = np.maximum(0, settled - params["window"])
    count = settled - start
    moments = np.stack([advantages, advantages ** 2], axis=-1)
    cumulative = np.concatenate([np.zeros_like(moments[:1]), moments.cumsum(axis=0)])
    average = (cumulative[settled] - cumulative[start]) / np.maximum(count, 1)[:, None, None, None]
    mean, mean_square = average[..., 0], average[..., 1]
    variance = np.maximum(0., mean_square - mean ** 2)
    penalty = params["caution"] * np.sqrt(variance / np.maximum(count, 1)[:, None, None])
    score = np.maximum(0., mean - penalty)
    score[count < params["minimum"]] = 0.
    peak = score.max(axis=2, keepdims=True)
    share = params["cap"] * peak / (peak + params["edge_bps"] * 1e-4)
    relative = score / np.maximum(1e-20, score.sum(axis=2, keepdims=True))
    weights = np.concatenate([1. - share, share * relative], axis=-1)

    alternatives = expert_votes[:, :, 1:, :] / expert_votes[:, :, 1:, :].max(axis=-1, keepdims=True)
    alternatives **= params["vote_power"]
    alternatives /= alternatives.sum(axis=-1, keepdims=True)
    blend = np.einsum("npe,npea->npa", relative, alternatives)
    votes = (1. - share) * expert_votes[:, :, 0, :] + share * blend
    return Routing(votes, weights, advantages, settled)
