"""Asynchronous A3CD training with shared RMSProp and benchmark-relative rewards."""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from threading import Barrier, Lock

import numpy as np

from .policy import POSITIONS, Policy, _forward, _matrix, _softmax, rebalance_factor


@dataclass(frozen=True)
class TrainingConfig:
    workers: int = 3
    updates: int = 576
    rollout: int = 24
    hidden: int = 32
    lr: float = 0.0007
    gamma: float = 0.97
    entropy_coef: float = 0.01
    value_coef: float = 0.5
    cost_bps: float = 5.0
    clip_norm: float = 5.0

    def __post_init__(self):
        for name in ("workers", "updates", "rollout", "hidden"):
            value = getattr(self, name)
            if type(value) is not int or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        for name in ("lr", "clip_norm"):
            value = getattr(self, name)
            if not np.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be finite and positive")
        for name in ("entropy_coef", "value_coef"):
            value = getattr(self, name)
            if not np.isfinite(value) or value < 0:
                raise ValueError(f"{name} must be finite and nonnegative")
        if not 0 <= self.gamma <= 1 or not 0 <= self.cost_bps < 10000:
            raise ValueError("gamma must be in [0, 1] and cost_bps in [0, 10000)")


def _initialize(n_features, hidden, rng):
    scale = np.sqrt(2 / (n_features + 1 + hidden))
    inputs = rng.normal(scale=scale, size=(n_features + 1, hidden))
    # The stored head has three policy logits, a value estimate and one unused
    # output. The last column is retained in the numerical checkpoint format.
    output = rng.normal(scale=1 / np.sqrt(hidden), size=(hidden, 5))
    output[:, :3] *= 0.05
    return inputs, np.zeros(hidden), output, np.zeros(5)


def _action_rewards(returns, previous_drifted, entering, fee):
    """Price-taker rewards for each possible target on the same settled interval."""
    asset = returns[:, None]
    pretrade = previous_drifted[:, None]
    factor = rebalance_factor(POSITIONS, pretrade, fee)
    turnover = np.abs(factor * POSITIONS - pretrade)
    net = 100 * (np.log1p(-fee * turnover) + np.log1p(POSITIONS * asset))
    benchmark = 100 * (np.log1p(returns) - entering * np.log1p(fee))
    return net, net - benchmark[:, None], turnover


def _rollout(features, returns, start, previous, drifted, weights, config, rng):
    n = config.rollout
    stop = start + n
    # Index 3 represents a new account. It holds cash and pays the benchmark
    # entry fee on this step only. Index 0 is an existing account in cash.
    prior_weights = np.array([0.0, 0.5, 1.0, 0.0])
    hidden_table, outputs = _forward(features[start:stop + 1], prior_weights[None, :], weights)
    probabilities = _softmax(outputs[:n, :, :3])
    cdf = probabilities.cumsum(axis=-1)
    uniforms = rng.random(n)
    realized = returns[start:stop]
    rows = np.arange(n)
    prior_actions = np.empty(n, dtype=int)
    actions = np.empty(n, dtype=int)
    pretrade = np.empty(n)
    for k in range(n):
        prior_actions[k] = previous
        previous = min(2, int(np.searchsorted(cdf[k, previous], uniforms[k], side="right")))
        actions[k] = previous
        target = POSITIONS[previous]
        pretrade[k] = drifted
        drifted = target * (1 + realized[k]) / (1 + target * realized[k])

    net, rewards, turnover = _action_rewards(realized, pretrade, prior_actions == 3, config.cost_bps / 10000)
    reward = rewards[rows, actions]
    hidden = hidden_table[rows, prior_actions]
    prediction = outputs[rows, prior_actions]
    probs = probabilities[rows, prior_actions]
    logp = np.log(np.maximum(probs, np.finfo(float).tiny))
    entropy = -(probs * logp).sum(axis=1)

    # Bootstrap only from the next state inside the permitted training period.
    continuation = 0.0 if stop == len(features) else outputs[n, previous, 3]
    targets = np.empty(n)
    for k in reversed(range(n)):
        continuation = reward[k] + config.gamma * continuation
        targets[k] = continuation
    advantage = targets - prediction[:, 3]

    # Integrate all three immediate rewards; estimate continuation from the
    # single policy-sampled trajectory. The critic learns its full n-step target.
    expected_reward = (probs * rewards).sum(axis=1)
    sampled = advantage - reward
    score = probs.copy()
    score[rows, actions] -= 1
    d_output = np.zeros_like(prediction)
    d_output[:, :3] = probs * (expected_reward[:, None] - rewards)
    d_output[:, :3] += (score * sampled[:, None]
                        + config.entropy_coef * probs * (logp + entropy[:, None]))
    d_output[:, 3] = -config.value_coef * advantage
    d_output /= n
    d_hidden = (d_output @ weights[2].T) * (1 - hidden ** 2)
    observations = np.column_stack((features[start:stop], prior_weights[prior_actions]))
    gradients = (observations.T @ d_hidden, d_hidden.sum(axis=0),
                 hidden.T @ d_output, d_output.sum(axis=0))
    diagnostics = {
        "start_row": start,
        "actor_loss": float((-logp[rows, actions] * sampled - expected_reward).mean()),
        "critic_loss": float(0.5 * np.mean(advantage ** 2)),
        "entropy": float(entropy.mean()),
        "mean_advantage": float(advantage.mean()),
        "mean_target": float(targets.mean()),
        "mean_reward": float(reward.mean()),
        "mean_net_log_pct": float(net[rows, actions].mean()),
        "mean_exposure": float(POSITIONS[actions].mean()),
        "mean_turnover": float(turnover[rows, actions].mean()),
    }
    return gradients, previous, drifted, diagnostics


def train(features, returns, *, seed, config=TrainingConfig()):
    """Fit one policy on chronological settled data; return it and its update history.

    features[t] must contain only information available at the decision close.
    returns[t] is the simple index return between the following two opens.
    Each worker carries its account across up to four consecutive rollouts.
    Multiworker runs may apply gradients in different orders.
    """
    features = _matrix(features)
    returns = np.asarray(returns, dtype=np.float64)
    n, n_features = features.shape
    if n < config.rollout:
        raise ValueError("Training requires at least one full rollout")
    if returns.shape != (n,) or not np.isfinite(returns).all() or np.any(returns <= -1):
        raise ValueError("Expected one finite simple return greater than -1 per feature row")

    workers = min(config.workers, config.updates)
    seeds = np.random.SeedSequence(seed).spawn(1 + workers)
    shared = _initialize(n_features, config.hidden, np.random.default_rng(seeds[0]))
    squares = tuple(np.zeros_like(parameter) for parameter in shared)
    history = []
    lock = Lock()
    ready = Barrier(workers)
    budget, extra_updates = divmod(config.updates, workers)

    def worker(worker_id):
        rng = np.random.default_rng(seeds[worker_id + 1])
        remaining = 0
        for i in range(budget + int(worker_id < extra_updates)):
            with lock:
                snapshots = tuple(parameter.copy() for parameter in shared)
                version = len(history)
            if i == 0:
                ready.wait(timeout=30)
            if remaining == 0 or start + config.rollout > n:
                start = int(rng.integers(n - config.rollout + 1))
                previous, drifted, remaining = 3, 0.0, 4
            gradients, previous, drifted, info = _rollout(
                features, returns, start, previous, drifted, snapshots, config, rng)
            start += config.rollout
            remaining -= 1
            norm = float(np.sqrt(sum(np.sum(g ** 2) for g in gradients)))
            if not np.isfinite(norm):
                raise FloatingPointError("Non-finite actor–critic gradient")
            scale = min(1.0, config.clip_norm / max(norm, 1e-12))
            with lock:
                step = len(history) + 1
                for parameter, square, grad in zip(shared, squares, gradients):
                    derivative = grad * scale
                    square *= 0.99
                    square += 0.01 * derivative ** 2
                    parameter -= config.lr * derivative / np.sqrt(square + 1e-5)
                info.update(update=step, worker=worker_id, env_steps=step * config.rollout,
                            grad_norm=norm, clip_scale=scale, staleness=step - 1 - version)
                history.append(info)

    with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="a3cd") as pool:
        futures = [pool.submit(worker, index) for index in range(workers)]
        for future in futures:
            future.result()
    return Policy(*shared), history
