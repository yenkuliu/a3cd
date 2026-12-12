"""Clipped PPO and GAE for the same SPX allocation task as the A3C agents.

Schulman et al. (2017), https://arxiv.org/abs/1707.06347
Schulman et al. (2015), https://arxiv.org/abs/1506.02438
"""

from dataclasses import asdict, dataclass
import json
from pathlib import Path

import numpy as np

from .a3cd import _initialize
from .policy import POSITIONS, Policy, _forward, _matrix, _softmax, rebalance_factor


@dataclass(frozen=True)
class PPOSettings:
    transitions: int = 13824
    rollout: int = 24
    environments: int = 8
    epochs: int = 4
    minibatch: int = 64
    hidden: int = 32
    lr: float = 0.0007
    gamma: float = 0.97
    gae_lambda: float = 0.95
    clip_ratio: float = 0.2
    entropy_coef: float = 0.01
    value_coef: float = 0.5
    clip_norm: float = 0.5
    cost_bps: float = 5.0
    downside_coef: float = 0.0

    def validate(self):
        for key in ("transitions", "rollout", "environments", "epochs", "minibatch", "hidden"):
            value = getattr(self, key)
            if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value < 1:
                raise ValueError(f"{key} must be a positive integer")
        if not (0 <= self.gamma <= 1 and 0 <= self.gae_lambda <= 1 and 0 < self.clip_ratio < 1):
            raise ValueError("Invalid discount, GAE decay or PPO clipping")
        if not (0 <= self.cost_bps < 10000):
            raise ValueError("cost_bps must lie in [0, 10000)")
        for key in ("lr", "clip_norm", "value_coef", "entropy_coef", "downside_coef"):
            value = getattr(self, key)
            if not np.isfinite(value) or value < 0 or (value == 0 and key in ("lr", "clip_norm")):
                raise ValueError(f"Invalid {key}")


class PPOPolicy(Policy):
    def __init__(self, weights, cfg, history):
        super().__init__(*weights)
        self.config = cfg
        self.history = history
        self.training_stats = dict(
            transitions=history[-1]["env_steps"], optimizer_steps=history[-1]["optimizer_steps"],
            optimizer_sample_visits=history[-1]["optimizer_sample_visits"],
            rollout_batches=len(history), epochs_per_batch=cfg.epochs,
        )

    def save(self, path):
        metadata = json.dumps(dict(format="spx-ppo-v1", settings=asdict(self.config), history=self.history))
        with Path(path).open("wb") as f:
            np.savez_compressed(f, metadata=metadata, w=self._weights[0], b=self._weights[1],
                                head=self._weights[2], hb=self._weights[3])


def load_ppo(path):
    with np.load(path, allow_pickle=False) as data:
        meta = json.loads(data["metadata"].item())
        if meta["format"] != "spx-ppo-v1":
            raise ValueError("Unrecognized PPO checkpoint")
        return PPOPolicy(tuple(data[k] for k in ("w", "b", "head", "hb")),
                         PPOSettings(**meta["settings"]), meta["history"])


def _reward(asset_return, target, pretrade, cfg):
    fee = cfg.cost_bps / 10000
    factor = rebalance_factor(target, pretrade, fee)
    turnover = np.abs(factor * target - pretrade)
    net_log_pct = 100 * (np.log1p(-fee * turnover) + np.log1p(target * asset_return))
    utility = net_log_pct - cfg.downside_coef * np.minimum(net_log_pct, 0.0) ** 2
    return net_log_pct, utility, turnover


def _gae(rewards, values, bootstrap, gamma, decay):
    """One row per independent path, with zero bootstrap at a true terminal."""
    advantage = np.empty_like(rewards)
    next_value = bootstrap
    carry = np.zeros_like(bootstrap)
    for t in reversed(range(rewards.shape[1])):
        carry = rewards[:, t] + gamma * next_value - values[:, t] + gamma * decay * carry
        advantage[:, t] = carry
        next_value = values[:, t]
    return advantage


def _collect(X, r, weights, starts, previous, drifted, steps, cfg, rng):
    """Advance accounts along contiguous training dates with fixed behavior weights."""
    dates = starts[:, None] + np.arange(steps)
    lanes = np.arange(len(starts))
    flat = dates.ravel()
    _, output = _forward(X[flat], POSITIONS[None, :], weights)
    output = output.reshape(*dates.shape, 3, 4)
    probabilities = _softmax(output[..., :3])
    cdf = probabilities.cumsum(axis=3)
    uniform = rng.random(dates.shape)
    prior_action = np.empty_like(dates)
    actions = np.empty_like(dates)
    pretrade = np.empty(dates.shape)
    risky = r[dates]
    for t in range(steps):
        prior_action[:, t] = previous
        pretrade[:, t] = drifted
        previous = (uniform[:, t, None] >= cdf[lanes, t, previous, :2]).sum(axis=1)
        actions[:, t] = previous
        target = POSITIONS[previous]
        drifted = target * (1 + risky[:, t]) / (1 + target * risky[:, t])
    after = starts + steps
    _, end = _forward(X[np.minimum(after, len(X)-1)], POSITIONS[None, :], weights)
    bootstrap = np.where(after == len(X), 0.0, end[lanes, previous, 3])
    rows = lanes[:, None]
    cols = np.arange(steps)[None, :]
    logp = np.log(np.maximum(probabilities[rows, cols, prior_action, actions], 1.e-300))
    values = output[rows, cols, prior_action, 3]
    net, reward, turnover = _reward(risky, POSITIONS[actions], pretrade, cfg)
    advantage = _gae(reward, values, bootstrap, cfg.gamma, cfg.gae_lambda)
    returns = advantage + values
    states = np.column_stack((X[flat], POSITIONS[prior_action.ravel()]))
    data = (states, actions.ravel(), logp.ravel(), advantage.ravel(), returns.ravel())
    info = dict(mean_net_log_pct=float(net.mean()), mean_reward=float(reward.mean()),
                mean_exposure=float(POSITIONS[actions].mean()), mean_turnover=float(turnover.mean()),
                rollout_start_rows=starts.tolist(), rollout_length=steps)
    return data, previous, drifted, info


def _objective(weights, states, actions, old_logp, advantage, targets, cfg):
    """Gradients of the minibatch mean loss, holding old logp and GAE fixed."""
    w, b, head, hb = weights
    hidden = np.tanh(states @ w + b)
    output = hidden @ head + hb
    prob = _softmax(output[:, :3])
    logs = np.log(np.maximum(prob, 1.e-300))
    rows = np.arange(len(states))
    log_ratio = logs[rows, actions] - old_logp
    ratio = np.exp(log_ratio)
    clipped = np.clip(ratio, 1-cfg.clip_ratio, 1+cfg.clip_ratio)
    surrogate = ratio * advantage
    active = surrogate <= clipped * advantage
    entropy = -(prob * logs).sum(axis=1)
    error = output[:, 3] - targets
    derivative = prob.copy()
    derivative[rows, actions] -= 1
    derivative *= (active * surrogate)[:, None]
    derivative += cfg.entropy_coef * prob * (logs + entropy[:, None])
    d_out = np.column_stack((derivative, cfg.value_coef * error)) / len(states)
    d_h = (d_out @ head.T) * (1-hidden**2)
    gradients = (states.T @ d_h, d_h.sum(axis=0), hidden.T @ d_out, d_out.sum(axis=0))
    metrics = np.array([
        -np.minimum(surrogate, clipped * advantage).mean(), 0.5 * np.mean(error**2),
        entropy.mean(), np.mean(ratio - 1 - log_ratio), np.mean(np.abs(ratio-1) > cfg.clip_ratio)
    ])
    return gradients, metrics


def train_ppo(X, returns, seed=1, settings=None):
    """Fit ordinary on-policy clipped PPO with a fixed environment-transition budget.

    X and returns must be aligned, chronologically sorted training rows. Each
    environment starts in cash and continues up to four rollouts before a fresh
    random training start, as in A3C. Every row of a rollout is used once per
    shuffled optimization epoch, including incomplete final minibatches.
    """
    cfg = settings if isinstance(settings, PPOSettings) else PPOSettings(**(settings or {}))
    cfg.validate()
    X = _matrix(X)
    r = np.asarray(returns, dtype=np.float64)
    if not len(X) or r.shape != (len(X),) or not np.isfinite(r).all() or np.any(r <= -1):
        raise ValueError("Expected one finite simple return above -1 for each training row")
    rng = np.random.default_rng(seed)
    w, b, head, hb = _initialize(X.shape[1], cfg.hidden, rng)
    weights = (w, b, head[:, :4].copy(), hb[:4].copy())
    moment = [np.zeros_like(p) for p in weights]
    velocity = [np.zeros_like(p) for p in weights]
    env_steps = optimizer_steps = visits = 0
    start = np.zeros(cfg.environments, dtype=int)
    age = np.full(cfg.environments, 4)
    previous = np.zeros(cfg.environments, dtype=int)
    drifted = np.zeros(cfg.environments)
    history = []
    metric_names = ("actor_loss", "critic_loss", "entropy", "approx_kl", "clip_fraction", "grad_norm")
    while env_steps < cfg.transitions:
        left = cfg.transitions - env_steps
        steps = min(cfg.rollout, len(X), left)
        lanes = min(cfg.environments, left // steps)
        live = np.arange(lanes)
        reset = live[(age[live] >= 4) | (start[live] + steps > len(X))]
        start[reset] = rng.integers(len(X) - steps + 1, size=len(reset))
        age[reset], previous[reset], drifted[reset] = 0, 0, 0.
        data, last, last_weight, info = _collect(
            X, r, weights, start[live], previous[live], drifted[live], steps, cfg, rng)
        age[live] += 1
        start[live] += steps
        previous[live], drifted[live] = last, last_weight
        states, actions, old_logp, adv, targets = data
        n = len(states)
        if n > 1:
            adv = (adv - adv.mean()) / max(adv.std(), 1e-8)
        sums = np.zeros(len(metric_names))
        for _ in range(cfg.epochs):
            order = rng.permutation(n)
            for j in range(0, n, cfg.minibatch):
                ix = order[j:j+cfg.minibatch]
                gradients, metrics = _objective(
                    weights, states[ix], actions[ix], old_logp[ix], adv[ix], targets[ix], cfg)
                norm = np.sqrt(sum(np.sum(g*g) for g in gradients))
                if not np.isfinite(norm):
                    raise FloatingPointError("Non-finite PPO gradient")
                scale = min(1., cfg.clip_norm / max(norm, 1e-12))
                optimizer_steps += 1
                visits += len(ix)
                for p, m, v, g in zip(weights, moment, velocity, gradients):
                    g = g * scale
                    m *= .9
                    m += .1 * g
                    v *= .999
                    v += .001 * g*g
                    p -= cfg.lr * (m/(1-.9**optimizer_steps)) / (np.sqrt(v/(1-.999**optimizer_steps)) + 1e-8)
                sums += len(ix) * np.append(metrics, norm)
        env_steps += n
        info.update(dict(zip(metric_names, (sums/(n*cfg.epochs)).tolist())))
        history.append(dict(update=len(history)+1, env_steps=env_steps, optimizer_steps=optimizer_steps,
                            optimizer_sample_visits=visits, **info))
    return PPOPolicy(weights, cfg, history)
