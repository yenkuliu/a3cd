"""Discrete MetaTrader adaptation for an S&P 500 price-taker actor.

Each observed close has multiple aligned market futures. Training evaluates every
target holding at the same pretrade balance. The outer critic takes the minimum
over complete soft Bellman targets, with an optional convex relaxation. At
deployment only the actor, real observation and previous target are needed.
"""
from dataclasses import asdict, dataclass
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


LEVELS = torch.tensor([0., .5, 1.])


@dataclass(frozen=True)
class MetaConfig:
    steps: int = 128
    finetune_steps: int = 32
    batch_size: int = 32
    hidden: int = 32
    recent_days: int = 128
    augment: bool = True
    bilevel: bool = True
    worst_case: bool = True
    finetune: bool = True
    split_encoder: bool = True
    tail_weight: float = 1.
    lr: float = .001
    inner_lr: float = .05
    gamma: float = .97
    alpha: float = .08
    polyak: float = .02
    cost_bps: float = 5.
    reward_scale: float = 100.
    residual_scale: float = .35

    def __post_init__(self):
        if self.steps < 1 or self.finetune_steps < 0 or min(
                self.batch_size, self.hidden, self.recent_days) < 1:
            raise ValueError("Invalid step, batch or network dimensions")
        if not (0 <= self.gamma < 1 and 0 <= self.tail_weight <= 1
                and 0 < self.polyak <= 1 and 0 <= self.cost_bps < 10000):
            raise ValueError("Invalid discount, target, tail or transaction-cost parameter")
        if not all(np.isfinite(v) and v > 0 for v in (
                self.lr, self.inner_lr, self.alpha, self.reward_scale, self.residual_scale)):
            raise ValueError("Learning rates, temperature and scales must be positive")


class StateNetwork(nn.Module):
    """The policy and each critic have separate weights for the same architecture."""

    def __init__(self, dim, news_start, cfg, generator, zero_head=False):
        super().__init__()
        self.split = cfg.split_encoder and 0 < news_start < dim
        self.cut = news_start
        h = cfg.hidden

        def weights(n, m):
            return torch.randn(m, n, generator=generator) / np.sqrt(n)

        if self.split:
            # The market branch includes vintaged macro features. A learned scalar
            # gate controls how much of today's news/availability representation enters.
            tensors = [weights(news_start, h), torch.zeros(h),
                       weights(dim - news_start, h), torch.zeros(h),
                       weights(h, 1), torch.zeros(1)]
        else:
            tensors = [weights(dim, h), torch.zeros(h)]
        tensors.extend([torch.randn(h, generator=generator) * .1,
                        torch.zeros(3, h) if zero_head else .2 * weights(h, 3),
                        torch.zeros(3)])
        self.layers = nn.ParameterList([nn.Parameter(t) for t in tensors])

    def forward(self, x, prior, params=None):
        p = self.layers if params is None else params
        if self.split:
            market = F.linear(x[..., :self.cut], p[0], p[1])
            news = F.linear(x[..., self.cut:], p[2], p[3]).tanh()
            gate = F.linear(market.tanh(), p[4], p[5]).sigmoid()
            representation = market + gate * news
        else:
            representation = F.linear(x, p[0], p[1])
        hidden = (representation + prior.unsqueeze(-1) * p[-3]).tanh()
        return F.linear(hidden, p[-2], p[-1])


class MetaPolicy(nn.Module):
    """Serving actor. Frozen A3CD buffers travel with an anchored checkpoint."""

    def __init__(self, dim, news_start, config, generator, anchor_weights=None):
        super().__init__()
        self.dim = dim
        self.news_start = news_start
        self.config = config
        self.anchored = anchor_weights is not None
        self.net = StateNetwork(dim, news_start, config, generator, zero_head=self.anchored)
        if self.anchored:
            w, b, h, c = [torch.tensor(np.asarray(v), dtype=torch.float32) for v in anchor_weights]
            if (w.ndim != 2 or w.shape[0] != dim + 1 or b.shape != (w.shape[1],)
                    or h.shape != (w.shape[1], 5) or c.shape != (5,)
                    or not all(v.isfinite().all() for v in (w, b, h, c))):
                raise ValueError("Anchor dimensions do not match standardized A3CD inputs")
            for name, value in zip(("anchor_w", "anchor_b", "anchor_h", "anchor_c"), (w, b, h, c)):
                self.register_buffer(name, value)

    def forward(self, x, prior, params=None):
        logits = self.net(x, prior, params)
        if self.anchored:
            fixed = (x @ self.anchor_w[:-1] + self.anchor_b
                     + prior.unsqueeze(-1) * self.anchor_w[-1]).tanh()
            logits = fixed @ self.anchor_h[:, :3] + self.anchor_c[:3] + self.config.residual_scale * logits.tanh()
        return logits

    @torch.no_grad()
    def probability_table(self, features):
        x = torch.as_tensor(np.ascontiguousarray(features), dtype=torch.float32)
        if x.ndim != 2 or x.shape[-1] != self.dim or not x.isfinite().all():
            raise ValueError("Supply finite observation rows matching the fitted actor")
        table = self(x.unsqueeze(1), LEVELS.expand(len(x), 3)).softmax(-1).double().numpy()
        return table / table.sum(axis=-1, keepdims=True)

    def save(self, path):
        available = {name: tensor.detach().numpy() for name, tensor in self.state_dict().items()}
        metadata = dict(dim=self.dim, news_start=self.news_start, config=asdict(self.config), anchored=self.anchored)
        with Path(path).open("wb") as stream:
            np.savez_compressed(stream, metadata=json.dumps(metadata), **available)

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as pack:
            meta = json.loads(pack["metadata"].item())
            anchor = [pack[n] for n in ("anchor_w", "anchor_b", "anchor_h", "anchor_c")] if meta["anchored"] else None
            model = cls(meta["dim"], meta["news_start"], MetaConfig(**meta["config"]),
                        torch.Generator().manual_seed(0), anchor)
            model.load_state_dict({name: torch.from_numpy(pack[name]) for name in model.state_dict()})
        return model.eval()


def fee_log_reward(returns, previous_target, previous_return, cfg):
    """Scenario returns [B,V]. Pretrade drift for the observed CURRENT state [B]."""
    target = LEVELS.to(returns)
    drift = previous_target * (1. + previous_return) / (1. + previous_target * previous_return)
    side = (target - drift[:, None]).sign()
    fee = cfg.cost_bps / 10000.
    log_factor = torch.log1p(side * fee * drift[:, None]) - torch.log1p(side * fee * target)
    return cfg.reward_scale * (log_factor[:, None, :] + torch.log1p(returns[..., None] * target))


def robust_target(rewards, soft_value, terminal, gamma, view, weight):
    """Take the minimum of each view's paired reward AND continuation, per action."""
    candidates = rewards + gamma * (~terminal).unsqueeze(-1) * soft_value
    nominal = candidates[:, view]
    worst = candidates.amin(dim=1)
    return nominal + weight * (worst - nominal), (nominal - worst).mean()


def adapted(params, loss, rate):
    # create_graph preserves the inner Hessian in the outer update.
    return tuple(p - rate * g for p, g in zip(params, torch.autograd.grad(loss, params, create_graph=True)))


def actor_loss(logits, q, temperature):
    logp = F.log_softmax(logits, dim=-1)
    return (logp.exp() * (temperature * logp - q)).sum(-1).mean()


class MarketTasks:
    def __init__(self, x, nxt, returns, prior_returns, terminal, valid, block_ids, cfg):
        obs = np.asarray(x)
        if obs.ndim not in (3, 4) or obs.shape != np.shape(nxt) or obs.shape[:-1] != np.shape(returns):
            raise ValueError("Expected aligned block/view/time observations and rewards")
        r = np.asarray(returns)
        rv = np.zeros_like(r) if prior_returns is None else np.asarray(prior_returns)
        mask = np.ones(r.shape, bool) if valid is None else np.asarray(valid, bool)
        if terminal is None:
            done = np.zeros(r.shape, bool)
            if obs.ndim == 4:
                done[:, :, -1] = True
        else:
            done = np.asarray(terminal, bool)
        if any(i.shape != r.shape for i in (rv, mask, done)):
            raise ValueError("Unaligned drift, validity or terminal indicator")
        if obs.ndim == 4:
            blocks, views, length, dim = obs.shape
            # Place all transformed views of the same actual anchor side-by-side.
            def flatten(a):
                return np.swapaxes(a, 1, 2).reshape(blocks * length, views, *a.shape[3:])
            obs, nxt, r, rv, done, mask = map(flatten, (obs, np.asarray(nxt), r, rv, done, mask))
            ids = np.repeat(np.arange(blocks), length)
        else:
            length = 64
            ids = np.arange(len(obs)) // length if block_ids is None else np.asarray(block_ids)
            if ids.shape != (len(obs),) or (ids[1:] < ids[:-1]).any():
                raise ValueError("Chronological block IDs must align with the anchors")
            if terminal is None:
                done[np.r_[ids[1:] != ids[:-1], True]] = True
        if len(np.unique(ids)) < 3:
            raise ValueError("At least three chronological blocks are needed for separated tasks")
        if not mask.any() or any(not np.isfinite(a[mask]).all() for a in (obs, nxt, r, rv)):
            raise ValueError("Observed market transitions must be finite")
        if (r[mask] <= -1).any() or (rv[mask] <= -1).any():
            raise ValueError("Simple returns cannot drop below or equal -100%")
        self.x, self.nxt, self.r, self.rv = (torch.as_tensor(np.ascontiguousarray(a), dtype=torch.float32)
                                             for a in (obs, nxt, r, rv))
        self.done = torch.as_tensor(np.ascontiguousarray(done), dtype=torch.bool)
        unique = np.unique(ids)
        recent_count = min(len(unique) - 2, max(1, int(np.ceil(cfg.recent_days / length))))
        # Strictly causal stages. With the native dataset there are five additional
        # source sessions after the last anchor, reserved for delayed F3 settlement.
        prior_views = mask.all(1) if cfg.augment else mask[:, 0]
        self.source = [np.flatnonzero((ids == b) & prior_views) for b in unique[:-recent_count]]
        self.recent = [np.flatnonzero((ids == b) & mask[:, 0]) for b in unique[-recent_count:]]
        if any(len(block) < 4 for block in self.source + self.recent):
            raise ValueError("Too few eligible observations in a task block")
        self.views = obs.shape[1]

    def sample(self, rng, cfg, recent):
        if recent:
            block = self.recent[int(rng.integers(len(self.recent)))]
            cut = len(block) // 2
            # Exclude the transition next to the query half so its delayed open
            # settlement is known by the first query close.
            source, query = block[:max(1, cut - 1)], block[cut:]
            v0 = v1 = 0
        else:
            a, b = rng.choice(len(self.source), size=2, replace=False)
            source, query = self.source[a], self.source[b]
            v0, v1 = rng.integers(self.views, size=2) if cfg.augment else (0, 0)

        def draw(pool, view):
            idx = rng.choice(pool, cfg.batch_size, replace=cfg.batch_size > len(pool))
            return torch.as_tensor(idx), int(view), LEVELS[rng.integers(3, size=cfg.batch_size)]
        return draw(source, v0), draw(query, v1)


def fit_policy(x, x_next, returns, *, seed, config=None, terminal=None, valid=None,
               prior_returns=None, news_start=18, block_ids=None, anchor_weights=None):
    """Fit on training-only scenario blocks; returns a serving actor and per-step logs."""
    cfg = MetaConfig() if config is None else config
    tape = MarketTasks(x, x_next, returns, prior_returns, terminal, valid, block_ids, cfg)
    generator = torch.Generator().manual_seed(int(seed))
    rng = np.random.default_rng(seed)
    dim = tape.x.shape[-1]
    actor = MetaPolicy(dim, news_start, cfg, generator, anchor_weights)
    critics = [StateNetwork(dim, news_start, cfg, generator) for _ in range(2)]
    targets = [[p.detach().clone() for p in c.layers] for c in critics]
    theta = tuple(actor.net.layers)
    phi = [tuple(c.layers) for c in critics]
    params = [*theta, *phi[0], *phi[1]]
    optimizer = torch.optim.Adam(params, lr=cfg.lr)
    records = []

    @torch.no_grad()
    def target_values(batch, weight, actor_params):
        idx, view, prior = batch
        # In the inner update use the selected domain only. Algorithm 1's outer
        # update compares complete targets from all views, holding prior state fixed.
        ix = slice(None) if weight else slice(view, view + 1)
        nxt = tape.nxt[idx, ix].unsqueeze(-2)
        positions = LEVELS[None, None, :].expand(len(idx), nxt.shape[1], 3)
        l = F.log_softmax(actor(nxt, positions, actor_params), dim=-1)
        q = torch.minimum(*(c(nxt, positions, p) for c, p in zip(critics, targets)))
        expected = (l.exp() * (q - cfg.alpha * l)).sum(-1)
        reward = fee_log_reward(tape.r[idx, ix], prior, tape.rv[idx, view], cfg)
        y, gap = robust_target(reward, expected, tape.done[idx, ix], cfg.gamma, view if weight else 0, weight)
        return y, gap

    def predictions(batch, fast_a, fast_c):
        idx, view, prior = batch
        state = tape.x[idx, view]
        logits = actor(state, prior, fast_a)
        qs = [c(state, prior, p) for c, p in zip(critics, fast_c)]
        return logits, qs

    for step in range(cfg.steps + cfg.finetune_steps):
        recent = cfg.finetune and step >= cfg.steps
        support, query = tape.sample(rng, cfg, recent)
        tf = cfg.tail_weight if cfg.augment and cfg.worst_case and not recent else 0.
        fast_a, fast_c = theta, phi
        if cfg.bilevel:
            inner_y, _ = target_values(support, 0., theta)
            _, inner_q = predictions(support, theta, phi)
            fast_c = [adapted(p, F.mse_loss(q, inner_y), cfg.inner_lr) for q, p in zip(inner_q, phi)]
            inner_logits, inner_fast_q = predictions(support, theta, fast_c)
            # Actor improvement treats its updated critic as a fixed target.
            # The critic's own query loss separately differentiates through fast_c.
            inner_pi = actor_loss(inner_logits, inner_fast_q[0].detach(), cfg.alpha)
            fast_a = adapted(theta, inner_pi, cfg.inner_lr)
        y, gap = target_values(query, tf, fast_a)
        logits, qs = predictions(query, fast_a, fast_c)
        pi_loss = actor_loss(logits, qs[0].detach(), cfg.alpha)
        q_loss = sum(F.mse_loss(q, y) for q in qs)
        loss = pi_loss + q_loss
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        grad_norm = nn.utils.clip_grad_norm_(params, max_norm=5., error_if_nonfinite=True)
        optimizer.step()
        with torch.no_grad():
            for saved, current in zip(targets, phi):
                torch._foreach_lerp_(saved, list(current), cfg.polyak)
        records.append(dict(step=step + 1, phase="recent" if recent else "source",
                            support_view=support[1], query_view=query[1], actor_loss=float(pi_loss.detach()),
                            critic_loss=float(q_loss.detach()), nominal_minus_worst=float(gap),
                            mean_td=float(y.mean()), gradient_norm=float(grad_norm),
                            entropy=float(torch.distributions.Categorical(logits=logits.detach()).entropy().mean())))
    return actor.eval(), records
