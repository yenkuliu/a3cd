"""A3CD actor–critic network and portfolio actions."""

from pathlib import Path

import numpy as np


POSITIONS = np.array([0.0, 0.5, 1.0])
POSITIONS.setflags(write=False)


def rebalance_factor(target, pretrade, fee):
    """Fraction of capital left after rebalancing to an exact post-fee weight.

    With a proportional one-way fee, the remaining wealth fraction q satisfies
    q = 1 - fee * abs(q * target - pretrade). Inputs may be scalars or arrays.
    """
    target = np.asarray(target, dtype=float)
    pretrade = np.asarray(pretrade, dtype=float)
    side = np.sign(target - pretrade)
    return (1 + side * fee * pretrade) / (1 + side * fee * target)


def _matrix(features):
    features = np.asarray(features, dtype=np.float64)
    if features.ndim != 2 or features.shape[1] < 1 or not np.isfinite(features).all():
        raise ValueError("Expected a finite matrix of standardized features")
    return features


def _forward(features, previous_targets, weights):
    """Evaluate all candidate prior positions for each date in one batch."""
    inputs, bias, head, head_bias = weights
    projected = features @ inputs[:-1] + bias
    hidden = np.tanh(projected[:, None, :] + previous_targets[..., None] * inputs[-1])
    return hidden, hidden @ head + head_bias


def _softmax(logits):
    exp = np.exp(logits - logits.max(axis=-1, keepdims=True))
    return exp / exp.sum(axis=-1, keepdims=True)


class Policy:
    """Immutable snapshot. The final input is the previously chosen stock weight."""

    def __init__(self, w, b, head, hb):
        self._weights = tuple(np.array(v, dtype=np.float64, copy=True) for v in (w, b, head, hb))
        inputs, bias, output, output_bias = self._weights
        if inputs.ndim != 2 or inputs.shape[0] < 2 or inputs.shape[1] == 0:
            raise ValueError("Invalid input layer shape")
        hidden = inputs.shape[1]
        if (bias.shape != (hidden,) or output.shape not in ((hidden, 4), (hidden, 5))
                or output_bias.shape != (output.shape[1],)):
            raise ValueError("Invalid actor–critic layer shapes")
        for tensor in self._weights:
            if not np.isfinite(tensor).all():
                raise ValueError("Non-finite policy weights")
            tensor.setflags(write=False)

    @property
    def n_features(self):
        return self._weights[0].shape[0] - 1

    def probabilities(self, features, previous_target):
        """Return probabilities for 0%, 50% and 100% equity on one decision date."""
        row = np.asarray(features, dtype=np.float64)
        if row.shape != (self.n_features,) or not np.isfinite(row).all():
            raise ValueError(f"Expected a finite row with {self.n_features} standardized features")
        if not 0 <= previous_target <= 1:
            raise ValueError("The previous target must be in [0, 1]")
        inputs, bias, head, head_bias = self._weights
        hidden = np.tanh(row @ inputs[:-1] + previous_target * inputs[-1] + bias)
        return _softmax((hidden @ head + head_bias)[:3])

    def probability_table(self, features):
        """Return action probabilities indexed by (date, prior position, action)."""
        features = _matrix(features)
        if features.shape[1] != self.n_features:
            raise ValueError(f"Expected {self.n_features} standardized features")
        _, output = _forward(features, POSITIONS[None, :], self._weights)
        return _softmax(output[..., :3])

    def save(self, path):
        """Save the four numeric tensors in a portable, pickle-free NumPy archive."""
        with Path(path).open("wb") as stream:
            w, b, head, hb = self._weights
            np.savez_compressed(stream, w=w, b=b, head=head, hb=hb)

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as tensors:
            return cls(*(tensors[key] for key in ("w", "b", "head", "hb")))
