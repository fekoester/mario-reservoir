"""
The trained part of the agent: a linear readout from reservoir state to one score per button
combination, fitted in closed form by ridge regression on the teacher's labels.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from mario_reservoir.reservoir import make_reservoir

FEATURE_MODES = ('reservoir', 'input', 'reservoir+input')


class FeatureMap:
    """Turns the observation stream into readout features: reservoir state (and/or the raw
    observation) plus a constant bias feature."""

    def __init__(self, config: dict, obs_dim: int, mode: str = 'reservoir'):
        if mode not in FEATURE_MODES:
            raise ValueError(f'mode must be one of {FEATURE_MODES}')
        self.mode = mode
        self.reservoir = make_reservoir(config, input_dim=obs_dim) if mode != 'input' else None
        res_dim = 0 if self.reservoir is None else int(self.reservoir.cfg.size)
        in_dim = obs_dim if mode != 'reservoir' else 0
        self.dim = res_dim + in_dim + 1  # +1 bias

    def reset(self) -> None:
        if self.reservoir is not None:
            self.reservoir.reset()

    def step(self, obs: np.ndarray) -> np.ndarray:
        parts = []
        if self.reservoir is not None:
            parts.append(self.reservoir.step(obs))
        if self.mode != 'reservoir':
            parts.append(np.asarray(obs, dtype=np.float32))
        parts.append(np.ones(1, dtype=np.float32))
        return np.concatenate(parts)


def q_targets(scores: np.ndarray, q_clip: float) -> np.ndarray:
    """
    Regression targets for one labelled moment: 1 for the teacher's best action, falling linearly
    to 0 for actions ``q_clip`` pixels (or more) worse, e.g. every deadly action. Unlike one-hot
    labels this keeps the information that several actions are equally good.
    """
    rel = np.clip(np.asarray(scores, dtype=np.float64) - np.max(scores), -q_clip, 0.0)
    return (1.0 + rel / q_clip).astype(np.float32)


@dataclass
class RidgeAccumulator:
    """Running sums X^T X and X^T Y, so DAgger rounds can keep adding data without storing it."""

    dim: int
    num_actions: int
    gram: np.ndarray = field(init=False)
    cross: np.ndarray = field(init=False)
    count: int = 0
    label_counts: np.ndarray = field(init=False)

    def __post_init__(self):
        self.gram = np.zeros((self.dim, self.dim), dtype=np.float64)
        self.cross = np.zeros((self.dim, self.num_actions), dtype=np.float64)
        self.label_counts = np.zeros(self.num_actions, dtype=np.int64)

    def add(self, feats: np.ndarray, labels: np.ndarray, targets: np.ndarray, critical_weight: float = 0.0,
            spread_over: list[int] | None = None) -> None:
        """
        Adds samples. With ``critical_weight`` k > 0 each sample is weighted by
        1 + k * (max target - min target): moments where some action is fatal (jump now) count
        more than the many moments where every action is fine.
        """
        f = feats.astype(np.float64)
        y = np.asarray(targets, dtype=np.float64)
        if critical_weight > 0.0:
            # Note: over all actions the spread is always 1 when some action is never tried by the teacher
            # (target 0), so every sample gets the same weight and the weighting has no effect. Pass
            # spread_over=<indices of the tried actions> for the intended weighting.
            ys = y if spread_over is None else y[:, spread_over]
            w = 1.0 + critical_weight * (ys.max(axis=1) - ys.min(axis=1))
            fw = f * w[:, None]
            self.gram += fw.T @ f
            self.cross += fw.T @ y
        else:
            self.gram += f.T @ f
            self.cross += f.T @ y
        self.count += len(labels)
        self.label_counts += np.bincount(labels, minlength=self.num_actions)

    def solve(self, alpha: float) -> np.ndarray:
        """Ridge solution; ``alpha`` is relative to the mean feature energy, the bias is not penalised."""
        n = max(1, self.count)
        gram = self.gram / n
        reg = alpha * float(np.trace(gram)) / self.dim
        penalty = np.full(self.dim, reg)
        penalty[-1] = 0.0
        return np.linalg.solve(gram + np.diag(penalty), self.cross / n).astype(np.float32)
