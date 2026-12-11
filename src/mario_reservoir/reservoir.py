"""
Frozen echo state network (reservoir) used as the agent's memory and feature map.

Nothing here is trained. The weights are drawn from a seeded random generator, so the same config
always gives the same reservoir; the saved readouts in ``agents/*/weights`` only work with the
exact reservoir they were fitted on (same seed, size and tile window).

The draw order of the random numbers matches EchoMario commit bec6645 exactly (dense W_in draw,
then the local W_in, then W_res, then per-neuron leaks), so readouts trained there load here.
"""

from __future__ import annotations

import copy
import json
from dataclasses import dataclass

import numpy as np
from scipy import sparse

try:  # scipy's own C kernels behind ``csr_matrix @ dense``: called directly they skip building a sparse
    from scipy.sparse import _sparsetools  # matrix object every step (same arithmetic, same results)
except ImportError:  # pragma: no cover
    _sparsetools = None

# Use the sparse input product while the input has fewer non-zeros than this fraction of its
# dimension (a one-hot tile observation is ~10 % non-zero).
_SPARSE_INPUT_MAX_NONZERO_FRACTION = 0.3


@dataclass
class ESNConfig:
    input_dim: int
    size: int = 3000
    spectral_radius: float = 0.9
    leak_rate: float = 0.5
    input_scale: float = 1.0
    sparsity: float = 0.01
    seed: int = 0
    state_norm: str = 'none'  # 'none' or 'rms'
    # Multi-timescale reservoir: when both are set, every neuron gets its own leak rate drawn
    # log-uniformly from [leak_rate_min, leak_rate_max] (fast neurons track speed, slow ones context).
    leak_rate_min: float | None = None
    leak_rate_max: float | None = None
    # 'dense': every neuron sees a random mix of the whole observation.
    # 'local': every neuron sees one random (2r+1)x(2r+1) patch of the tile grid (all channels),
    # like a random convolution filter; the grid is centred on Mario, so a patch is a fixed offset
    # from Mario. The scalars after the grid connect densely.
    input_structure: str = 'local'
    screen_shape: tuple[int, int, int] | None = None  # (rows, cols, channels), needed for 'local'
    patch_radius: int = 2


class SparseESN:
    """Leaky-tanh reservoir: x <- (1 - leak) x + leak tanh(W_res x + W_in u)."""

    def __init__(self, cfg: ESNConfig):
        self.cfg = cfg
        self.rng = np.random.default_rng(cfg.seed)
        # This dense draw is overwritten for 'local' input but kept so the generator state (and
        # therefore W_res) is the same as in the original code.
        self.W_in = self.rng.normal(
            loc=0.0, scale=cfg.input_scale / np.sqrt(max(1, cfg.input_dim)), size=(cfg.size, cfg.input_dim),
        ).astype(np.float32)
        if cfg.input_structure == 'local':
            self.W_in = self._make_local_input(cfg)
        elif cfg.input_structure != 'dense':
            raise ValueError(f'unknown input_structure {cfg.input_structure!r}')
        self.W_res = self._make_sparse_reservoir(cfg.size, cfg.sparsity, cfg.spectral_radius)
        self.leak = self._make_leak(cfg)
        self.x = np.zeros((1, cfg.size), dtype=np.float32)
        self._W_res_csr = sparse.csr_matrix(self.W_res)
        self._W_in_T = np.ascontiguousarray(self.W_in.T)
        self._fast = _sparsetools is not None and self._W_res_csr.indices.dtype == np.int32

    def clone(self) -> SparseESN:
        """A reservoir with the same (shared, read-only) weights and its own zero state."""
        other = copy.copy(self)
        other.x = np.zeros((1, self.cfg.size), dtype=np.float32)
        return other

    # ----------------------------------------------------------------- construction
    @staticmethod
    def _make_local_input(cfg: ESNConfig) -> np.ndarray:
        if cfg.screen_shape is None:
            raise ValueError("input_structure 'local' needs screen_shape (rows, cols, channels)")
        rows, cols, channels = (int(v) for v in cfg.screen_shape)
        screen_dim = rows * cols * channels
        if screen_dim > cfg.input_dim:
            raise ValueError(f'screen_shape {cfg.screen_shape} is larger than input_dim {cfg.input_dim}')
        rng = np.random.default_rng(cfg.seed + 104729)
        W = np.zeros((cfg.size, cfg.input_dim), dtype=np.float32)
        r = int(cfg.patch_radius)
        for n in range(cfg.size):
            r0, c0 = int(rng.integers(0, rows)), int(rng.integers(0, cols))
            rr = np.arange(max(0, r0 - r), min(rows, r0 + r + 1))
            cc = np.arange(max(0, c0 - r), min(cols, c0 + r + 1))
            cells = (rr[:, None] * cols + cc[None, :]).reshape(-1)
            idx = (cells[:, None] * channels + np.arange(channels)[None, :]).reshape(-1)
            # About one channel is active per cell, so the drive has std ~ input_scale.
            W[n, idx] = rng.normal(0.0, cfg.input_scale / np.sqrt(len(cells)), size=len(idx))
        extra = cfg.input_dim - screen_dim
        if extra > 0:
            W[:, screen_dim:] = rng.normal(0.0, cfg.input_scale / np.sqrt(extra), size=(cfg.size, extra))
        return W

    @staticmethod
    def _make_leak(cfg: ESNConfig) -> float | np.ndarray:
        lo, hi = cfg.leak_rate_min, cfg.leak_rate_max
        if lo is None or hi is None:
            return float(cfg.leak_rate)
        if not 0.0 < lo <= hi <= 1.0:
            raise ValueError('need 0 < leak_rate_min <= leak_rate_max <= 1')
        rng = np.random.default_rng(cfg.seed + 7919)  # separate generator: W_in / W_res stay the same
        return np.exp(rng.uniform(np.log(lo), np.log(hi), size=cfg.size)).astype(np.float32)

    def _make_sparse_reservoir(self, size: int, sparsity: float, spectral_radius: float) -> np.ndarray:
        W = np.zeros((size, size), dtype=np.float32)
        n_connections = int(size * size * sparsity)
        rows = self.rng.integers(0, size, size=n_connections)
        cols = self.rng.integers(0, size, size=n_connections)
        vals = self.rng.normal(0.0, 1.0 / np.sqrt(max(1, size * sparsity)), size=n_connections)
        W[rows, cols] = vals.astype(np.float32)
        radius = self._estimate_spectral_radius(W)
        if radius > 1e-8:
            W *= spectral_radius / radius
        return W.astype(np.float32)

    @staticmethod
    def _estimate_spectral_radius(W: np.ndarray, n_iter: int = 60) -> float:
        rng = np.random.default_rng(0)
        v = rng.normal(size=W.shape[0]).astype(np.float32)
        v /= np.linalg.norm(v) + 1e-8
        for _ in range(n_iter):
            v = W @ v
            v = v / (np.linalg.norm(v) + 1e-8)
        return float(np.linalg.norm(W @ v))

    # ----------------------------------------------------------------- running
    def _input_projection(self, u: np.ndarray) -> np.ndarray:
        """u @ W_in.T, skipping the zero entries of sparse (one-hot tile) observations."""
        idx = np.flatnonzero(u[0])
        if len(idx) <= _SPARSE_INPUT_MAX_NONZERO_FRACTION * u.shape[1]:
            if self._fast:  # one sparse row times W_in.T, exactly as scipy's csr @ dense computes it
                y = np.zeros(self.cfg.size, dtype=np.float32)
                _sparsetools.csr_matvecs(1, u.shape[1], self.cfg.size, np.array([0, len(idx)], np.int32),
                                         idx.astype(np.int32), u[0, idx], self._W_in_T.ravel(), y)
                return y[None, :]
            return np.asarray(sparse.csr_matrix(u) @ self._W_in_T, dtype=np.float32)
        return (u @ self._W_in_T).astype(np.float32)

    def _recurrent(self, x: np.ndarray) -> np.ndarray:
        """W_res x with the ~1 % dense recurrent matrix in CSR form."""
        if self._fast:
            m = self._W_res_csr
            y = np.zeros(self.cfg.size, dtype=np.float32)
            _sparsetools.csr_matvec(self.cfg.size, self.cfg.size, m.indptr, m.indices, m.data, x[0], y)
            return y[None, :]
        return np.asarray((self._W_res_csr @ x.T).T, dtype=np.float32)

    def _next_state(self, x: np.ndarray, u: np.ndarray) -> np.ndarray:
        pre = self._recurrent(x) + self._input_projection(u)
        return ((1.0 - self.leak) * x + self.leak * np.tanh(pre)).astype(np.float32)

    def reset(self) -> None:
        self.x = np.zeros((1, self.cfg.size), dtype=np.float32)

    def step(self, u: np.ndarray) -> np.ndarray:
        """Feeds one observation; returns the new state (a copy)."""
        u = np.asarray(u, dtype=np.float32).reshape(1, -1)
        if u.shape[1] != self.cfg.input_dim:
            raise ValueError(f'expected {self.cfg.input_dim} inputs, got {u.shape[1]}')
        self.x = self._next_state(self.x, u)
        if self.cfg.state_norm == 'rms':
            return (self.x / (np.sqrt(np.mean(self.x * self.x, axis=1, keepdims=True)) + 1e-6))[0].astype(np.float32)
        return self.x[0].copy()


def smw_reservoir_config(size: int = 3000, seed: int = 0, grid: dict | None = None) -> dict:
    """The run config of the first agent (``agents/reservoir_v1``): 3000 neurons, local input
    patches, leak rates spread log-uniformly over 0.05..1."""
    return {
        'env': {'name': 'smw', **({'grid': grid} if grid else {})},
        'reservoir': {
            'type': 'sparse_esn', 'size': size, 'spectral_radius': 0.9, 'leak_rate': 0.5, 'input_scale': 1.0,
            'sparsity': 0.01, 'seed': seed, 'state_norm': 'none', 'input_structure': 'local',
            'leak_rate_min': 0.05, 'leak_rate_max': 1.0, 'patch_radius': 2,
        },
    }


_BUILT: dict[str, SparseESN] = {}


def make_reservoir(config: dict, input_dim: int) -> SparseESN:
    """
    The reservoir described by a run config (``results.json['config']``). Building one takes ~0.2 s, so
    each config is built once per process and later calls get a clone with shared weights; worker
    processes forked after the first call share the weights with their parent.
    """
    key = json.dumps([config['reservoir'], config.get('env', {}).get('grid'), input_dim], sort_keys=True)
    if key not in _BUILT:
        if len(_BUILT) >= 4:
            _BUILT.clear()
        _BUILT[key] = _build_reservoir(config, input_dim)
    return _BUILT[key].clone()


def _build_reservoir(config: dict, input_dim: int) -> SparseESN:
    from mario_reservoir.smw.env import smw_screen_shape

    r = config['reservoir']
    local = r.get('input_structure', 'dense') == 'local'
    cfg = ESNConfig(
        input_dim=input_dim,
        size=int(r.get('size', 3000)),
        spectral_radius=float(r.get('spectral_radius', 0.9)),
        leak_rate=float(r.get('leak_rate', 0.5)),
        input_scale=float(r.get('input_scale', 1.0)),
        sparsity=float(r.get('sparsity', 0.01)),
        seed=int(r.get('seed', 0)),
        state_norm=str(r.get('state_norm', 'none')),
        leak_rate_min=None if r.get('leak_rate_min') is None else float(r['leak_rate_min']),
        leak_rate_max=None if r.get('leak_rate_max') is None else float(r['leak_rate_max']),
        input_structure=str(r.get('input_structure', 'dense')),
        screen_shape=smw_screen_shape(config) if local else None,
        patch_radius=int(r.get('patch_radius', 2)),
    )
    return SparseESN(cfg)
