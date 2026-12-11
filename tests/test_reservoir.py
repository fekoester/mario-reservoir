"""Reservoir and readout checks that need no ROM."""

import numpy as np
import pytest

from mario_reservoir.readout import FeatureMap, RidgeAccumulator, q_targets
from mario_reservoir.reservoir import ESNConfig, SparseESN, smw_reservoir_config

# Sums computed with the original EchoMario code (commit bec6645) for the same config and input
# sequence. If these change, the saved readouts in agents/reservoir_v1/weights no longer fit.
GOLDEN = {
    (16, 20): (60289.29296875, 11960.072265625, 5.682281494140625, 748.6040649414062),
    (22, 24): (61407.06640625, 11637.697265625, 11.322066307067871, 706.6927490234375),
}


@pytest.mark.parametrize('grid', sorted(GOLDEN))
def test_reservoir_matches_original(grid):
    rows, cols = grid
    cfg = ESNConfig(input_dim=rows * cols * 5 + 4, size=3000, spectral_radius=0.9, leak_rate=0.5, input_scale=1.0,
                    sparsity=0.01, seed=0, state_norm='none', leak_rate_min=0.05, leak_rate_max=1.0,
                    input_structure='local', screen_shape=(rows, cols, 5), patch_radius=2)
    r = SparseESN(cfg)
    rng = np.random.default_rng(1)
    for _ in range(50):
        x = r.step((rng.random(cfg.input_dim) < 0.08).astype(np.float32))
    got = (np.abs(r.W_in).sum(), np.abs(r.W_res).sum(), x.sum(), np.abs(x).sum())
    np.testing.assert_allclose(got, GOLDEN[grid], rtol=1e-5)


def test_feature_map_shapes():
    config = smw_reservoir_config(size=200, seed=3)
    obs_dim = 16 * 20 * 5 + 4
    fm = FeatureMap(config, obs_dim)
    fm.reset()
    f = fm.step(np.zeros(obs_dim, np.float32))
    assert f.shape == (201,) and f[-1] == 1.0


def test_q_targets():
    y = q_targets(np.array([10.0, 10.0, -1990.0, -np.inf, 0.0]), q_clip=32.0)
    np.testing.assert_allclose(y, [1.0, 1.0, 0.0, 0.0, 1 - 10 / 32], rtol=1e-6)


def test_ridge_recovers_linear_map():
    rng = np.random.default_rng(0)
    X = np.concatenate([rng.normal(size=(500, 9)), np.ones((500, 1))], axis=1).astype(np.float32)
    W = rng.normal(size=(10, 3))
    Y = X @ W
    acc = RidgeAccumulator(10, 3)
    acc.add(X, np.argmax(Y, axis=1), Y)
    np.testing.assert_allclose(acc.solve(1e-8), W, atol=1e-3)


def test_fast_sparse_path_is_bit_identical():
    """The direct sparse kernels give exactly what scipy's csr_matrix @ dense gives."""
    cfg = ESNConfig(input_dim=16 * 20 * 5 + 4, size=500, sparsity=0.02, seed=3, leak_rate_min=0.05,
                    leak_rate_max=1.0, input_structure='local', screen_shape=(16, 20, 5))
    a, b = SparseESN(cfg), SparseESN(cfg)
    b._fast = False
    rng = np.random.default_rng(2)
    for _ in range(30):
        u = (rng.random(cfg.input_dim) < 0.08).astype(np.float32)
        assert np.array_equal(a.step(u), b.step(u))


def test_make_reservoir_shares_weights_not_state():
    from mario_reservoir.reservoir import make_reservoir

    config = smw_reservoir_config(size=200, seed=5)
    r1, r2 = make_reservoir(config, 1604), make_reservoir(config, 1604)
    assert r1.W_in is r2.W_in and r1.x is not r2.x
    r1.step(np.ones(1604, np.float32))
    assert not r2.x.any()
