"""Super Mario World env and teacher. Skipped unless stable-retro is installed and a ROM was imported."""

import hashlib

import numpy as np
import pytest

import mario_reservoir.smw.env  # noqa: F401  (before stable_retro, so the fast core is picked up if installed)

retro = pytest.importorskip('stable_retro')


def _rom_available() -> bool:
    try:
        return retro.data.get_romfile_path('SuperMarioWorld-Snes-v0', retro.data.Integrations.ALL) is not None
    except FileNotFoundError:
        return False


pytestmark = pytest.mark.skipif(not _rom_available(), reason='Super Mario World ROM not imported')


def test_tile_classes():
    from mario_reservoir.smw.env import tile_class

    t = np.array([0x25, 0x100, 0x110, 0x111, 0x130, 0x2B, 0x3F])
    assert tile_class(t).tolist() == [-1, 1, 1, 0, 0, 2, -1]


def test_env_obs_grid_and_sim_state_round_trip():
    from mario_reservoir.smw.env import OBS_DIM, SMWEnv, grid_kwargs, smw_obs_dim

    env = SMWEnv('YoshiIsland2')
    try:
        obs, info = env.reset()
        assert obs.shape == (OBS_DIM,) and info['x'] > 0
        assert smw_obs_dim({'env': {'grid': grid_kwargs({})}}) == OBS_DIM
        assert env.grid().sum() > 0  # ground is visible
        for _ in range(40):
            env.step(2)
        snap = env.get_sim_state()
        xs = []
        for _ in range(2):
            env.set_sim_state(snap)
            for _ in range(30):
                env.step(5)
            xs.append(env.mario()['x'])
        assert xs[0] == xs[1] and xs[0] > snap[1].max_x  # deterministic replay, moved right
    finally:
        env.close()


def test_planner_prefers_moving_right_at_start():
    from mario_reservoir.smw.env import ACTION_NAMES, SMWEnv
    from mario_reservoir.smw.teacher import SMWPlanner

    env = SMWEnv('YoshiIsland2')
    try:
        env.reset()
        x0 = env.mario()['x']
        a = SMWPlanner().act(env)
        assert ACTION_NAMES[a].startswith('right')
        assert env.mario()['x'] == x0  # planning leaves the live game untouched
    finally:
        env.close()


def test_drawing_switch_keeps_ram():
    """Skipping the picture (patched core) must not change the game: same RAM with and without drawing."""
    from mario_reservoir.smw.env import SMWEnv

    env = SMWEnv('DonutPlains1')
    try:
        if not env.fast_core:
            pytest.skip('stock core: no drawing switch (scripts/build_snes_core.sh)')
        env.reset()
        root = env.get_sim_state()
        digests = []
        for draw in (True, False):
            env.set_render(draw)
            env.set_sim_state(root)
            h = hashlib.md5()
            for i in range(300):
                env.emulate(5 if i % 14 < 12 else 2)
                h.update(bytes(env._wram()))
            digests.append(h.hexdigest())
        assert digests[0] == digests[1]
    finally:
        env.close()


def test_parallel_teacher_matches_sequential():
    from mario_reservoir.smw.env import SMWEnv
    from mario_reservoir.smw.rollouts import RolloutPool
    from mario_reservoir.smw.teacher import SMWPlanner

    env = SMWEnv('DonutPlains1')
    try:
        env.reset()
        with RolloutPool(2) as pool:
            seq, par = SMWPlanner(), SMWPlanner(rollouts=pool.client(0))
            for _ in range(6):
                a, b = seq.scores(env), par.scores(env)
                assert np.array_equal(a, b)
                for _ in range(4):
                    env.step(seq.choose(a))
    finally:
        env.close()
