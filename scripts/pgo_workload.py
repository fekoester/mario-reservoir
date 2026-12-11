"""Short play session used by build_snes_core.sh to collect a profile for profile-guided optimization:
random play and teacher look-ahead on three levels, drawing and audio off as in training."""

import numpy as np

from mario_reservoir.smw.env import SMWEnv
from mario_reservoir.smw.teacher import SMWPlanner

env = SMWEnv('YoshiIsland2')
rng = np.random.default_rng(0)
for level in ('YoshiIsland2', 'DonutPlains1', 'Forest1'):
    env.reset(options={'level': level})
    for a in np.where(rng.random(1500) < 0.6, 5, rng.integers(0, 8, size=1500)):
        env.step(int(a))
    env.reset(options={'level': level})
    planner = SMWPlanner()
    for _ in range(15):
        action = planner.act(env)
        for _ in range(4):
            env.step(action)
env.close()
