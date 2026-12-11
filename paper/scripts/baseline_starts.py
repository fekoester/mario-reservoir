#!/usr/bin/env python
"""Bunny-hop baseline from the same delayed starts as paper/scripts/eval_starts.py -> paper/data/starts_hop.json"""
import json
import multiprocessing as mp
import os
from pathlib import Path

os.environ.setdefault('OMP_NUM_THREADS', '1')
from eval_starts import DELAYS, TEST, TRAIN  # noqa: E402

from mario_reservoir.smw.env import ACTION_NAMES, SMWEnv  # noqa: E402

RUN, RUN_JUMP = ACTION_NAMES.index('right_run'), ACTION_NAMES.index('right_run_jump')


def hop(args):
    level, delay = args
    env = SMWEnv(level, max_steps=2400 + delay)
    env.reset()
    te = tr = False
    for _ in range(delay):
        _, _, te, tr, info = env.step(0)
    step = 0
    while not (te or tr):
        _, _, te, tr, info = env.step(RUN_JUMP if step % 14 < 12 else RUN)
        step += 1
    env.close()
    return level, delay, round(float(info['progress']), 4)


if __name__ == '__main__':
    with mp.get_context('fork').Pool(4, maxtasksperchild=1) as pool:
        res = pool.map(hop, [(lv, d) for lv in TRAIN + TEST for d in DELAYS], chunksize=1)
    out = {}
    for lv, d, p in res:
        out.setdefault(lv, {})[str(d)] = p
    Path(__file__).resolve().parents[1].joinpath('data', 'starts_hop.json').write_text(json.dumps(out))
    import numpy as np
    for name, lvs in (('train', TRAIN), ('held-out', TEST)):
        print(name, 'd=0', round(np.mean([out[lv]['0'] for lv in lvs]), 3), 'shifted',
              round(np.mean([[out[lv][str(d)] for d in DELAYS[1:]] for lv in lvs]), 3))
