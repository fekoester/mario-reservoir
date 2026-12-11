#!/usr/bin/env python
"""
Robustness to the start: every saved readout plays each level again after waiting d steps
(d in DELAYS; Mario stands still, enemies move on, the reservoir watches). The emulator is
deterministic, so delay 0 reproduces the training evaluation exactly; other delays show whether the
agent reacts to the scene or replays a memorised trajectory.

    python paper/scripts/eval_starts.py [--workers 4]      # -> paper/data/starts.json
"""

from __future__ import annotations

import os

os.environ.setdefault('OMP_NUM_THREADS', '1')

import argparse
import json
import multiprocessing as mp
from pathlib import Path

import numpy as np

from mario_reservoir.readout import FeatureMap
from mario_reservoir.smw.env import SMWEnv, grid_kwargs

ROOT = Path(__file__).resolve().parents[2]
W = ROOT / 'agents' / 'reservoir_v1' / 'weights'
DATA = ROOT / 'paper' / 'data'
TRAIN = ('YoshiIsland1', 'YoshiIsland2', 'DonutPlains1', 'Forest1', 'DonutPlains5', 'YoshiIsland4', 'DonutPlains4')
TEST = ('Forest5', 'VanillaDome3', 'VanillaDome5', 'ChocolateIsland2', 'Bridges2', 'Forest3', 'YoshiIsland3')
DELAYS = (0, 7, 15, 23, 31)  # steps (up to ~1 s); not multiples of the 4-step decision period
HOLD = 4


def runs() -> dict[str, Path]:
    out = {'dagger_s0': W / 'focus8', 'rescue_s0': W / 'rescue', 'rescue_tall_s0': W / 'rescue_tall'}
    for d in sorted((W / 'seeds').glob('*_s*')):
        out[d.name] = d
    for d in sorted((W / 'ablations').glob('*_s*')) if (W / 'ablations').exists() else []:
        out['ablation_' + d.name] = d
    return out


def episode(args: tuple) -> tuple:
    name, run, level, delay = args
    res = json.loads((Path(run) / 'results.json').read_text())
    config, weights = res['config'], np.load(Path(run) / 'readout.npy')
    env = SMWEnv(level, max_steps=2400 + delay, **grid_kwargs(config))
    obs, info = env.reset()
    fm = FeatureMap(config, env.obs_dim, res['mode'])
    fm.reset()
    step, action, te, tr = 0, 0, False, False
    for _ in range(delay):  # Mario waits; the reservoir sees the frames
        fm.step(obs)
        obs, _, te, tr, info = env.step(0)
    while not (te or tr):
        f = fm.step(obs)
        if step % HOLD == 0:
            action = int(np.argmax(f @ weights))
        obs, _, te, tr, info = env.step(action)
        step += 1
    env.close()
    return name, level, delay, round(float(info['progress']), 4), bool(info['reached_goal'])


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument('--workers', type=int, default=4)
    args = p.parse_args()
    DATA.mkdir(parents=True, exist_ok=True)
    cache = DATA / 'starts.json'
    out = json.loads(cache.read_text()) if cache.exists() else {}
    todo = [(n, str(r), lv, d) for n, r in runs().items() if n not in out for lv in TRAIN + TEST for d in DELAYS]
    with mp.get_context('fork').Pool(args.workers, maxtasksperchild=1) as pool:
        for name, level, delay, prog, fin in pool.imap_unordered(episode, todo, chunksize=1):
            out.setdefault(name, {}).setdefault(level, {})[str(delay)] = [prog, fin]
    cache.write_text(json.dumps(out, indent=0))
    for name, lv in sorted(out.items()):
        tr = np.array([[lv[t][str(d)][0] for d in DELAYS] for t in TRAIN])
        te = np.array([[lv[t][str(d)][0] for d in DELAYS] for t in TEST])
        yi2 = sum(lv['YoshiIsland2'][str(d)][1] for d in DELAYS)
        print(f'{name:28s} train d=0 {tr[:, 0].mean():.3f}  all delays {tr.mean():.3f}  '
              f'held-out {te.mean():.3f}  YI2 finished {yi2}/{len(DELAYS)}')


if __name__ == '__main__':
    main()
