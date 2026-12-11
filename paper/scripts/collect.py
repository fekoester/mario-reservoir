#!/usr/bin/env python
"""
Collects the data behind the paper's figures (needs the ROM; writes paper/data/, ignored by git).

    python paper/scripts/collect.py baselines --workers 4    # hold-run and bunny-hop on the 14 levels
    python paper/scripts/collect.py teacher --workers 4      # look-ahead teacher alone on the 14 levels
    python paper/scripts/collect.py record --workers 4       # student episodes: inputs, readout scores, actions

Everything is deterministic: rerunning gives identical files.
"""

from __future__ import annotations

import os

os.environ.setdefault('OMP_NUM_THREADS', '1')

import argparse
import json
import multiprocessing as mp
import time
from pathlib import Path

import numpy as np

from mario_reservoir.readout import FeatureMap
from mario_reservoir.smw.env import ACTION_NAMES, SMWEnv, grid_kwargs
from mario_reservoir.smw.rollouts import RolloutPool
from mario_reservoir.smw.teacher import SMWPlanner

ROOT = Path(__file__).resolve().parents[2]
WEIGHTS = ROOT / 'agents' / 'reservoir_v1' / 'weights'
DATA = ROOT / 'paper' / 'data'
TRAIN = ('YoshiIsland1', 'YoshiIsland2', 'DonutPlains1', 'Forest1', 'DonutPlains5', 'YoshiIsland4', 'DonutPlains4')
TEST = ('Forest5', 'VanillaDome3', 'VanillaDome5', 'ChocolateIsland2', 'Bridges2', 'Forest3', 'YoshiIsland3')
LEVELS = TRAIN + TEST
MAX_STEPS = 2400
HOLD = 4  # decisions every 4 steps, held in between (teacher and student)
RUN, RUN_JUMP = ACTION_NAMES.index('right_run'), ACTION_NAMES.index('right_run_jump')
ROLLOUTS: RolloutPool | None = None  # teacher look-ahead processes, created before the workers fork


def _result(env: SMWEnv, info: dict, step: int) -> dict:
    return {'progress': round(float(info['progress']), 4), 'finished': bool(info['reached_goal']),
            'died': bool(info['died']), 'steps': step, 'goal_x': int(env.goal_x)}


def baseline(args: tuple) -> tuple:
    level, policy = args
    env = SMWEnv(level, max_steps=MAX_STEPS)
    env.reset()
    step = 0
    while True:
        a = RUN if policy == 'run' else (RUN_JUMP if step % 14 < 12 else RUN)
        _, _, te, tr, info = env.step(a)
        step += 1
        if te or tr:
            break
    out = _result(env, info, step)
    env.close()
    return level, policy, out


def teacher(args: tuple) -> tuple:
    index, level = args
    env = SMWEnv(level, max_steps=MAX_STEPS)
    env.reset()
    planner = SMWPlanner(rollouts=ROLLOUTS.client(index) if ROLLOUTS is not None else None)
    step, action, t0, xs = 0, 0, time.perf_counter(), []
    while True:
        if step % HOLD == 0:
            action = planner.act(env)
        _, _, te, tr, info = env.step(action)
        xs.append(int(info['x']))
        step += 1
        if te or tr:
            break
    out = _result(env, info, step)
    out['seconds'] = round(time.perf_counter() - t0, 1)
    out['x'] = xs
    env.close()
    return level, out


def record(args: tuple) -> tuple:
    """One student episode with everything needed to redraw it (no game pixels)."""
    run, level = args
    res = json.loads((WEIGHTS / run / 'results.json').read_text())
    config, weights = res['config'], np.load(WEIGHTS / run / 'readout.npy')
    env = SMWEnv(level, max_steps=MAX_STEPS, **grid_kwargs(config))
    obs, info = env.reset()
    fm = FeatureMap(config, env.obs_dim, res['mode'])
    fm.reset()
    size = int(config['reservoir']['size'])
    keep_states = level == 'YoshiIsland2'
    rec = {k: [] for k in ('obs', 'q', 'action', 'x', 'y', 'vx', 'vy', 'progress')}
    states = []
    step, action = 0, 0
    while True:
        f = fm.step(obs)
        q = f @ weights
        if step % HOLD == 0:
            action = int(np.argmax(q))
        rec['obs'].append(obs.astype(np.float16))
        rec['q'].append(q.astype(np.float32))
        rec['action'].append(action)
        m = env.mario()
        for k in ('x', 'y', 'vx', 'vy'):
            rec[k].append(m[k])
        rec['progress'].append(info['progress'])
        if keep_states:
            states.append(f[:size].astype(np.float16))
        obs, _r, te, tr, info = env.step(action)
        step += 1
        if te or tr:
            break
    out = _result(env, info, step)
    path = DATA / 'episodes' / f'{run}_{level}.npz'
    arrays = {k: np.asarray(v) for k, v in rec.items()}
    if keep_states:
        arrays['states'] = np.asarray(states)
    np.savez_compressed(path, **arrays, rows=env.rows, cols=env.cols, rows_above=env.rows_above,
                        cols_behind=env.cols_behind, finished=out['finished'], died=out['died'])
    env.close()
    return run, level, out


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument('what', choices=('baselines', 'teacher', 'record'))
    p.add_argument('--workers', type=int, default=4)
    args = p.parse_args()
    DATA.mkdir(parents=True, exist_ok=True)
    (DATA / 'episodes').mkdir(exist_ok=True)
    global ROLLOUTS
    if args.what == 'teacher':
        ROLLOUTS = RolloutPool(os.cpu_count(), clients=len(LEVELS))
    pool = mp.get_context('fork').Pool(args.workers, maxtasksperchild=1)
    try:
        if args.what == 'baselines':
            res = pool.map(baseline, [(lv, pol) for pol in ('run', 'hop') for lv in LEVELS], chunksize=1)
            out: dict = {}
            for lv, pol, r in res:
                out.setdefault(pol, {})[lv] = r
        elif args.what == 'teacher':
            out = dict(pool.map(teacher, list(enumerate(LEVELS)), chunksize=1))
        else:
            res = pool.map(record, [(run, lv) for run in ('focus', 'rescue', 'rescue_tall') for lv in LEVELS],
                           chunksize=1)
            out = {}
            for run, lv, r in res:
                out.setdefault(run, {})[lv] = r
    finally:
        pool.terminate()
        pool.join()
        if ROLLOUTS is not None:
            ROLLOUTS.close()
    (DATA / f'{args.what}.json').write_text(json.dumps(out, indent=1))
    print(json.dumps({k: (v if args.what != 'teacher' else {kk: vv for kk, vv in v.items() if kk != 'x'})
                      for k, v in out.items()}, indent=1)[:4000])


if __name__ == '__main__':
    main()
