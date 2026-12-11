#!/usr/bin/env python
"""
Lets a trained reservoir student play levels on its own and prints how far it got.

    python agents/reservoir_v1/play.py --run agents/reservoir_v1/weights/rescue_tall --levels YoshiIsland2
    python agents/reservoir_v1/play.py --run agents/reservoir_v1/weights/rescue_tall   # its train + test levels

The emulator and the reservoir are deterministic, so this reproduces the numbers in the run's
results.json (round ``best_iteration``) exactly.
"""

from __future__ import annotations

import os

os.environ.setdefault('OMP_NUM_THREADS', '1')

import argparse
import json
import multiprocessing as mp
from pathlib import Path

import numpy as np

from train import play, summarize  # same episode loop as the evaluation during training


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument('--run', required=True, help='run dir with results.json and readout.npy')
    p.add_argument('--readout', default='readout.npy')
    p.add_argument('--levels', default='', help='comma-separated level names (default: the run\'s train + test levels)')
    p.add_argument('--workers', type=int, default=1)
    args = p.parse_args()

    run = Path(args.run)
    res = json.loads((run / 'results.json').read_text())
    config, mode, ra = res['config'], res['mode'], res['args']
    weights = np.load(run / args.readout)
    train = ra['train_levels'].split(',')
    test = [lv for lv in ra['test_levels'].split(',') if lv]
    levels = args.levels.split(',') if args.levels else train + test
    jobs = [(lv, config, mode, weights, 0.0, False, int(ra['plan_every']), float(ra['q_clip']), 0, int(ra['max_steps']))
            for lv in levels]
    # stable-retro allows one emulator per process, so every episode gets a fresh worker
    with mp.get_context('fork').Pool(args.workers, maxtasksperchild=1) as pool:
        eps = pool.map(play, jobs, chunksize=1)
    for e in eps:
        seen = 'trained' if e['level'] in train else 'unseen'
        outcome = 'FINISHED' if e['reached_goal'] else 'died' if e['died'] else 'stuck/time-out'
        print(f"{e['level']:18s} {seen:8s} progress {e['progress']:.2f}  {outcome:15s} {e['steps']} steps")
    for name, group in (('trained levels', [e for e in eps if e['level'] in train]),
                        ('unseen levels', [e for e in eps if e['level'] not in train])):
        if group:
            s = summarize(group)
            print(f"{name}: mean progress {s['progress']:.3f}, finished {s['finished']:.3f} ({len(group)} levels)")


if __name__ == '__main__':
    main()
