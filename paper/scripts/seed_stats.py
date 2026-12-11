#!/usr/bin/env python
"""Statistics over reservoir realizations (seed 0 = saved runs, seeds 1-4 in weights/seeds) for the paper."""
import json
from pathlib import Path

import numpy as np

W = Path(__file__).resolve().parents[2] / 'agents' / 'reservoir_v1' / 'weights'
VARIANTS = {'DAgger': ('focus8', 'dagger'), 'DAgger + rescues': ('rescue', 'rescue'),
            'DAgger + rescues, 22x24': ('rescue_tall', 'rescue_tall')}


def runs(first, name):
    out = [json.loads((W / first / 'results.json').read_text())]
    for d in sorted((W / 'seeds').glob(f'{name}_s*')):
        out.append(json.loads((d / 'results.json').read_text()))
    return [r for r in out if len(r['iterations']) == 8]


summary = {}
for label, (first, name) in VARIANTS.items():
    rs = runs(first, name)
    best = [max(r['iterations'], key=lambda it: it['train']['progress']) for r in rs]  # ties -> earliest
    best = [r['iterations'][r['best_iteration']] for r in rs]  # the round train.py saved (ties -> latest)
    tr = np.array([b['train']['progress'] for b in best])
    te = np.array([b['test']['progress'] for b in best])
    last3 = np.array([np.mean([it['train']['progress'] for it in r['iterations'][-3:]]) for r in rs])
    last3_te = np.array([np.mean([it['test']['progress'] for it in r['iterations'][-3:]]) for r in rs])
    yi2 = sum(any(it['train']['per_level'].get('YoshiIsland2', 0) >= 0.95 for it in r['iterations']) for r in rs)
    yi2_best = sum(b['train']['per_level'].get('YoshiIsland2', 0) >= 0.95 for b in best)
    summary[label] = dict(n=len(rs), best_train=(tr.mean(), tr.std(), tr.min(), tr.max()),
                          best_test=(te.mean(), te.std()), last3_train=(last3.mean(), last3.std()),
                          last3_test=(last3_te.mean(), last3_te.std()), yi2_any=yi2, yi2_best=yi2_best,
                          per_seed_best=tr.round(3).tolist())
for k, v in summary.items():
    print(f"{k:26s} n={v['n']}  best round: train {v['best_train'][0]:.3f}±{v['best_train'][1]:.3f} "
          f"[{v['best_train'][2]:.2f}-{v['best_train'][3]:.2f}] test {v['best_test'][0]:.3f}±{v['best_test'][1]:.3f} | "
          f"last 3 rounds: train {v['last3_train'][0]:.3f}±{v['last3_train'][1]:.3f} test {v['last3_test'][0]:.3f}±{v['last3_test'][1]:.3f} | "
          f"YI2 finished in best round {v['yi2_best']}/{v['n']}, in some round {v['yi2_any']}/{v['n']} | per seed {v['per_seed_best']}")
