#!/usr/bin/env python
"""Statistics of the fair comparison (paper/scripts/ablations.sh) next to the proposed reservoir."""
import json
from pathlib import Path

import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parents[2]
W = ROOT / 'agents' / 'reservoir_v1' / 'weights'
STARTS = ROOT / 'paper' / 'data' / 'starts.json'
TRAIN = ('YoshiIsland1', 'YoshiIsland2', 'DonutPlains1', 'Forest1', 'DonutPlains5', 'YoshiIsland4', 'DonutPlains4')
VARIANTS = {  # label: (list of run dirs, names in starts.json)
    'reservoir (proposed)': ([W / 'rescue_tall'] + [W / 'seeds' / f'rescue_tall_s{s}' for s in range(1, 5)],
                             ['rescue_tall_s0'] + [f'rescue_tall_s{s}' for s in range(1, 5)]),
}
for key, label in (('input', 'no reservoir (input only)'), ('nomem', 'no memory (leak 1, no recurrence)'),
                   ('norec', 'no recurrence (leaks 0.05-1)'), ('homleak', 'one leak rate (0.5)'),
                   ('weighted', 'reservoir, intended weighting')):
    dirs = sorted((W / 'ablations').glob(f'{key}_s*'))
    VARIANTS[label] = (dirs, [f'ablation_{d.name}' for d in dirs])


def summary() -> dict:
    starts = json.loads(STARTS.read_text()) if STARTS.exists() else {}
    out = {}
    for label, (dirs, names) in VARIANTS.items():
        rs = [json.loads((d / 'results.json').read_text()) for d in dirs if (d / 'results.json').exists()]
        if not rs:
            continue
        best = np.array([r['iterations'][r['best_iteration']]['train']['progress'] for r in rs])
        held = np.array([r['iterations'][r['best_iteration']]['test']['progress'] for r in rs])
        last3 = np.array([np.mean([it['train']['progress'] for it in r['iterations'][-3:]]) for r in rs])
        yi2 = sum(r['iterations'][r['best_iteration']]['train']['per_level']['YoshiIsland2'] >= 0.95 for r in rs)
        # mean progress on the training levels over the shifted starts (waiting 7-31 steps; delay 0 excluded)
        shifted = [np.mean([np.mean([pf[0] for d, pf in starts[n][lv].items() if d != '0']) for lv in TRAIN])
                   for n in names if n in starts and all(lv in starts[n] for lv in TRAIN)]
        out[label] = dict(n=len(rs), best=best, held=held, last3=last3, yi2=yi2, shifted=np.array(shifted))
    return out


if __name__ == '__main__':
    s = summary()
    ref = s['reservoir (proposed)']
    for label, v in s.items():
        p = stats.ttest_ind(v['best'], ref['best'], equal_var=False).pvalue if v['n'] > 1 and label != 'reservoir (proposed)' else float('nan')
        sh = f"{v['shifted'].mean():.3f}+-{v['shifted'].std():.3f}" if len(v['shifted']) else '-'
        print(f"{label:36s} n={v['n']} best {v['best'].mean():.3f}+-{v['best'].std():.3f}  last3 {v['last3'].mean():.3f}+-{v['last3'].std():.3f}"
              f"  held-out {v['held'].mean():.3f}+-{v['held'].std():.3f}  shifted starts {sh}  YI2 {v['yi2']}/{v['n']}  Welch p vs proposed {p:.2f}")
